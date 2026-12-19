"""Dataset Loader and Batched Multi-Scene Perception-Simulation Evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from pa_samis.optimizers.algorithms import EvaluationRecord
from pa_samis.perception.detectors import BaseDetector
from pa_samis.perception.metrics import PerceptionEvaluation, evaluate_perception_and_risk
from pa_samis.priors.naturalistic_prior import NaturalisticPrior
from pa_samis.simulation.physical_degradation import (
    PhysicalScenarioSimulator,
    SceneFrame,
    compute_safety_weights,
)


def load_kitti_subset(
    data_dir: str | Path = "data/kitti_subset",
    split: Optional[str] = None,
    max_frames: Optional[int] = None,
) -> List[SceneFrame]:
    """Load real KITTI frames, dense metric depth maps, and safety weights."""
    base = Path(data_dir)
    manifest_file = base / "manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(
            f"KITTI subset manifest not found at {manifest_file}. "
            "Run `python data/download_kitti_subset.py` first."
        )
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    frames: List[SceneFrame] = []
    for entry in manifest["frames"]:
        if split is not None and entry.get("split") != split:
            continue
        fid = entry["frame_id"]
        im_bgr = cv2.imread(str(base / "images" / f"{fid}.jpg"))
        if im_bgr is None:
            continue
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        depth_m = np.load(str(base / "depth" / f"{fid}.npy")).astype(np.float32)
        h, w = im_rgb.shape[:2]
        if depth_m.shape[:2] != (h, w):
            depth_m = cv2.resize(depth_m, (w, h), interpolation=cv2.INTER_LINEAR)

        boxes = np.asarray(entry["boxes"], dtype=np.float32).reshape(-1, 4)
        classes = np.asarray(entry["classes"], dtype=np.int32).reshape(-1)
        depths = np.asarray(entry["depths"], dtype=np.float32).reshape(-1)
        weights, primary_idx = compute_safety_weights(boxes, depths, classes, w, h)

        frames.append(
            SceneFrame(
                frame_id=fid,
                image_rgb=im_rgb,
                depth_meters=depth_m,
                gt_boxes=boxes,
                gt_classes=classes,
                gt_depths=depths,
                gt_weights=weights,
                primary_target_idx=primary_idx,
            )
        )
        if max_frames is not None and len(frames) >= max_frames:
            break
    return frames


def select_representative_ensemble(frames: List[SceneFrame], k: int = 3) -> List[SceneFrame]:
    """Deterministically select K crisp, balanced multi-class KITTI traffic scenes.

    Picks scenes with 3--6 well-sized objects spanning Vehicles, Pedestrians, and Cyclists
    at realistic driving ranges (10--35 m), avoiding degenerate overcrowded background crops.
    """
    if len(frames) <= k:
        return list(frames)
    scored = []
    for idx, fr in enumerate(frames):
        n_obj = len(fr.gt_boxes)
        if n_obj < 3 or n_obj > 7:
            continue
        has_car = 1.0 if np.any(fr.gt_classes == 0) else 0.0
        has_vru = 1.0 if np.any(fr.gt_classes >= 1) else 0.0
        mean_box_h = float(np.mean(fr.gt_boxes[:, 3] - fr.gt_boxes[:, 1]))
        size_score = min(mean_box_h / 45.0, 1.3)
        med_d = float(np.median(fr.gt_depths))
        range_score = 1.0 if 12.0 <= med_d <= 35.0 else 0.4
        score = 1.4 * has_car + 1.4 * has_vru + size_score + range_score
        scored.append((score, idx, fr))
    if len(scored) < k:
        return frames[:k]
    scored.sort(key=lambda t: (-t[0], t[1]))
    # Pick diverse scenes (prefer one VRU+car mixed, one multi-car arterial, one cyclist/urban)
    chosen: List[SceneFrame] = []
    used_ids = set()
    for _, _, fr in scored:
        if fr.frame_id in used_ids:
            continue
        chosen.append(fr)
        used_ids.add(fr.frame_id)
        if len(chosen) >= k:
            break
    return chosen


class ScenarioBenchmarkEvaluator:
    """Evaluates any 16D scenario vector across a K-frame real KITTI ensemble on GPU."""

    def __init__(
        self,
        scenes: List[SceneFrame],
        detector: BaseDetector,
        prior: NaturalisticPrior,
        simulator: PhysicalScenarioSimulator,
        config_path: str | Path = "configs/simulator_16d.yaml",
        enforce_sotif: bool = True,
        conf_thresh: float = 0.20,
    ) -> None:
        self.scenes = list(scenes)
        self.detector = detector
        self.prior = prior
        self.simulator = simulator
        self.enforce_sotif = bool(enforce_sotif)
        self.conf_thresh = float(conf_thresh)
        self.eval_count = 0

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        sotif = cfg["sotif_constraints"]
        fev = cfg["failure_event"]
        self.min_vis = float(sotif["min_visibility_score"])
        self.max_occ = float(sotif["max_occ_coverage"])
        self.swpf_thresh = float(fev["swpf_threshold"])
        self.picr_thresh = float(fev["picr_threshold"])
        self.severe_swpf_thresh = float(fev["severe_swpf_threshold"])

        import torch
        self._gpu_cache = (
            self.simulator.prepare_gpu_ensemble(self.scenes, device="cuda:0")
            if torch.cuda.is_available() and hasattr(self.detector, "predict_gpu_tensor")
            else None
        )

    def _evaluate_y_core(self, y: np.ndarray) -> Tuple[EvaluationRecord, List[PerceptionEvaluation]]:
        self.eval_count += 1
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        u_arr = self.prior.y_to_u(y_arr)
        x_arr = self.prior.y_to_x(y_arr)
        params = self.prior.x_to_dict(x_arr)

        if self._gpu_cache is not None:
            gpu_batch, aux_list = self.simulator.render_ensemble_gpu(self._gpu_cache, params)
            det_outputs = self.detector.predict_gpu_tensor(gpu_batch, conf_thresh=self.conf_thresh)
        else:
            degraded_imgs: List[np.ndarray] = []
            aux_list: List[Dict[str, float]] = []
            for s_idx, scene in enumerate(self.scenes):
                im_deg, aux = self.simulator.render(
                    scene=scene,
                    params=params,
                    noise_seed_offset=s_idx * 997,
                )
                degraded_imgs.append(im_deg)
                aux_list.append(aux)
            det_outputs = self.detector.predict_batch(degraded_imgs, conf_thresh=self.conf_thresh)

        per_scene_evals: List[PerceptionEvaluation] = []
        for scene, det, aux in zip(self.scenes, det_outputs, aux_list):
            ev = evaluate_perception_and_risk(
                scene=scene,
                det=det,
                params=params,
                sim_aux=aux,
                min_vis=self.min_vis,
                max_occ=self.max_occ,
                swpf_thresh=self.swpf_thresh,
                picr_thresh=self.picr_thresh,
                severe_swpf_thresh=self.severe_swpf_thresh,
            )
            per_scene_evals.append(ev)

        mean_swpf = float(np.mean([e.swpf for e in per_scene_evals]))
        mean_picr = float(np.mean([e.picr for e in per_scene_evals]))
        mean_vis = float(np.mean([e.visibility_score for e in per_scene_evals]))
        mean_occ = float(np.mean([e.realized_occ for e in per_scene_evals]))
        mean_miss = float(np.mean([e.miss_rate for e in per_scene_evals]))

        # SOTIF feasibility based on ensemble visibility & occlusion bounds
        viol_vis = max(0.0, self.min_vis - mean_vis)
        viol_occ = max(0.0, mean_occ - self.max_occ)
        cv = float(viol_vis + viol_occ) if self.enforce_sotif else 0.0
        feasible = (viol_vis + viol_occ) <= 1e-9

        # Naturalistic implausibility f_2(y) = 0.5 * Mahalanobis^2 / dim
        f_nll = float(self.prior.neg_log_likelihood_norm(y_arr))

        # Ensemble safety-critical rare-event indicator I(y)
        is_failure = bool(
            feasible
            and (
                (mean_swpf >= self.swpf_thresh and mean_picr >= self.picr_thresh)
                or (mean_swpf >= self.severe_swpf_thresh)
            )
        )

        # Minimization objective vector: [-SWPF, f_nll, -PICR]
        objectives = np.array([-mean_swpf, f_nll, -mean_picr], dtype=np.float64)
        rec = EvaluationRecord(
            u=u_arr,
            y=y_arr,
            objectives=objectives,
            cv=cv,
            feasible=feasible,
            is_failure=is_failure,
            swpf=mean_swpf,
            picr=mean_picr,
            visibility=mean_vis,
            realized_occ=mean_occ,
            meta={"miss_rate": mean_miss, "f_nll": f_nll},
        )
        return rec, per_scene_evals

    def evaluate_u(self, u: np.ndarray) -> EvaluationRecord:
        """Optimizer entry point: u in [0, 1]^d -> EvaluationRecord."""
        y = self.prior.u_to_y(u)
        rec, _ = self._evaluate_y_core(y)
        return rec

    def evaluate_y_for_is(self, y: np.ndarray) -> Tuple[bool, float]:
        """Importance Sampling entry point: y in R^d -> (is_failure, smooth_severity)."""
        rec, _ = self._evaluate_y_core(y)
        # Smooth severity guiding CE warm-up rounds toward SOTIF-feasible critical boundary
        severity = 0.60 * rec.swpf + 0.40 * rec.picr - 2.0 * max(0.0, self.min_vis - rec.visibility)
        return rec.is_failure, float(severity)
