"""Fine-tune YOLO11m on 100 KITTI training frames under three augmentation regimes.

Each regime uses 100 clean images and 200 perturbations. Fifteen further frames
serve for checkpoint selection. The Exp 6 evaluation in refresh_patched_stage2
compares the three fine-tuned models with the pretrained model on 35 other
frames using class-agnostic micro F1 and estimates risk on a three-frame subset.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

from pa_samis.perception.detectors import BaseDetector, UltralyticsDetector
from pa_samis.perception.metrics import compute_iou_matrix, evaluate_perception_and_risk
from pa_samis.priors.naturalistic_prior import NaturalisticPrior
from pa_samis.simulation.physical_degradation import PhysicalScenarioSimulator, SceneFrame


def _write_yolo_sample(
    img_rgb: np.ndarray,
    boxes: np.ndarray,
    classes: np.ndarray,
    img_path: Path,
    lbl_path: Path,
) -> None:
    h, w, _ = img_rgb.shape
    u8 = np.clip(img_rgb * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(img_path), u8[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])

    # Map unified traffic classes back to COCO IDs so pretrained YOLO11 head fine-tunes seamlessly:
    # 0 (Vehicle) -> 2 (car), 1 (Pedestrian) -> 0 (person), 2 (Cyclist) -> 1 (bicycle)
    traffic_to_coco = {0: 2, 1: 0, 2: 1}
    lines = []
    for b, c in zip(boxes, classes):
        x1, y1, x2, y2 = b
        cx = np.clip(0.5 * (x1 + x2) / w, 0.0, 1.0)
        cy = np.clip(0.5 * (y1 + y2) / h, 0.0, 1.0)
        bw = np.clip((x2 - x1) / w, 1e-4, 1.0)
        bh = np.clip((y2 - y1) / h, 1e-4, 1.0)
        coco_id = traffic_to_coco.get(int(c), 2)
        lines.append(f"{coco_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    lbl_path.write_text("\n".join(lines), encoding="utf-8")


def build_hardening_dataset(
    train_scenes: List[SceneFrame],
    val_scenes: List[SceneFrame],
    prior: NaturalisticPrior,
    simulator: PhysicalScenarioSimulator,
    regime: str,
    out_dir: Path,
    pareto_Y: np.ndarray | None = None,
    seed: int = 42,
) -> Path:
    """Generate YOLO training/validation dataset directory for a given hardening regime."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    # The archived training run first rendered Random-Aug, then reused its noise
    # in both other regimes. Draw the reference parameters separately so training
    # can resume from any regime without relying on a previous renderer cache.
    reference_rng = np.random.default_rng(seed)

    # For each training scene: 1 clean frame + 2 augmented frames (total 300 train images)
    for idx, scene in enumerate(train_scenes):
        _write_yolo_sample(
            scene.image_rgb,
            scene.gt_boxes,
            scene.gt_classes,
            out_dir / "images/train" / f"{scene.frame_id}_clean.jpg",
            out_dir / "labels/train" / f"{scene.frame_id}_clean.txt",
        )
        for aug_k in range(2):
            reference = prior.x_to_dict(prior.u_to_x(reference_rng.random(prior.dim)))
            if regime == "random_aug":
                params = reference
            elif regime == "uniform_robo":
                # Discrete uniform corruption levels across individual physical axes (RoboBEV style)
                y_base = prior.mu_y.copy()
                axis = int(rng.choice([0, 2, 4, 7, 8, 9, 12]))
                sev = float(rng.choice([0.35, 0.60, 0.85]))
                u = prior.y_to_u(y_base)
                u[axis] = sev
                params = prior.x_to_dict(prior.u_to_x(u))
            elif regime == "pa_samis_guided":
                assert pareto_Y is not None and len(pareto_Y) > 0
                # Perturb a randomly drawn Stage 1 failure-cluster center.
                p_idx = int(rng.integers(0, len(pareto_Y)))
                y_aug = pareto_Y[p_idx] + rng.normal(0.0, 0.28, size=prior.dim) * prior.std_y
                params = prior.x_to_dict(prior.y_to_x(y_aug))
            else:
                raise ValueError(f"Unknown hardening regime: {regime}")

            deg_im, _ = simulator.render(
                scene, params, noise_seed_offset=idx * 31 + aug_k * 7,
                noise_reference_rain_density=reference["rain_density"],
            )
            _write_yolo_sample(
                deg_im,
                scene.gt_boxes,
                scene.gt_classes,
                out_dir / "images/train" / f"{scene.frame_id}_aug{aug_k}.jpg",
                out_dir / "labels/train" / f"{scene.frame_id}_aug{aug_k}.txt",
            )

    # The 15 clean validation images are used for checkpoint selection.
    for idx, scene in enumerate(val_scenes[:15]):
        _write_yolo_sample(
            scene.image_rgb,
            scene.gt_boxes,
            scene.gt_classes,
            out_dir / "images/val" / f"{scene.frame_id}_clean.jpg",
            out_dir / "labels/val" / f"{scene.frame_id}_clean.txt",
        )

    # Full 80-class COCO names yaml so pretrained weights remain intact
    names = {i: f"cls_{i}" for i in range(80)}
    names.update({0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"})
    yaml_path = out_dir / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "path": str(out_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": names,
            },
            f,
            sort_keys=False,
        )
    return yaml_path


def evaluate_detector_on_heldout(
    detector: BaseDetector,
    heldout_scenes: List[SceneFrame],
    prior: NaturalisticPrior,
    simulator: PhysicalScenarioSimulator,
    stress_Y: np.ndarray,
    conf_thresh: float = 0.20,
) -> Dict[str, float]:
    """Compute clean and stress metrics for a supplied set of frames."""

    def _eval_batch(images: List[np.ndarray], scenes: List[SceneFrame]) -> Tuple[float, float, float]:
        # Pool class-agnostic localization counts at IoU >= 0.50.
        tp, fp, fn = 0, 0, 0
        ious_all = []
        for idx in range(0, len(images), 8):
            dets = detector.predict_batch(images[idx : idx + 8], conf_thresh=conf_thresh)
            for sc, det in zip(scenes[idx : idx + 8], dets):
                n_gt, n_d = len(sc.gt_boxes), len(det.boxes)
                if n_gt == 0:
                    fp += n_d
                    continue
                if n_d == 0:
                    fn += n_gt
                    continue
                iou_mat = compute_iou_matrix(sc.gt_boxes, det.boxes)
                used_gt = set()
                order = np.argsort(-det.scores)
                for c in order:
                    best_r = int(np.argmax(iou_mat[:, c]))
                    if iou_mat[best_r, c] >= 0.50 and best_r not in used_gt:
                        tp += 1
                        used_gt.add(best_r)
                        ious_all.append(float(iou_mat[best_r, c]))
                    else:
                        fp += 1
                fn += n_gt - len(used_gt)
        rec = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        return float(rec), float(prec), float(f1)

    clean_imgs = [s.image_rgb for s in heldout_scenes]
    clean_rec, clean_prec, clean_f1 = _eval_batch(clean_imgs, heldout_scenes)

    # Pair each held-out scene with the corresponding stress vector.
    stress_imgs = []
    swpf_vals, picr_vals = [], []
    for i, sc in enumerate(heldout_scenes):
        y_s = stress_Y[i % len(stress_Y)]
        params = prior.x_to_dict(prior.y_to_x(y_s))
        deg, aux = simulator.render(sc, params, noise_seed_offset=7000 + i)
        stress_imgs.append(deg)
        det = detector.predict(deg, conf_thresh=conf_thresh)
        ev = evaluate_perception_and_risk(sc, det, params, aux)
        swpf_vals.append(ev.swpf)
        picr_vals.append(ev.picr)

    stress_rec, stress_prec, stress_f1 = _eval_batch(stress_imgs, heldout_scenes)
    return {
        "clean_recall": clean_rec,
        "clean_precision": clean_prec,
        "clean_f1": clean_f1,
        "stress_recall": stress_rec,
        "stress_precision": stress_prec,
        "stress_f1": stress_f1,
        "stress_mean_swpf": float(np.mean(swpf_vals)),
        "stress_mean_picr": float(np.mean(picr_vals)),
    }


def finetune_yolo_regime(
    base_weights: str,
    dataset_yaml: Path,
    run_dir: Path,
    epochs: int = 8,
    batch: int = 8,
    imgsz: int = 640,
    lr0: float = 1e-3,
    seed: int = 42,
) -> Path:
    """Lightweight fine-tuning of YOLO11m on RTX 4060 8GB GPU."""
    from ultralytics import YOLO

    model = YOLO(base_weights)
    model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=lr0,
        lrf=0.1,
        warmup_epochs=1.0,
        freeze=10,          # Freeze the first ten layers.
        mosaic=0.0,
        mixup=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        fliplr=0.5,
        workers=0,          # Windows multiprocessing safety
        device=0,
        project=str(run_dir.parent),
        name=run_dir.name,
        exist_ok=True,
        verbose=False,
        seed=seed,
        plots=False,
    )
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    return best_pt if best_pt.exists() else last_pt
