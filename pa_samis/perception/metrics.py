"""Safety-Weighted Perception Failure (SWPF) & Perception-Induced Closed-Loop Risk (PICR).

Quantifies:
  1. SWPF in [0, 1]: Ego-corridor safety-weighted detection degradation (miss rate,
     IoU drop, confidence collapse, and ego-corridor phantom false positives).
  2. PICR in [0, 1]: Closed-loop kinematic collision risk induced by perception
     confirmation delay, wet-road tire friction reduction, ego speed, and lead
     target emergency deceleration (DRAC / a_max mapping).
  3. Exact binary rare-event indicator I(x) in {0, 1} for unbiased risk estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

from pa_samis.perception.detectors import DetectionOutput
from pa_samis.simulation.physical_degradation import SceneFrame


@dataclass
class PerceptionEvaluation:
    swpf: float                # Safety-Weighted Perception Failure in [0, 1]
    picr: float                # Perception-Induced Closed-Loop Risk in [0, 1]
    miss_rate: float           # Fraction of GT targets missed (IoU < 0.30)
    mean_iou: float            # Mean matched IoU across GT targets
    mean_conf: float           # Mean matched confidence across GT targets
    corridor_fp: int           # False positives inside central ego corridor
    visibility_score: float    # ISO 21448 SOTIF visibility score in [0, 1]
    realized_occ: float        # Realized occlusion ratio on primary target
    feasible: bool             # Whether SOTIF constraints g_1(x) <= 0, g_2(x) <= 0 hold
    constraint_violation: float  # Total positive constraint violation (>= 0)
    is_failure: bool           # Binary safety-critical rare-event indicator I(x)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between boxes_a (N,4) and boxes_b (M,4)."""
    n, m = len(boxes_a), len(boxes_b)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter + 1e-6
    return (inter / union).astype(np.float32)


def evaluate_perception_and_risk(
    scene: SceneFrame,
    det: DetectionOutput,
    params: Dict[str, float],
    sim_aux: Dict[str, float],
    min_vis: float = 0.35,
    max_occ: float = 0.50,
    swpf_thresh: float = 0.55,
    picr_thresh: float = 0.45,
    severe_swpf_thresh: float = 0.72,
) -> PerceptionEvaluation:
    """Compute SWPF, PICR, SOTIF feasibility, and failure indicator for one evaluation."""
    h, w, _ = scene.image_rgb.shape
    n_gt = len(scene.gt_boxes)
    n_det = len(det.boxes)

    matched_iou = np.zeros(n_gt, dtype=np.float32)
    matched_conf = np.zeros(n_gt, dtype=np.float32)
    matched_det_flags = np.zeros(n_det, dtype=bool)

    if n_gt > 0 and n_det > 0:
        iou_mat = compute_iou_matrix(scene.gt_boxes, det.boxes)
        # Class-consistent bonus: mild penalty for class confusion (e.g., cyclist vs pedestrian)
        cls_match = (scene.gt_classes[:, None] == det.classes[None, :]).astype(np.float32)
        score_mat = iou_mat * (0.75 + 0.25 * cls_match) * (0.5 + 0.5 * det.scores[None, :])
        row_ind, col_ind = linear_sum_assignment(-score_mat)
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= 0.25:
                matched_iou[r] = float(iou_mat[r, c])
                matched_conf[r] = float(det.scores[c]) * (1.0 if cls_match[r, c] > 0 else 0.7)
                matched_det_flags[c] = True

    # Per-object smooth perception degradation e_i in [0, 1]
    # Uses smooth quality q_i = IoU^0.6 * Conf^0.4 for matched targets; 0 if missed (IoU < 0.30)
    is_hit = matched_iou >= 0.30
    quality = np.where(
        is_hit,
        np.power(np.clip(matched_iou, 0.0, 1.0), 0.60)
        * np.power(np.clip(matched_conf, 0.0, 1.0), 0.40),
        0.0,
    )
    per_obj_err = 1.0 - quality

    # Count phantom false positives in ego corridor (horizontal central 50%)
    corridor_fp = 0
    for c in range(n_det):
        if not matched_det_flags[c] and det.scores[c] >= 0.35:
            cx_norm = 0.5 * (det.boxes[c, 0] + det.boxes[c, 2]) / max(w, 1)
            if 0.25 <= cx_norm <= 0.75:
                corridor_fp += 1

    if n_gt > 0:
        swpf_core = float(np.dot(scene.gt_weights, per_obj_err))
        miss_rate = float(np.mean(~is_hit))
        mean_iou = float(np.mean(matched_iou))
        mean_conf = float(np.mean(matched_conf))
    else:
        swpf_core, miss_rate, mean_iou, mean_conf = 0.0, 0.0, 0.0, 0.0

    fp_penalty = 0.08 * min(corridor_fp, 4) / 4.0
    swpf = float(np.clip(swpf_core + fp_penalty, 0.0, 1.0))

    # Closed-Loop Kinematic Risk (PICR):
    # Quantifies perception-induced braking risk escalation: confirmation delay delta_tau
    # scales with per-object perception failure e_i, shrinking available braking distance
    # under wet-road tire friction reduction a_max(R_d) and lead target deceleration.
    v_ego = float(params["ego_speed_mps"])
    a_lead = float(params["target_decel_mps2"])
    rain_d = float(params["rain_density"])
    tau_base = 0.25       # Nominal system actuation latency (s)
    tau_perc_max = 1.75   # Max perception-drop confirmation delay (s)
    a_max = 8.0 * (1.0 - 0.25 * np.clip(rain_d, 0.0, 1.0))  # Wet-road friction limit (m/s^2)

    if n_gt > 0:
        delta_tau = tau_perc_max * np.power(per_obj_err, 1.35)
        total_tau = tau_base + delta_tau
        # Distance consumed during perception-delayed reaction
        d_consumed = v_ego * delta_tau + 0.35 * a_lead * (total_tau ** 2)
        d_rem = np.maximum(1.5, scene.gt_depths - d_consumed)
        # Required deceleration to avoid collision (DRAC) relative to wet-road friction limit
        drac_ratio = (v_ego ** 2) / (2.0 * d_rem * a_max)
        # Perception-induced risk coupling: scales smoothly with both kinematic criticality & e_i
        obj_risk = expit(2.2 * (drac_ratio - 1.15)) * (0.20 + 0.80 * per_obj_err)
        picr = float(
            np.clip(
                0.55 * float(np.dot(scene.gt_weights, obj_risk))
                + 0.45 * float(np.max(obj_risk)),
                0.0,
                1.0,
            )
        )
    else:
        picr = 0.0

    # ISO 21448 SOTIF visibility and occlusion feasibility constraints
    vis_score = float(sim_aux["visibility_score"])
    realized_occ = float(sim_aux["realized_occ"])
    viol_vis = max(0.0, min_vis - vis_score)
    viol_occ = max(0.0, realized_occ - max_occ)
    total_viol = float(viol_vis + viol_occ)
    feasible = total_viol <= 1e-9

    # Safety-critical rare-event failure indicator I(x)
    # Only SOTIF-feasible (human-visible) severe failures count toward SOTIF risk!
    is_failure = bool(
        feasible
        and (
            (swpf >= swpf_thresh and picr >= picr_thresh)
            or (swpf >= severe_swpf_thresh)
        )
    )

    return PerceptionEvaluation(
        swpf=swpf,
        picr=picr,
        miss_rate=miss_rate,
        mean_iou=mean_iou,
        mean_conf=mean_conf,
        corridor_fp=corridor_fp,
        visibility_score=vis_score,
        realized_occ=realized_occ,
        feasible=feasible,
        constraint_violation=total_viol,
        is_failure=is_failure,
    )
