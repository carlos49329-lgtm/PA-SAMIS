"""Publication-Grade IEEE T-ITS / SCI Q1 Vector Plotting Library (300 DPI PDF + PNG).

Produces all 8 high-density academic figures directly from saved experimental logs:
  Fig 1: Physical Simulation & Failure Gallery (Clean vs PA-SAMIS Critical Scenarios w/ GT & Pred boxes)
  Fig 2: Exp 1 Convergence Curves (HV vs Eval Budget, 10 seeds mean +- 95% CI) + Final HV/IGD+ Boxplots
  Fig 3: Exp 1 2D/3D Pareto Front Comparison (SWPF vs Naturalistic Implausibility vs PICR)
  Fig 4: Exp 2 Unbiased Risk Estimation Convergence (Running P_fail +- 95% CI vs N_ref + VRF & ESS bars)
  Fig 5: Exp 3 Cross-Architecture Vulnerability (YOLO11m vs RT-DETR-L vs Faster R-CNN Sobol S_Ti heatmap & radar)
  Fig 6: Exp 4 Component Ablation Study (Stage 1 HV/FDR + Stage 2 VRF/Max-Weight stability)
  Fig 7: Exp 5 Hyperparameter Sensitivity (alpha_0, M) & Dimensionality Scaling (d = 6, 10, 16)
  Fig 8: Exp 6 Closed-Loop Perception Hardening (Clean vs Stress Recall/F1 & Unbiased P_fail Reduction)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito / IEEE Colorblind-Safe Palette
PALETTE = {
    "PA-SAMIS (HD-SA-MOEA)": "#D55E00",     # Vermilion (Proposed - stands out crisply)
    "PA-MM-CE-AIS (Ours)": "#D55E00",
    "SE-GP-MOEA": "#0072B2",                # Blue
    "RF-BO-DE (T-ITS'25)": "#009E73",       # Bluish Green
    "MOEA/D": "#CC79A7",                    # Reddish Purple
    "NSGA-II": "#E69F00",                   # Orange
    "Sobol-RS": "#7F7F7F",                  # Neutral Gray
    "Crude MC": "#7F7F7F",
    "Single-Gaussian CE-IS": "#E69F00",
    "Vanilla MM-CE-IS": "#0072B2",
}


def setup_ieee_style() -> None:
    """Configure Matplotlib for clean IEEE Transactions / SCI Q1 vector PDF output."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_fig(fig: plt.Figure, stem: str, out_dirs: List[Path]) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf", format="pdf")
        fig.savefig(d / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)


def draw_detection_overlay(
    image_rgb: np.ndarray,
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
) -> np.ndarray:
    """Draw GT boxes (emerald green) and predicted boxes (vermilion) with de-cluttered labels."""
    vis = np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8).copy()
    h, w = vis.shape[:2]
    for b in gt_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (30, 215, 96), 2)

    # Sort predictions by descending confidence so highest-confidence labels take priority
    order = np.argsort(-np.asarray(pred_scores)) if len(pred_scores) > 0 else []
    placed_labels: List[Tuple[int, int]] = []
    for idx in order:
        b = pred_boxes[idx]
        sc = float(pred_scores[idx])
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (245, 70, 45), 2)

        lx = max(2, min(w - 34, x1))
        ly = max(13, y1 - 3)
        if any(abs(lx - px) < 30 and abs(ly - py) < 13 for px, py in placed_labels):
            continue
        placed_labels.append((lx, ly))
        txt = f"{sc:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.rectangle(vis, (lx - 1, ly - th - 2), (lx + tw + 2, ly + 2), (20, 20, 20), -1)
        cv2.putText(
            vis,
            txt,
            (lx, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 232, 95),
            1,
            cv2.LINE_AA,
        )
    return vis
