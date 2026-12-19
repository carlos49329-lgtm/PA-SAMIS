"""Experiment 6. Detector fine-tuning and held-out evaluation.

The first 100 frames provide 300 training images per augmentation regime.
Frames 0100–0114 select checkpoints. Frames 0115–0149 provide clean, replay
and three unused-center F1 comparisons. Each round draws 35 centers from the
74 unused during training. The risk estimator uses frames 0126, 0120 and 0119.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from pa_samis.hardening.closed_loop import build_hardening_dataset, finetune_yolo_regime
from pa_samis.priors.naturalistic_prior import NaturalisticPrior
from pa_samis.simulation.dataset_loader import load_kitti_subset
from pa_samis.simulation.physical_degradation import PhysicalScenarioSimulator
from scripts.refresh_patched_stage2 import refresh_exp6_clean35


def main(epochs: int = 8, out_dir: str = "results/raw") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    work_root = Path("data/cache/hardening_runs")
    work_root.mkdir(parents=True, exist_ok=True)

    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    train_scenes = load_kitti_subset("data/kitti_subset", split="opt_bench")
    all_ho = load_kitti_subset("data/kitti_subset", split="heldout_test")
    val_scenes = all_ho[:15]  # kitti_0100..0114 strictly for checkpoint selection

    sim = PhysicalScenarioSimulator(deterministic_seed=2026)
    anchor_path = out_path / "exp1_pareto_anchors.npy"
    anchors = np.load(anchor_path, allow_pickle=False)

    for label, regime_key in [
        ("Random-Aug Fine-Tune", "random_aug"),
        ("Uniform-Robo Fine-Tune", "uniform_robo"),
        ("PA-SAMIS Guided (Ours)", "pa_samis_guided"),
    ]:
        run_dir = work_root / f"train_{regime_key}"
        best_pt = run_dir / "weights" / "best.pt"
        if best_pt.exists():
            print(f"[EXP 6] Using existing checkpoint for {label}: {best_pt}")
            continue
        t0 = time.perf_counter()
        ds_dir = work_root / f"ds_{regime_key}"
        yaml_path = build_hardening_dataset(
            train_scenes=train_scenes,
            val_scenes=val_scenes,
            prior=prior,
            simulator=sim,
            regime=regime_key,
            out_dir=ds_dir,
            pareto_Y=anchors if regime_key == "pa_samis_guided" else None,
            seed=42,
        )
        finetune_yolo_regime(
            base_weights="yolo11m.pt",
            dataset_yaml=yaml_path,
            run_dir=run_dir,
            epochs=epochs,
            batch=8,
            imgsz=640,
            lr0=6e-4,
            seed=42,
        )
        print(f"  Fine-tuned {label} ({time.perf_counter()-t0:.1f}s)")

    # Use the same cluster bank for training and evaluation.
    refresh_exp6_clean35(raw_dir=out_path)


if __name__ == "__main__":
    main()
