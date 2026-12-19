"""Experiment 4. Search and importance sampling ablations over five seeds.

Stage 1 uses 180 evaluations and a pool of 200 candidates per variant. The
SE-GP variant also learns the second objective. The mean-only variant drops
objective uncertainty. The unconstrained search is scored by the same rule.

Stage 2 uses 120 adaptation and 200 frozen draws per run. Removing the center
bank also disables active-coordinate selection. Removing the defensive component
sets alpha_0 to zero and removes its deterministic bound on the weights.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from pa_samis.optimizers.algorithms import SurrogateAssistedMOEA
from pa_samis.optimizers.pareto_utils import compute_hypervolume, extract_feasible_pareto
from pa_samis.perception.detectors import build_detector
from pa_samis.priors.naturalistic_prior import NaturalisticPrior
from pa_samis.sampling.importance_sampling import run_adaptive_importance_sampling
from pa_samis.simulation.dataset_loader import (
    ScenarioBenchmarkEvaluator,
    load_kitti_subset,
    select_representative_ensemble,
)
from pa_samis.simulation.physical_degradation import PhysicalScenarioSimulator


def main(
    n_seeds: int = 5,
    budget: int = 180,
    k_frames: int = 3,
    out_dir: str = "results/raw",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    frames = load_kitti_subset("data/kitti_subset", split="opt_bench")
    ensemble = select_representative_ensemble(frames, k=k_frames)
    detector = build_detector("yolo11m")
    sim = PhysicalScenarioSimulator(deterministic_seed=2026)
    ref_point = np.array([0.05, 3.50, 0.05], dtype=np.float64)

    anchor_path = out_path / "exp1_pareto_anchors.npy"
    anchors = np.load(anchor_path, allow_pickle=False)

    exact_nll = lambda U: prior.neg_log_likelihood_norm(prior.u_to_y(U))
    stage1_variants = [
        ("PA-SAMIS (Full)", dict(kernel="matern52", use_dim_prior=True, use_uncertainty=True, use_sotif_surrogate=True, exact_nll_fn=exact_nll), True),
        ("w/o Matérn ARD Prior", dict(kernel="se", use_dim_prior=False, use_uncertainty=True, use_sotif_surrogate=True, exact_nll_fn=None), True),
        ("w/o Uncertainty Acq.", dict(kernel="matern52", use_dim_prior=True, use_uncertainty=False, use_sotif_surrogate=True, exact_nll_fn=exact_nll), True),
        ("w/o SOTIF Constraint", dict(kernel="matern52", use_dim_prior=True, use_uncertainty=True, use_sotif_surrogate=False, exact_nll_fn=exact_nll), False),
    ]

    ckpt_path = out_path / "exp4_ckpt.json"
    ck = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    s1_results: Dict[str, List[dict]] = {v[0]: ck.get("stage1_ablation", {}).get(v[0], []) for v in stage1_variants}
    print(f"[EXP 4] Running Stage 1 ablations ({n_seeds} seeds x budget={budget})...")
    for label, kw, enforce_sotif in stage1_variants:
        done_s = {r["seed"] for r in s1_results[label]}
        print(f"  Variant: {label} ({len(done_s)}/{n_seeds} cached)")
        opt = SurrogateAssistedMOEA(name=label, n_init=28, batch_size=4, pool_size=200, **kw)
        for s_idx in range(n_seeds):
            seed = 700 + s_idx * 13
            if seed in done_s:
                continue
            evaluator = ScenarioBenchmarkEvaluator(
                scenes=ensemble,
                detector=detector,
                prior=prior,
                simulator=sim,
                enforce_sotif=enforce_sotif,
            )
            res = opt.optimize(evaluator.evaluate_u, prior.dim, budget, ref_point, seed=seed)
            _, _, F, _ = res.arrays()
            # Score all variants using the same study-defined visibility and occlusion constraints.
            true_cv = np.array(
                [
                    max(0.0, evaluator.min_vis - r.visibility)
                    + max(0.0, r.realized_occ - evaluator.max_occ)
                    for r in res.records
                ],
                dtype=np.float64,
            )
            pf_F, _ = extract_feasible_pareto(F, true_cv)
            hv_sotif = compute_hypervolume(pf_F, ref_point)
            sotif_feas_rate = float(np.mean(true_cv <= 1e-9))
            sotif_fdr = float(np.mean([r.is_failure for r in res.records]))
            mean_vis = float(np.mean([r.visibility for r in res.records]))

            s1_results[label].append(
                {
                    "seed": seed,
                    "hv_sotif": hv_sotif,
                    "sotif_fdr": sotif_fdr,
                    "sotif_feas_rate": sotif_feas_rate,
                    "mean_visibility": mean_vis,
                }
            )
            ckpt_path.write_text(json.dumps({"stage1_ablation": s1_results, "stage2_ablation": ck.get("stage2_ablation", {})}), encoding="utf-8")
            print(f"    seed={seed} | SOTIF-HV={hv_sotif:.4f} | FDR={sotif_fdr*100:.1f}% | Feas={sotif_feas_rate*100:.1f}%")

    # Stage 2 Ablations
    s2_variants = [
        ("PA-MM-CE-AIS (Full)", dict(anchor_Y=anchors, n_components=4, alpha_def=0.10)),
        ("w/o Pareto Warm-Start", dict(anchor_Y=None, n_components=4, alpha_def=0.10)),
        ("w/o Defensive Mixture", dict(anchor_Y=anchors, n_components=4, alpha_def=0.0)),
    ]
    s2_results: Dict[str, List[dict]] = {v[0]: ck.get("stage2_ablation", {}).get(v[0], []) for v in s2_variants}
    evaluator = ScenarioBenchmarkEvaluator(ensemble, detector, prior, sim, enforce_sotif=True)

    print(f"\n[EXP 4] Running Stage 2 ablations ({n_seeds} seeds x 320 evals)...")
    for label, kw in s2_variants:
        done_s = {r["seed"] for r in s2_results[label]}
        print(f"  Variant: {label} ({len(done_s)}/{n_seeds} cached)")
        for s_idx in range(n_seeds):
            seed = 800 + s_idx * 13
            if seed in done_s:
                continue
            r_is = run_adaptive_importance_sampling(
                eval_y_fn=evaluator.evaluate_y_for_is,
                prior=prior,
                method_name=label,
                n_adapt_rounds=3,
                n_per_round=40,
                n_eval_samples=200,
                seed=seed,
                **kw,
            )
            s2_results[label].append(
                {
                    "seed": seed,
                    "p_fail_hat": r_is.p_fail_hat,
                    "std_err": r_is.std_err,
                    "rhw": r_is.rhw if np.isfinite(r_is.rhw) else None,
                    "ess_all": r_is.ess_all,
                    "ess_fail": r_is.ess_fail,
                    "max_weight": r_is.max_weight,
                    "raw_failure_rate": r_is.raw_failure_rate,
                }
            )
            ckpt_path.write_text(json.dumps({"stage1_ablation": s1_results, "stage2_ablation": s2_results}), encoding="utf-8")
            print(
                f"    seed={seed} | P={r_is.p_fail_hat:.5f} | SE={r_is.std_err:.5f} | "
                f"ESS_fail={r_is.ess_fail:.1f} | maxW={r_is.max_weight:.2f}"
            )

    payload = {
        "stage1_ablation": s1_results,
        "stage2_ablation": s2_results,
        "stage2_frozen_sampling": "iid",
    }
    with open(out_path / "exp4_ablation.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"\n[EXP 4 COMPLETE] Saved {out_path / 'exp4_ablation.json'}")


if __name__ == "__main__":
    main()
