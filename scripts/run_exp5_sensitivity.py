"""Experiment 5: Hyperparameter Sensitivity (alpha_0, M) & Dimensionality Scaling (d=6, 10, 16).

Part A — Defensive Weight Sweep: alpha_0 in {0.0, 0.05, 0.10, 0.20, 0.35} (5 seeds)
Part B — Mixture Component Sweep: M in {1, 2, 4, 6} (5 seeds)
Part C — Dimensionality Scaling: d in {6, 10, 16} comparing:
           PA-SAMIS (Matérn-5/2 ARD + sqrt(d) prior) vs SE-GP-MOEA vs NSGA-II (5 seeds)
         The observed HV gap is non-monotonic and largest at 16 dimensions.

Outputs:
  - results/raw/exp5_sensitivity.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from pa_samis.optimizers.algorithms import NSGA2Optimizer, SurrogateAssistedMOEA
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


def main(n_seeds: int = 5, k_frames: int = 3, out_dir: str = "results/raw") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    frames = load_kitti_subset("data/kitti_subset", split="opt_bench")
    ensemble = select_representative_ensemble(frames, k=k_frames)
    detector = build_detector("yolo11m")
    sim = PhysicalScenarioSimulator(deterministic_seed=2026)
    evaluator = ScenarioBenchmarkEvaluator(ensemble, detector, prior, sim, enforce_sotif=True)
    ref_point = np.array([0.05, 3.50, 0.05], dtype=np.float64)

    anchor_path = out_path / "exp1_pareto_anchors.npy"
    anchors = np.load(anchor_path) if anchor_path.exists() else None

    ckpt_path = out_path / "exp5_ckpt.json"
    ck = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}

    # Part A: Defensive weight alpha_0 sweep
    print("[EXP 5A] Sweeping defensive mixture weight alpha_0...")
    alpha_grid = [0.0, 0.05, 0.10, 0.20, 0.35]
    alpha_results: Dict[str, List[dict]] = ck.get("alpha_sweep", {})
    for a0 in alpha_grid:
        key = f"{a0:.2f}"
        if key in alpha_results and len(alpha_results[key]) >= n_seeds:
            print(f"  alpha_0={key} (cached)")
            continue
        alpha_results[key] = []
        for s_idx in range(n_seeds):
            seed = 900 + s_idx * 17
            r = run_adaptive_importance_sampling(
                eval_y_fn=evaluator.evaluate_y_for_is,
                prior=prior,
                method_name=f"alpha={a0}",
                anchor_Y=anchors,
                n_components=4,
                alpha_def=a0,
                n_adapt_rounds=3,
                n_per_round=35,
                n_eval_samples=195,
                seed=seed,
            )
            alpha_results[key].append(
                {
                    "seed": seed,
                    "p_fail_hat": r.p_fail_hat,
                    "std_err": r.std_err,
                    "ess_fail": r.ess_fail,
                    "max_weight": r.max_weight,
                }
            )
        ck["alpha_sweep"] = alpha_results
        ckpt_path.write_text(json.dumps(ck), encoding="utf-8")
        mean_se = float(np.mean([x["std_err"] for x in alpha_results[key]]))
        mean_mw = float(np.mean([x["max_weight"] for x in alpha_results[key]]))
        print(f"  alpha_0={key} -> mean SE={mean_se:.5f}, mean maxW={mean_mw:.2f}")

    # Part B: Mixture components M sweep
    print("\n[EXP 5B] Sweeping mixture components M...")
    m_grid = [1, 2, 4, 6]
    m_results: Dict[str, List[dict]] = ck.get("m_sweep", {})
    for m_comp in m_grid:
        key = str(m_comp)
        if key in m_results and len(m_results[key]) >= n_seeds:
            print(f"  M={m_comp} (cached)")
            continue
        m_results[key] = []
        for s_idx in range(n_seeds):
            seed = 950 + s_idx * 17
            r = run_adaptive_importance_sampling(
                eval_y_fn=evaluator.evaluate_y_for_is,
                prior=prior,
                method_name=f"M={m_comp}",
                anchor_Y=anchors,
                n_components=m_comp,
                alpha_def=0.10,
                n_adapt_rounds=3,
                n_per_round=35,
                n_eval_samples=195,
                seed=seed,
            )
            m_results[key].append(
                {
                    "seed": seed,
                    "p_fail_hat": r.p_fail_hat,
                    "std_err": r.std_err,
                    "ess_fail": r.ess_fail,
                    "raw_failure_rate": r.raw_failure_rate,
                }
            )
        ck["m_sweep"] = m_results
        ckpt_path.write_text(json.dumps(ck), encoding="utf-8")
        mean_se = float(np.mean([x["std_err"] for x in m_results[key]]))
        print(f"  M={m_comp} -> mean SE={mean_se:.5f}")

    # Part C: Dimensionality scaling d in {6, 10, 16} (active subsets of the 16 physical axes)
    print("\n[EXP 5C] Dimensionality scaling d in {6, 10, 16}...")
    dim_subsets = {
        6: [0, 2, 4, 7, 8, 12],
        10: [0, 1, 2, 4, 5, 7, 8, 9, 12, 14],
        16: list(range(16)),
    }
    base_u = prior.y_to_u(prior.mu_y)
    dim_results: Dict[str, Dict[str, List[float]]] = ck.get("dim_scaling", {})

    for d_sub, active_idx in dim_subsets.items():
        d_key = str(d_sub)
        dim_results.setdefault(d_key, {"PA-SAMIS (HD-SA-MOEA)": [], "SE-GP-MOEA": [], "NSGA-II": []})

        def _make_sub_eval(a_idx):
            def _eval_sub(u_sub: np.ndarray):
                u_full = base_u.copy()
                u_full[a_idx] = u_sub
                rec = evaluator.evaluate_u(u_full)
                rec.u = np.asarray(u_sub, dtype=np.float64).copy()
                return rec

            return _eval_sub

        def _make_sub_nll(a_idx):
            def _nll_sub(U_sub: np.ndarray) -> np.ndarray:
                U_full = np.tile(base_u[None, :], (len(U_sub), 1))
                U_full[:, a_idx] = U_sub
                return prior.neg_log_likelihood_norm(prior.u_to_y(U_full))

            return _nll_sub

        sub_eval = _make_sub_eval(active_idx)
        sub_nll = _make_sub_nll(active_idx)
        algs = [
            SurrogateAssistedMOEA("PA-SAMIS (HD-SA-MOEA)", kernel="matern52", use_dim_prior=True, exact_nll_fn=sub_nll, n_init=24, batch_size=4, pool_size=220),
            SurrogateAssistedMOEA("SE-GP-MOEA", kernel="se", use_dim_prior=False, n_init=24, batch_size=4, pool_size=180),
            NSGA2Optimizer(pop_size=20),
        ]
        for alg in algs:
            if len(dim_results[d_key][alg.name]) >= n_seeds:
                print(f"  d={d_sub:2d} | {alg.name:22s} (cached)")
                continue
            dim_results[d_key][alg.name] = []
            for s_idx in range(n_seeds):
                seed = 1000 + d_sub * 100 + s_idx * 13
                res = alg.optimize(sub_eval, d_sub, budget=150, ref_point=ref_point, seed=seed)
                _, _, F, CV = res.arrays()
                pf, _ = extract_feasible_pareto(F, CV)
                hv = compute_hypervolume(pf, ref_point)
                dim_results[d_key][alg.name].append(hv)
            ck["dim_scaling"] = dim_results
            ckpt_path.write_text(json.dumps(ck), encoding="utf-8")
            print(f"  d={d_sub:2d} | {alg.name:22s} -> HV = {np.mean(dim_results[d_key][alg.name]):.4f}")

    payload = {
        "frozen_sampling": "iid",
        "alpha_sweep": alpha_results,
        "m_sweep": m_results,
        "dim_scaling": dim_results,
    }
    with open(out_path / "exp5_sensitivity.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"\n[EXP 5 COMPLETE] Saved {out_path / 'exp5_sensitivity.json'}")


if __name__ == "__main__":
    main()
