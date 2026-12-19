"""Experiment 1: Main Multi-Objective Optimization Benchmark (6 Algorithms x 10 Seeds).

Includes incremental per-seed checkpointing (`results/raw/exp1_ckpt.json`) for crash-safe
resumption. Compares:
  1. Sobol-RS
  2. NSGA-II
  3. MOEA/D
  4. RF-BO-DE (T-ITS'25) [Huang, Sun & Tian, IEEE T-ITS 2025]
  5. SE-GP-MOEA          [Classic SE/RBF GP without sqrt(d) prior]
  6. PA-SAMIS (HD-SA-MOEA) [Proposed]

Outputs:
  - results/raw/exp1_moea.json
  - results/raw/exp1_pareto_anchors.npy
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.cluster import KMeans

from pa_samis.optimizers.algorithms import (
    MOEADOptimizer,
    NSGA2Optimizer,
    RFBODEOptimizer,
    SobolRandomSearch,
    SurrogateAssistedMOEA,
)
from pa_samis.optimizers.pareto_utils import (
    compute_hypervolume,
    compute_igd_plus,
    extract_feasible_pareto,
)
from pa_samis.perception.detectors import build_detector
from pa_samis.priors.naturalistic_prior import NaturalisticPrior
from pa_samis.simulation.dataset_loader import (
    ScenarioBenchmarkEvaluator,
    load_kitti_subset,
    select_representative_ensemble,
)
from pa_samis.simulation.physical_degradation import PhysicalScenarioSimulator


def compute_failure_diversity(Y_fail: np.ndarray, prior: NaturalisticPrior) -> float:
    if len(Y_fail) < 2:
        return 0.0
    Z = (Y_fail - prior.mu_y[None, :]) / prior.std_y[None, :]
    if len(Z) > 100:
        Z = Z[:100]
    diff = Z[:, None, :] - Z[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=2))
    iu = np.triu_indices(len(Z), k=1)
    return float(np.mean(dmat[iu]))


def main(
    n_seeds: int = 10,
    budget: int = 180,
    k_frames: int = 3,
    out_dir: str = "results/raw",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "exp1_ckpt.json"

    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    frames = load_kitti_subset("data/kitti_subset", split="opt_bench")
    ensemble = select_representative_ensemble(frames, k=k_frames)
    detector = build_detector("yolo11m")
    sim = PhysicalScenarioSimulator(deterministic_seed=2026)

    ref_point = np.array([0.05, 3.50, 0.05], dtype=np.float64)
    exact_nll = lambda U: prior.neg_log_likelihood_norm(prior.u_to_y(U))

    optimizers = [
        SobolRandomSearch(),
        NSGA2Optimizer(pop_size=20),
        MOEADOptimizer(pop_size=20, n_neighbors=6),
        RFBODEOptimizer(n_init=28, batch_size=4, n_trees=24),
        SurrogateAssistedMOEA(
            name="SE-GP-MOEA",
            kernel="se",
            use_dim_prior=False,
            use_uncertainty=True,
            use_sotif_surrogate=True,
            n_init=28,
            batch_size=4,
            pool_size=220,
        ),
        SurrogateAssistedMOEA(
            name="PA-SAMIS (HD-SA-MOEA)",
            kernel="matern52",
            use_dim_prior=True,
            use_uncertainty=True,
            use_sotif_surrogate=True,
            exact_nll_fn=exact_nll,
            n_init=28,
            batch_size=4,
            pool_size=260,
        ),
    ]

    all_runs: Dict[str, List[dict]] = {opt.name: [] for opt in optimizers}
    if ckpt_path.exists():
        loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
        for k, v in loaded.items():
            if k in all_runs:
                all_runs[k] = v
        print(f"[EXP 1] Resuming from checkpoint: " + ", ".join(f"{k}:{len(v)}/{n_seeds}" for k, v in all_runs.items()))

    print(f"[EXP 1] Starting 6 algorithms x {n_seeds} seeds x budget={budget} on {len(ensemble)} KITTI scenes...")
    for opt in optimizers:
        done_seeds = {r["seed"] for r in all_runs[opt.name]}
        print(f"\n--- Running {opt.name} ({len(done_seeds)}/{n_seeds} cached) ---")
        for s_idx in range(n_seeds):
            seed = 100 + s_idx * 17
            if seed in done_seeds:
                continue
            evaluator = ScenarioBenchmarkEvaluator(
                scenes=ensemble,
                detector=detector,
                prior=prior,
                simulator=sim,
                enforce_sotif=True,
            )
            t0 = time.perf_counter()
            res = opt.optimize(
                eval_fn=evaluator.evaluate_u,
                dim=prior.dim,
                budget=budget,
                ref_point=ref_point,
                seed=seed,
            )
            elapsed = time.perf_counter() - t0
            _, Y, F, CV = res.arrays()
            pf_F, pf_idx = extract_feasible_pareto(F, CV)

            fail_mask = np.array([r.is_failure for r in res.records], dtype=bool)
            feas_mask = np.array([r.feasible for r in res.records], dtype=bool)
            Y_fail = Y[fail_mask]

            hv_final = compute_hypervolume(pf_F, ref_point)
            fdr = float(np.mean(fail_mask))
            feas_rate = float(np.mean(feas_mask))
            max_swpf_feas = (
                float(np.max([-F[i, 0] for i in range(len(F)) if feas_mask[i]]))
                if np.any(feas_mask)
                else 0.0
            )
            div = compute_failure_diversity(Y_fail, prior)

            print(
                f"  seed={seed} | HV={hv_final:.4f} | FDR={fdr*100:5.1f}% | "
                f"Feas={feas_rate*100:5.1f}% | maxSWPF={max_swpf_feas:.3f} | "
                f"Div={div:.2f} | {elapsed:.1f}s"
            )

            all_runs[opt.name].append(
                {
                    "seed": seed,
                    "hv_final": hv_final,
                    "fdr": fdr,
                    "n_failures": int(np.sum(fail_mask)),
                    "feasible_rate": feas_rate,
                    "max_swpf_feas": max_swpf_feas,
                    "failure_diversity": div,
                    "wall_time_s": elapsed,
                    "eval_steps": res.eval_steps,
                    "hv_history": res.hv_history,
                    "pareto_F": pf_F.tolist(),
                    "pareto_Y": Y[pf_idx].tolist() if len(pf_idx) > 0 else [],
                    "fail_Y": Y_fail[:60].tolist(),
                }
            )
            # Atomic per-seed checkpoint save
            ckpt_path.write_text(json.dumps(all_runs), encoding="utf-8")

    # Construct global empirical reference Pareto front across all algorithms & seeds for IGD+
    pooled_feasible_F = [
        np.asarray(r["pareto_F"], dtype=np.float64)
        for runs in all_runs.values()
        for r in runs
        if len(r["pareto_F"]) > 0
    ]
    if pooled_feasible_F:
        ref_front, _ = extract_feasible_pareto(np.vstack(pooled_feasible_F), None)
    else:
        ref_front = np.zeros((0, 3))

    for alg_name, runs in all_runs.items():
        for r in runs:
            pf_arr = np.asarray(r["pareto_F"], dtype=np.float64)
            r["igd_plus"] = compute_igd_plus(pf_arr, ref_front) if len(pf_arr) > 0 else float("inf")

    # Export pooled PA-SAMIS Stage-1 Pareto/failure anchors for Stage 2 & Exp 6
    anchor_blocks = [
        np.asarray(r["fail_Y"], dtype=np.float64)
        for r in all_runs["PA-SAMIS (HD-SA-MOEA)"]
        if len(r["fail_Y"]) > 0
    ]
    if anchor_blocks:
        anchors = np.vstack(anchor_blocks)
        if len(anchors) > 200:
            anchors = KMeans(n_clusters=200, n_init=5, random_state=42).fit(anchors).cluster_centers_
    else:
        anchors = prior.sample_y(40, np.random.default_rng(42))
    np.save(out_path / "exp1_pareto_anchors.npy", anchors)

    payload = {
        "n_seeds": n_seeds,
        "budget": budget,
        "k_frames": k_frames,
        "ensemble_frame_ids": [f.frame_id for f in ensemble],
        "ref_point": ref_point.tolist(),
        "ref_front": ref_front.tolist(),
        "runs": all_runs,
    }
    (out_path / "exp1_moea.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"\n[EXP 1 COMPLETE] Saved {out_path / 'exp1_moea.json'} & {len(anchors)} Stage-1 anchors.")


if __name__ == "__main__":
    main()
