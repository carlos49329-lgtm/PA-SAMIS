"""Experiment 3. Compare YOLO11m, RT-DETR-L and Faster R-CNN FPNv2.

Each detector has three search runs of 160 evaluations and three risk runs of
300 evaluations (105 adaptation and 195 frozen draws). A separate exploratory
Sobol analysis uses 432 evaluations per model on the independent unit cube.
The saved critical scenario vectors support the examples in Figure 2.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import saltelli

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


def run_sobol_sensitivity(
    evaluator: ScenarioBenchmarkEvaluator,
    prior: NaturalisticPrior,
    n_base: int = 32,
) -> Dict[str, List[float]]:
    """Saltelli Sobol first-order (S1) and total-order (ST) sensitivity for SWPF & PICR."""
    problem = {
        "num_vars": prior.dim,
        "names": prior.names,
        "bounds": [[0.0, 1.0] for _ in range(prior.dim)],
    }
    param_values = saltelli.sample(problem, n_base, calc_second_order=False)
    swpf_vals = np.zeros(len(param_values), dtype=np.float64)
    picr_vals = np.zeros(len(param_values), dtype=np.float64)
    for i, u in enumerate(param_values):
        rec = evaluator.evaluate_u(u)
        swpf_vals[i] = rec.swpf
        picr_vals[i] = rec.picr

    si_swpf = sobol_analyze.analyze(problem, swpf_vals, calc_second_order=False, seed=42)
    si_picr = sobol_analyze.analyze(problem, picr_vals, calc_second_order=False, seed=42)
    return {
        "names": prior.names,
        "groups": prior.groups,
        "swpf_S1": np.clip(si_swpf["S1"], 0.0, 1.0).tolist(),
        "swpf_ST": np.clip(si_swpf["ST"], 0.0, 1.0).tolist(),
        "swpf_ST_conf": si_swpf["ST_conf"].tolist(),
        "picr_S1": np.clip(si_picr["S1"], 0.0, 1.0).tolist(),
        "picr_ST": np.clip(si_picr["ST"], 0.0, 1.0).tolist(),
    }


def main(
    n_seeds: int = 3,
    budget: int = 160,
    k_frames: int = 3,
    out_dir: str = "results/raw",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    frames = load_kitti_subset("data/kitti_subset", split="opt_bench")
    ensemble = select_representative_ensemble(frames, k=k_frames)
    sim = PhysicalScenarioSimulator(deterministic_seed=2026)
    ref_point = np.array([0.05, 3.50, 0.05], dtype=np.float64)

    archs = [
        ("yolo11m", "YOLO11m (CNN)"),
        ("rtdetr-l", "RT-DETR-L (Transformer)"),
        ("fasterrcnn", "Faster R-CNN (Two-Stage)"),
    ]

    # Use the same shared bank and warm start as refresh_exp3_stage2_iid.
    anchors_yolo = np.load(out_path / "exp1_pareto_anchors.npy", allow_pickle=False)
    ckpt_path = out_path / "exp3_iid_bank_ckpt.json"
    output = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    for arch_key, arch_label in archs:
        if arch_label in output:
            print(f"[EXP 3] Skipping cached architecture: {arch_label}")
            continue
        print(f"\n=== [EXP 3] Evaluating Architecture: {arch_label} ===")
        t0 = time.perf_counter()
        detector = build_detector(arch_key)
        evaluator = ScenarioBenchmarkEvaluator(
            scenes=ensemble,
            detector=detector,
            prior=prior,
            simulator=sim,
            enforce_sotif=True,
        )

        # Clean baseline evaluation
        p_clean = prior.x_to_dict(prior.low)
        p_clean["illumination_gamma"] = 1.0
        p_clean["contrast_shift"] = 1.0
        y_clean = prior.x_to_y(np.array([p_clean[n] for n in prior.names]))
        clean_rec, _ = evaluator._evaluate_y_core(y_clean)
        print(f"  Clean Baseline -> SWPF={clean_rec.swpf:.3f}, PICR={clean_rec.picr:.3f}, MissRate={clean_rec.meta['miss_rate']*100:.1f}%")

        # Stage 1 PA-SAMIS (3 seeds)
        exact_nll = lambda U: prior.neg_log_likelihood_norm(prior.u_to_y(U))
        opt = SurrogateAssistedMOEA(
            name="PA-SAMIS (HD-SA-MOEA)",
            kernel="matern52",
            use_dim_prior=True,
            use_uncertainty=True,
            use_sotif_surrogate=True,
            exact_nll_fn=exact_nll,
            n_init=28,
            batch_size=4,
            pool_size=240,
        )
        stage1_runs = []
        best_critical_y = None
        best_crit_score = -1e9

        for s_idx in range(n_seeds):
            seed = 500 + s_idx * 19
            res = opt.optimize(evaluator.evaluate_u, prior.dim, budget, ref_point, seed=seed)
            _, _, F, CV = res.arrays()
            pf_F, _ = extract_feasible_pareto(F, CV)
            hv = compute_hypervolume(pf_F, ref_point)
            fail_mask = np.array([r.is_failure for r in res.records], dtype=bool)

            # Select a feasible failure using severity and prior departure.
            for rec in res.records:
                if rec.feasible and rec.is_failure and rec.visibility >= 0.42:
                    sc = rec.swpf + 0.5 * rec.picr - 0.35 * rec.meta["f_nll"]
                    if sc > best_crit_score:
                        best_crit_score = sc
                        best_critical_y = rec.y.copy()

            stage1_runs.append(
                {
                    "seed": seed,
                    "hv": hv,
                    "fdr": float(np.mean(fail_mask)),
                    "pareto_F": pf_F.tolist(),
                }
            )
            print(f"  Stage 1 seed={seed} -> HV={hv:.4f}, FDR={np.mean(fail_mask)*100:.1f}%")

        anchors = anchors_yolo
        if arch_key != "yolo11m" and best_critical_y is not None:
            rng_a = np.random.default_rng(777)
            offsets = rng_a.normal(0.0, 0.25, size=(12, prior.dim)) * prior.std_y[None, :]
            anchors = np.vstack([best_critical_y[None, :] + offsets, anchors_yolo[:24]])

        # Stage 2 risk estimate under the assumed prior (3 seeds x 300 evaluations)
        stage2_runs = []
        for s_idx in range(n_seeds):
            seed = 600 + s_idx * 19
            r_is = run_adaptive_importance_sampling(
                eval_y_fn=evaluator.evaluate_y_for_is,
                prior=prior,
                method_name=f"PA-MM-CE-AIS ({arch_label})",
                anchor_Y=anchors,
                n_components=4,
                alpha_def=0.10,
                n_adapt_rounds=3,
                n_per_round=35,
                n_eval_samples=195,
                seed=seed,
            )
            stage2_runs.append(
                {
                    "seed": seed,
                    "p_fail_hat": r_is.p_fail_hat,
                    "std_err": r_is.std_err,
                    "rhw": r_is.rhw if np.isfinite(r_is.rhw) else None,
                    "ess_fail": r_is.ess_fail,
                    "raw_failure_rate": r_is.raw_failure_rate,
                }
            )
            print(f"  Stage 2 seed={seed} -> P_fail={r_is.p_fail_hat:.5f} +- {1.96*r_is.std_err:.5f}")

        # Sobol Global Sensitivity Analysis (N_base = 24 -> 432 evals)
        print(f"  Running Sobol Saltelli global sensitivity analysis (432 evals)...")
        sobol_res = run_sobol_sensitivity(evaluator, prior, n_base=24)

        top3_idx = np.argsort(-np.array(sobol_res["swpf_ST"]))[:3]
        top3_str = ", ".join(f"{prior.names[i]}({sobol_res['swpf_ST'][i]:.2f})" for i in top3_idx)
        print(f"  Top-3 Sobol ST factors for {arch_label}: {top3_str} | Total elapsed: {time.perf_counter()-t0:.1f}s")

        output[arch_label] = {
            "arch_key": arch_key,
            "clean_swpf": clean_rec.swpf,
            "clean_picr": clean_rec.picr,
            "clean_miss_rate": clean_rec.meta["miss_rate"],
            "stage1_runs": stage1_runs,
            "stage2_runs": stage2_runs,
            "sobol": sobol_res,
            "best_critical_y": best_critical_y.tolist() if best_critical_y is not None else None,
        }
        ckpt_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    output["_stage2_frozen_sampling"] = "iid"
    with open(out_path / "exp3_cross_arch.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"\n[EXP 3 COMPLETE] Saved {out_path / 'exp3_cross_arch.json'}")


if __name__ == "__main__":
    main()
