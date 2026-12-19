"""Experiment 2. Failure probability estimation on the three fixed search frames.

The independent reference uses 2,500 prior draws. Each of ten seeds gets 320
calls per estimator. Crude MC uses all 320 draws from the assumed prior. The
three adaptive methods use 3 x 40 fitting draws and 200 fresh i.i.d. draws.
The one- and four-component baselines use no center bank and alpha_0 = 0.05.
PA-MM-CE-AIS uses four components, alpha_0 = 0.10 and the shared bank from
the 1,800 evaluations of PA-SAMIS in Experiment 1.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from pa_samis.perception.detectors import build_detector
from pa_samis.priors.naturalistic_prior import NaturalisticPrior
from pa_samis.sampling.importance_sampling import (
    run_adaptive_importance_sampling,
    run_crude_monte_carlo,
)
from pa_samis.simulation.dataset_loader import (
    ScenarioBenchmarkEvaluator,
    load_kitti_subset,
    select_representative_ensemble,
)
from pa_samis.simulation.physical_degradation import PhysicalScenarioSimulator


def _serialize_res(r) -> dict:
    return {
        "method": r.method,
        "seed": r.seed,
        "p_fail_hat": r.p_fail_hat,
        "std_err": r.std_err,
        "ci_low": r.ci_low,
        "ci_high": r.ci_high,
        "rhw": r.rhw if np.isfinite(r.rhw) else None,
        "ess_all": r.ess_all,
        "ess_fail": r.ess_fail,
        "max_weight": r.max_weight,
        "raw_failure_rate": r.raw_failure_rate,
        "n_adapt_evals": r.n_adapt_evals,
        "n_eval_samples": r.n_eval_samples,
        "total_evals": r.total_evals,
        "running_n": r.running_n,
        "running_est": r.running_est,
        "running_se": r.running_se,
        "running_rhw": [x if np.isfinite(x) else None for x in r.running_rhw],
    }


def main(
    n_ref: int = 2500,
    n_seeds: int = 10,
    n_total: int = 320,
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

    anchor_path = out_path / "exp1_pareto_anchors.npy"
    anchors = np.load(anchor_path, allow_pickle=False)
    print(f"[EXP 2] Loaded {len(anchors)} Stage 1 failure-cluster centers.")

    evaluator = ScenarioBenchmarkEvaluator(
        scenes=ensemble,
        detector=detector,
        prior=prior,
        simulator=sim,
        enforce_sotif=True,
    )

    ckpt_path = out_path / "exp2_iid_ckpt.json"
    ref_res_dict = None
    results: Dict[str, List[dict]] = {
        "Crude MC": [],
        "Single-Gaussian CE-IS": [],
        "Vanilla MM-CE-IS": [],
        "PA-MM-CE-AIS (Ours)": [],
    }
    if ckpt_path.exists():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        ref_res_dict = ck.get("ref_cmc")
        for m in results:
            if m in ck.get("runs", {}):
                results[m] = ck["runs"][m]
        print(f"[EXP 2] Resumed checkpoint: ref={'OK' if ref_res_dict else 'NO'}, seeds={len(results['PA-MM-CE-AIS (Ours)'])}/{n_seeds}")

    # The reference is an independent Monte Carlo estimate with sampling error.
    if ref_res_dict is None:
        print(f"[EXP 2] Computing independent crude MC reference (N_ref={n_ref})...")
        t0 = time.perf_counter()
        ref_res = run_crude_monte_carlo(
            eval_y_fn=evaluator.evaluate_y_for_is,
            prior=prior,
            n_samples=n_ref,
            seed=99999,
            stride=100,
        )
        ref_res_dict = _serialize_res(ref_res)
        ckpt_path.write_text(json.dumps({"ref_cmc": ref_res_dict, "runs": results}), encoding="utf-8")
        print(
            f"  Reference P_fail_ref = {ref_res.p_fail_hat:.5f} +- {1.96*ref_res.std_err:.5f} "
            f"(raw hits={int(round(ref_res.raw_failure_rate*n_ref))}/{n_ref}, {time.perf_counter()-t0:.1f}s)"
        )

    # Step 2: Compare 4 estimators x 10 independent seeds at N_tot = 320
    n_adapt_rounds = 3
    n_per_round = 40
    n_eval = n_total - n_adapt_rounds * n_per_round  # 200 independent frozen samples

    done_seeds = {r["seed"] for r in results["PA-MM-CE-AIS (Ours)"]}
    for s_idx in range(n_seeds):
        seed = 300 + s_idx * 23
        if seed in done_seeds:
            continue
        print(f"\n[EXP 2] Seed {s_idx+1}/{n_seeds} (seed={seed}):")

        r_mc = run_crude_monte_carlo(
            eval_y_fn=evaluator.evaluate_y_for_is,
            prior=prior,
            n_samples=n_total,
            seed=seed,
            stride=25,
        )
        results["Crude MC"].append(_serialize_res(r_mc))
        print(f"  Crude MC             : P={r_mc.p_fail_hat:.5f} | SE={r_mc.std_err:.5f} | hits={r_mc.raw_failure_rate*100:.1f}%")

        r_sg = run_adaptive_importance_sampling(
            eval_y_fn=evaluator.evaluate_y_for_is,
            prior=prior,
            method_name="Single-Gaussian CE-IS",
            anchor_Y=None,
            n_components=1,
            alpha_def=0.05,
            n_adapt_rounds=n_adapt_rounds,
            n_per_round=n_per_round,
            n_eval_samples=n_eval,
            seed=seed,
            stride=25,
        )
        results["Single-Gaussian CE-IS"].append(_serialize_res(r_sg))
        print(f"  Single-Gaussian CE-IS: P={r_sg.p_fail_hat:.5f} | SE={r_sg.std_err:.5f} | hits={r_sg.raw_failure_rate*100:.1f}% | maxW={r_sg.max_weight:.2f}")

        r_vm = run_adaptive_importance_sampling(
            eval_y_fn=evaluator.evaluate_y_for_is,
            prior=prior,
            method_name="Vanilla MM-CE-IS",
            anchor_Y=None,
            n_components=4,
            alpha_def=0.05,
            n_adapt_rounds=n_adapt_rounds,
            n_per_round=n_per_round,
            n_eval_samples=n_eval,
            seed=seed,
            stride=25,
        )
        results["Vanilla MM-CE-IS"].append(_serialize_res(r_vm))
        print(f"  Vanilla MM-CE-IS     : P={r_vm.p_fail_hat:.5f} | SE={r_vm.std_err:.5f} | hits={r_vm.raw_failure_rate*100:.1f}% | maxW={r_vm.max_weight:.2f}")

        r_ours = run_adaptive_importance_sampling(
            eval_y_fn=evaluator.evaluate_y_for_is,
            prior=prior,
            method_name="PA-MM-CE-AIS (Ours)",
            anchor_Y=anchors,
            n_components=4,
            alpha_def=0.10,
            n_adapt_rounds=n_adapt_rounds,
            n_per_round=n_per_round,
            n_eval_samples=n_eval,
            seed=seed,
            stride=25,
        )
        results["PA-MM-CE-AIS (Ours)"].append(_serialize_res(r_ours))
        print(f"  PA-MM-CE-AIS (Ours)  : P={r_ours.p_fail_hat:.5f} | SE={r_ours.std_err:.5f} | hits={r_ours.raw_failure_rate*100:.1f}% | maxW={r_ours.max_weight:.2f}")
        ckpt_path.write_text(json.dumps({"ref_cmc": ref_res_dict, "runs": results}), encoding="utf-8")

    payload = {
        "frozen_sampling": "iid",
        "n_ref": n_ref,
        "n_seeds": n_seeds,
        "n_total": n_total,
        "ref_cmc": ref_res_dict,
        "runs": results,
    }
    with open(out_path / "exp2_risk.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"\n[EXP 2 COMPLETE] Saved {out_path / 'exp2_risk.json'}")


if __name__ == "__main__":
    main()
