"""Refresh frozen-proposal risk estimates and evaluate the four Exp 6 checkpoints.

Exp 6 uses frames 0115–0149 for clean, replay and three unused-center evaluations.
The 15 validation frames used to select checkpoints are excluded. Intervals use
10,000 paired, frame-level bootstrap draws. Separate risk runs use a three-frame
subset of the test set. Each run draws fresh i.i.d. samples after adaptation.

The other routines refresh the importance sampling runs in Experiments 2–5,
retaining the existing search, sensitivity and crude Monte Carlo results.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from pa_samis.perception.detectors import UltralyticsDetector, build_detector
from pa_samis.perception.metrics import compute_iou_matrix, evaluate_perception_and_risk
from pa_samis.priors.naturalistic_prior import NaturalisticPrior
from pa_samis.sampling.importance_sampling import run_adaptive_importance_sampling
from pa_samis.simulation.dataset_loader import (
    ScenarioBenchmarkEvaluator,
    load_kitti_subset,
    select_representative_ensemble,
)
from pa_samis.simulation.physical_degradation import PhysicalScenarioSimulator

RAW_DIR = Path("results/raw")


def _serialize_is(r) -> dict:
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


def _summarize_counts(rows: np.ndarray) -> dict:
    tp, fp, fn = [int(x) for x in np.sum(rows, axis=0)]
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * tp / max(1, 2 * tp + fp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }


def refresh_exp6_clean35(raw_dir: Path = RAW_DIR, *, on_prediction=None, localization_dtype=None):
    """Evaluate saved checkpoints with the Exp 1 bank in raw_dir and save Exp 6 there.

    An optional observer receives (model_key, condition, frame, detection) for
    each localization prediction. It should treat the supplied objects as read-only.
    For a localization-only control, pass "fp16" or "fp32". These calls return
    the counts without running the risk estimator or writing the main archive.
    """
    if localization_dtype not in (None, "fp16", "fp32"):
        raise ValueError("Unknown localization precision")
    print("\n================ [1/5] EXP 6: Clean 35-Frame Test + Patched i.i.d. Risk ================")
    t0 = time.perf_counter()
    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    all_ho = load_kitti_subset("data/kitti_subset", split="heldout_test")
    assert [f.frame_id for f in all_ho] == [f"kitti_{i:04d}" for i in range(100, 150)]
    val_frames = all_ho[:15]
    test_frames = all_ho[15:]  # kitti_0115 .. kitti_0149, excluded from checkpoint selection
    clean_ensemble = select_representative_ensemble(test_frames, k=3)
    print(f"  Val frames (15): {val_frames[0].frame_id}..{val_frames[-1].frame_id}")
    print(f"  Test frames (35): {test_frames[0].frame_id}..{test_frames[-1].frame_id}")
    print(f"  Clean 3-frame risk ensemble: {[s.frame_id for s in clean_ensemble]}")

    anchors = np.load(raw_dir / "exp1_pareto_anchors.npy", allow_pickle=False)
    sim = PhysicalScenarioSimulator(deterministic_seed=2026)

    # Exact replay perturbations over original 50 order, then slice to 35 test frames
    rng_s = np.random.default_rng(202612)
    ix_50 = rng_s.integers(0, len(anchors), size=len(all_ho))
    Y_50 = anchors[ix_50] + rng_s.normal(0.0, 0.35, size=(len(all_ho), prior.dim)) * prior.std_y[None, :]

    # Recover exact center indices drawn during guided training (seed=42, 200 draws)
    rng_tr = np.random.default_rng(42)
    used_centers = set()
    for _ in range(200):
        used_centers.add(int(rng_tr.integers(0, len(anchors))))
        rng_tr.normal(0.0, 0.28, size=prior.dim)
    unused_pool = np.setdiff1d(np.arange(len(anchors)), sorted(used_centers))
    print(f"  Unused center pool size: {len(unused_pool)} (shared in test35 replay: {sum(int(i in used_centers) for i in ix_50[15:])}/35)")

    # Pre-render exact test35 image sets (clean, replay stress, and 3 unused-center rounds)
    batches: Dict[str, List[np.ndarray]] = {"clean": [f.image_rgb for f in test_frames], "stress": []}
    stress_params_35 = []
    stress_aux_35 = []
    for j, f in enumerate(test_frames):
        orig_i = 15 + j
        par = prior.x_to_dict(prior.y_to_x(Y_50[orig_i]))
        deg, aux = sim.render(f, par, noise_seed_offset=7000 + orig_i)
        batches["stress"].append(deg)
        stress_params_35.append(par)
        stress_aux_35.append(aux)

    for r_idx, r_seed in enumerate([202613, 202614, 202615], start=1):
        rnd = np.random.default_rng(r_seed)
        sel = rnd.choice(unused_pool, size=35, replace=False)
        yy = anchors[sel] + rnd.normal(0.0, 0.35, size=(35, prior.dim)) * prior.std_y[None, :]
        key = f"unused_{r_idx}"
        batches[key] = []
        for j, f in enumerate(test_frames):
            par = prior.x_to_dict(prior.y_to_x(yy[j]))
            # Pair each unused-center draw with the reference replay noise.
            deg, _ = sim.render(
                f, par, noise_seed_offset=7000 + 15 + j,
                noise_reference_rain_density=stress_params_35[j]["rain_density"],
            )
            batches[key].append(deg)

    def _frame_counts(sc, det) -> List[int]:
        # This class-agnostic metric counts unmatched traffic detections as FPs,
        # including detections on filtered annotations. No DontCare masking is used.
        iou = compute_iou_matrix(sc.gt_boxes, det.boxes)
        hit = set()
        if len(sc.gt_boxes) > 0 and len(det.boxes) > 0:
            for c in np.argsort(-det.scores):
                r = int(np.argmax(iou[:, c]))
                if iou[r, c] >= 0.50 and r not in hit:
                    hit.add(r)
        return [len(hit), len(det.boxes) - len(hit), len(sc.gt_boxes) - len(hit)]

    run_root = Path("data/cache/hardening_runs")
    regimes = [
        ("Clean Pretrained", "pretrained", Path("yolo11m.pt")),
        ("Random-Aug Fine-Tune", "random_aug", run_root / "train_random_aug/weights/best.pt"),
        ("Uniform-Robo Fine-Tune", "uniform_robo", run_root / "train_uniform_robo/weights/best.pt"),
        ("PA-SAMIS Guided (Ours)", "pa_samis_guided", run_root / "train_pa_samis_guided/weights/best.pt"),
    ]

    results: Dict[str, dict] = {}
    counts_by: Dict[tuple, np.ndarray] = {}
    risk_seeds = [1200, 1217, 1234]
    bootstrap_seed, bootstrap_resamples = 202619, 10_000

    for label, short_key, pt_path in regimes:
        assert pt_path.exists(), f"Missing checkpoint {pt_path}"
        det = UltralyticsDetector(str(pt_path), device="cuda:0", half=localization_dtype != "fp32")
        rec_out: dict = {
            "key": short_key,
            "weights": str(pt_path),
            "weights_sha256": hashlib.sha256(pt_path.read_bytes()).hexdigest(),
            "inference_backend": det.inference_backend(),
            "frame_counts": {},
        }

        # Use the same backend precision for warm-up and inference.
        for cond, imgs in batches.items():
            rows = []
            swpfs, picrs = [], []
            for i in range(0, len(imgs), 8):
                chunk = imgs[i : i + 8]
                x = torch.from_numpy(np.stack([im.transpose(2, 0, 1) for im in chunk])).float().to("cuda:0").contiguous()
                preds = det.model.predict(
                    x, imgsz=(192, 640), conf=0.20, half=det.use_half,
                    verbose=False, device=det.device, save=False,
                )
                det.inference_backend()
                for offset, r_pred in enumerate(preds):
                    idx = i + offset
                    d_out = det._parse_result(r_pred)
                    if on_prediction is not None:
                        on_prediction(short_key, cond, test_frames[idx], d_out)
                    rows.append(_frame_counts(test_frames[idx], d_out))
                    if cond == "stress":
                        ev = evaluate_perception_and_risk(test_frames[idx], d_out, stress_params_35[idx], stress_aux_35[idx])
                        swpfs.append(ev.swpf)
                        picrs.append(ev.picr)
            arr = np.asarray(rows, dtype=np.int64)
            counts_by[(short_key, cond)] = arr
            rec_out[cond] = _summarize_counts(arr)
            rec_out["frame_counts"][cond] = arr.tolist()
            if cond == "stress":
                rec_out["stress_mean_swpf"] = float(np.mean(swpfs))
                rec_out["stress_mean_picr"] = float(np.mean(picrs))

        pooled = sum(counts_by[(short_key, f"unused_{k}")] for k in (1, 2, 3))
        counts_by[(short_key, "unused_pooled")] = pooled
        rec_out["unused_pooled"] = _summarize_counts(pooled)

        # Flat compatibility keys for tables & scripts
        rec_out["clean_recall"] = rec_out["clean"]["recall"]
        rec_out["clean_precision"] = rec_out["clean"]["precision"]
        rec_out["clean_f1"] = rec_out["clean"]["f1"]
        rec_out["stress_recall"] = rec_out["stress"]["recall"]
        rec_out["stress_precision"] = rec_out["stress"]["precision"]
        rec_out["stress_f1"] = rec_out["stress"]["f1"]
        rec_out["unused_f1"] = rec_out["unused_pooled"]["f1"]

        if localization_dtype is not None:
            results[label] = rec_out
            continue

        # Estimate risk on test images 0126, 0120 and 0119 using fresh frozen draws.
        eval_clean = ScenarioBenchmarkEvaluator(clean_ensemble, det, prior, sim, enforce_sotif=True)
        p_hats, ses, max_ws = [], [], []
        for seed in risk_seeds:
            r_is = run_adaptive_importance_sampling(
                eval_y_fn=eval_clean.evaluate_y_for_is,
                prior=prior,
                method_name=f"CleanTest3-IS ({label})",
                anchor_Y=anchors,
                n_components=4,
                alpha_def=0.10,
                n_adapt_rounds=2,
                n_per_round=45,
                n_eval_samples=250,
                seed=seed,
            )
            p_hats.append(r_is.p_fail_hat)
            ses.append(r_is.std_err)
            max_ws.append(r_is.max_weight)

        rec_out["p_fail_mean"] = float(np.mean(p_hats))
        rec_out["p_fail_std"] = float(np.std(p_hats, ddof=1))
        rec_out["p_fail_se_pooled"] = float(np.sqrt(np.mean(np.square(ses)) / len(ses)))
        rec_out["p_fail_runs"] = [float(v) for v in p_hats]
        rec_out["p_fail_se_runs"] = [float(v) for v in ses]
        rec_out["p_fail_max_w"] = float(np.max(max_ws))
        results[label] = rec_out
        print(
            f"  {label:24s} | Clean F1={100*rec_out['clean_f1']:.2f}% | Replay F1={100*rec_out['stress_f1']:.2f}% | "
            f"Unused F1={100*rec_out['unused_f1']:.2f}% | SWPF={rec_out['stress_mean_swpf']:.3f} | "
            f"Clean-3F P_fail={100*rec_out['p_fail_mean']:.2f}% (SE={100*rec_out['p_fail_se_pooled']:.2f}%)"
        )

    if localization_dtype is not None:
        return results

    # Paired frame-level bootstrap 95% CIs (10,000 resamples) for Guided - Random
    n_test = len(test_frames)
    ridx = np.random.default_rng(bootstrap_seed).integers(0, n_test, size=(bootstrap_resamples, n_test))
    boot_cis = {}
    for cond in ["clean", "stress", "unused_1", "unused_2", "unused_3", "unused_pooled"]:
        def _bf1(k):
            tp, fp, fn = counts_by[(k, cond)][ridx].sum(axis=1).T
            return 2.0 * tp / np.maximum(1, 2 * tp + fp + fn)
        diff_pp = 100.0 * (_bf1("pa_samis_guided") - _bf1("random_aug"))
        boot_cis[cond] = {
            "diff_pp": float(100.0 * (results["PA-SAMIS Guided (Ours)"][cond]["f1"] - results["Random-Aug Fine-Tune"][cond]["f1"])),
            "ci95_low_pp": float(np.quantile(diff_pp, 0.025)),
            "ci95_high_pp": float(np.quantile(diff_pp, 0.975)),
        }
    print("  Paired Bootstrap Guided - Random (pp):", json.dumps({k: boot_cis[k] for k in ["clean", "stress", "unused_pooled"]}))

    base_p = max(results["Clean Pretrained"]["p_fail_mean"], 1e-8)
    for label, m in results.items():
        m["p_fail_reduction_pct"] = float(100.0 * (base_p - m["p_fail_mean"]) / base_p)

    results["_protocol"] = {
        "split": "100 opt_bench train / 15 val (0100..0114) / 35 held-out test (0115..0149)",
        "val_frames": [f.frame_id for f in val_frames],
        "test_frames": [f.frame_id for f in test_frames],
        "risk_ensemble_3frames": [f.frame_id for f in clean_ensemble],
        "unused_anchor_pool": int(len(unused_pool)),
        "shared_anchor_draws_35": int(sum(int(i in used_centers) for i in ix_50[15:])),
        "frozen_sampling": "iid",
        "f1_inference": "CUDA FP16, conf=0.20, IoU>=0.50, class-agnostic micro F1",
        "frame_count_columns": ["tp", "fp", "fn"],
        "frame_count_order": "test_frames",
        "risk_seeds": risk_seeds,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": bootstrap_resamples,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "ultralytics": version("ultralytics"),
            "gpu": torch.cuda.get_device_name(0),
        },
        "guided_minus_random_bootstrap": boot_cis,
    }

    output = raw_dir / "exp6_hardening.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[EXP 6 DONE] Saved {output} ({time.perf_counter()-t0:.1f}s)")


def refresh_exp2_iid() -> None:
    print("\n================ [2/5] EXP 2: Patched Frozen-i.i.d. Risk Estimation (10 Seeds) ================")
    t0 = time.perf_counter()
    old = json.loads((RAW_DIR / "exp2_risk.json").read_text(encoding="utf-8"))
    if old.get("frozen_sampling") == "iid":
        print("  [SKIP] exp2_risk.json already refreshed under frozen_sampling=iid.")
        return

    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    frames = load_kitti_subset("data/kitti_subset", split="opt_bench")
    ensemble = select_representative_ensemble(frames, k=3)
    detector = build_detector("yolo11m")
    sim = PhysicalScenarioSimulator(deterministic_seed=2026)
    anchors = np.load(RAW_DIR / "exp1_pareto_anchors.npy", allow_pickle=False)
    evaluator = ScenarioBenchmarkEvaluator(ensemble, detector, prior, sim, enforce_sotif=True)

    # Keep exact unchanged i.i.d. ref_cmc & Crude MC runs; re-run only the 3 IS estimators
    runs = {
        "Crude MC": old["runs"]["Crude MC"],
        "Single-Gaussian CE-IS": [],
        "Vanilla MM-CE-IS": [],
        "PA-MM-CE-AIS (Ours)": [],
    }
    n_seeds = int(old["n_seeds"])
    n_total = int(old["n_total"])
    n_adapt_rounds, n_per_round = 3, 40
    n_eval = n_total - n_adapt_rounds * n_per_round

    for s_idx in range(n_seeds):
        seed = 300 + s_idx * 23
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
        runs["Single-Gaussian CE-IS"].append(_serialize_is(r_sg))
        runs["Vanilla MM-CE-IS"].append(_serialize_is(r_vm))
        runs["PA-MM-CE-AIS (Ours)"].append(_serialize_is(r_ours))
        print(
            f"  Seed {s_idx+1:2d}/10 ({seed}) | SG={r_sg.p_fail_hat:.4f}(SE={r_sg.std_err:.4f}) | "
            f"MM={r_vm.p_fail_hat:.4f}(SE={r_vm.std_err:.4f}) | "
            f"Ours={r_ours.p_fail_hat:.4f}(SE={r_ours.std_err:.4f}, maxW={r_ours.max_weight:.2f})"
        )

    payload = {
        "frozen_sampling": "iid",
        "n_ref": old["n_ref"],
        "n_seeds": n_seeds,
        "n_total": n_total,
        "ref_cmc": old["ref_cmc"],
        "runs": runs,
    }
    (RAW_DIR / "exp2_risk.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for m in runs:
        ps = [x["p_fail_hat"] for x in runs[m]]
        ses = [x["std_err"] for x in runs[m]]
        print(f"  SUMMARY {m:24s}: P={np.mean(ps):.5f}+-{np.std(ps,ddof=1):.5f} | meanSE={np.mean(ses):.5f}")
    print(f"[EXP 2 DONE] Saved results/raw/exp2_risk.json ({time.perf_counter()-t0:.1f}s)")


def refresh_exp4_stage2_iid() -> None:
    print("\n================ [3/5] EXP 4 Stage 2: Patched Frozen-i.i.d. Ablation (5 Seeds) ================")
    t0 = time.perf_counter()
    old = json.loads((RAW_DIR / "exp4_ablation.json").read_text(encoding="utf-8"))
    if old.get("stage2_frozen_sampling") == "iid":
        print("  [SKIP] exp4_ablation.json stage2 already refreshed under iid.")
        return

    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    frames = load_kitti_subset("data/kitti_subset", split="opt_bench")
    ensemble = select_representative_ensemble(frames, k=3)
    detector = build_detector("yolo11m")
    sim = PhysicalScenarioSimulator(deterministic_seed=2026)
    anchors = np.load(RAW_DIR / "exp1_pareto_anchors.npy", allow_pickle=False)
    evaluator = ScenarioBenchmarkEvaluator(ensemble, detector, prior, sim, enforce_sotif=True)

    s2_variants = [
        ("PA-MM-CE-AIS (Full)", dict(anchor_Y=anchors, n_components=4, alpha_def=0.10)),
        ("w/o Pareto Warm-Start", dict(anchor_Y=None, n_components=4, alpha_def=0.10)),
        ("w/o Defensive Mixture", dict(anchor_Y=anchors, n_components=4, alpha_def=0.0)),
    ]
    s2_results: Dict[str, List[dict]] = {v[0]: [] for v in s2_variants}
    for label, kw in s2_variants:
        for s_idx in range(5):
            seed = 800 + s_idx * 13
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
        ses = [x["std_err"] for x in s2_results[label]]
        mws = [x["max_weight"] for x in s2_results[label]]
        hits = [100 * x["raw_failure_rate"] for x in s2_results[label]]
        print(f"  {label:24s} | Hit={np.mean(hits):.1f}% | SE={np.mean(ses):.5f} | maxW={np.max(mws):.2f}")

    old["stage2_ablation"] = s2_results
    old["stage2_frozen_sampling"] = "iid"
    (RAW_DIR / "exp4_ablation.json").write_text(json.dumps(old, indent=2), encoding="utf-8")
    print(f"[EXP 4 Stage 2 DONE] Updated results/raw/exp4_ablation.json ({time.perf_counter()-t0:.1f}s)")


def refresh_exp3_stage2_iid() -> None:
    print("\n================ [4/5] EXP 3 Stage 2: Cross-Arch Patched Frozen-i.i.d. (3 Archs x 3 Seeds) ================")
    t0 = time.perf_counter()
    old = json.loads((RAW_DIR / "exp3_cross_arch.json").read_text(encoding="utf-8"))
    if old.get("_stage2_frozen_sampling") == "iid":
        print("  [SKIP] exp3_cross_arch.json stage2 already refreshed under iid.")
        return

    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    frames = load_kitti_subset("data/kitti_subset", split="opt_bench")
    ensemble = select_representative_ensemble(frames, k=3)
    sim = PhysicalScenarioSimulator(deterministic_seed=2026)
    anchors_yolo = np.load(RAW_DIR / "exp1_pareto_anchors.npy", allow_pickle=False)

    for arch_label in ["YOLO11m (CNN)", "RT-DETR-L (Transformer)", "Faster R-CNN (Two-Stage)"]:
        d = old[arch_label]
        detector = build_detector(d["arch_key"])
        evaluator = ScenarioBenchmarkEvaluator(ensemble, detector, prior, sim, enforce_sotif=True)
        # Re-use architecture's best_critical_y + shared anchors or Stage-1 anchor set cleanly
        # Note: use YOLO11m anchors for YOLO11m; for others warm-start from their own best_critical_y neighborhood + shared bank
        arch_anchors = anchors_yolo
        if arch_label != "YOLO11m (CNN)" and d.get("best_critical_y") is not None:
            bc = np.asarray(d["best_critical_y"], dtype=np.float64)[None, :]
            rng_a = np.random.default_rng(777)
            arch_anchors = np.vstack([bc + rng_a.normal(0.0, 0.25, size=(12, prior.dim)) * prior.std_y[None, :], anchors_yolo[:24]])

        s2_runs = []
        for s_idx in range(3):
            seed = 600 + s_idx * 19
            r_is = run_adaptive_importance_sampling(
                eval_y_fn=evaluator.evaluate_y_for_is,
                prior=prior,
                method_name=f"PA-MM-CE-AIS ({arch_label})",
                anchor_Y=arch_anchors,
                n_components=4,
                alpha_def=0.10,
                n_adapt_rounds=3,
                n_per_round=35,
                n_eval_samples=195,
                seed=seed,
            )
            s2_runs.append(
                {
                    "seed": seed,
                    "p_fail_hat": r_is.p_fail_hat,
                    "std_err": r_is.std_err,
                    "rhw": r_is.rhw if np.isfinite(r_is.rhw) else None,
                    "ess_fail": r_is.ess_fail,
                    "raw_failure_rate": r_is.raw_failure_rate,
                }
            )
        d["stage2_runs"] = s2_runs
        ps = [x["p_fail_hat"] for x in s2_runs]
        print(f"  {arch_label:26s} | P_fail = {np.mean(ps):.5f} +- {np.std(ps, ddof=1):.5f}")

    old["_stage2_frozen_sampling"] = "iid"
    (RAW_DIR / "exp3_cross_arch.json").write_text(json.dumps(old, indent=2), encoding="utf-8")
    print(f"[EXP 3 Stage 2 DONE] Updated results/raw/exp3_cross_arch.json ({time.perf_counter()-t0:.1f}s)")


def refresh_exp5_ab_iid() -> None:
    print("\n================ [5/5] EXP 5A/5B: Patched Frozen-i.i.d. Alpha & M Sweeps (5 Seeds) ================")
    t0 = time.perf_counter()
    old = json.loads((RAW_DIR / "exp5_sensitivity.json").read_text(encoding="utf-8"))
    if old.get("frozen_sampling") == "iid":
        print("  [SKIP] exp5_sensitivity.json already refreshed under iid.")
        return

    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    frames = load_kitti_subset("data/kitti_subset", split="opt_bench")
    ensemble = select_representative_ensemble(frames, k=3)
    detector = build_detector("yolo11m")
    sim = PhysicalScenarioSimulator(deterministic_seed=2026)
    anchors = np.load(RAW_DIR / "exp1_pareto_anchors.npy", allow_pickle=False)
    evaluator = ScenarioBenchmarkEvaluator(ensemble, detector, prior, sim, enforce_sotif=True)

    alpha_results: Dict[str, List[dict]] = {}
    for a0 in [0.0, 0.05, 0.10, 0.20, 0.35]:
        key = f"{a0:.2f}"
        alpha_results[key] = []
        for s_idx in range(5):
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
                {"seed": seed, "p_fail_hat": r.p_fail_hat, "std_err": r.std_err, "ess_fail": r.ess_fail, "max_weight": r.max_weight}
            )
        print(f"  alpha_0={key} -> mean SE={np.mean([x['std_err'] for x in alpha_results[key]]):.5f}, mean maxW={np.mean([x['max_weight'] for x in alpha_results[key]]):.2f}")

    m_results: Dict[str, List[dict]] = {}
    for m_comp in [1, 2, 4, 6]:
        key = str(m_comp)
        m_results[key] = []
        for s_idx in range(5):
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
                {"seed": seed, "p_fail_hat": r.p_fail_hat, "std_err": r.std_err, "ess_fail": r.ess_fail, "raw_failure_rate": r.raw_failure_rate}
            )
        print(f"  M={key} -> mean SE={np.mean([x['std_err'] for x in m_results[key]]):.5f}")

    old["alpha_sweep"] = alpha_results
    old["m_sweep"] = m_results
    old["frozen_sampling"] = "iid"
    (RAW_DIR / "exp5_sensitivity.json").write_text(json.dumps(old, indent=2), encoding="utf-8")
    print(f"[EXP 5A/5B DONE] Updated results/raw/exp5_sensitivity.json ({time.perf_counter()-t0:.1f}s)")


def main() -> None:
    refresh_exp6_clean35()
    refresh_exp2_iid()
    refresh_exp4_stage2_iid()
    refresh_exp3_stage2_iid()
    refresh_exp5_ab_iid()
    print("\n=== ALL PATCHED FROZEN-IID & CLEAN-35 EXPERIMENTS COMPLETE ===")


if __name__ == "__main__":
    main()
