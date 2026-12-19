"""Recompute the paired frame bootstrap for the primary and supplementary scores.

Only NumPy and the archived counts are needed. Run python -m scripts.verify_exp6.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("clean", "stress", "unused_1", "unused_2", "unused_3")
MODELS = ("pretrained", "random_aug", "uniform_robo", "pa_samis_guided")


def f1(counts):
    tp, fp, fn = np.moveaxis(counts.sum(axis=-2), -1, 0)
    return 2.0 * tp / np.maximum(1, 2*tp + fp + fn)


def intervals(counts, protocol, n_targets):
    """Resample entire frames jointly, keeping all three unused-center draws together."""
    n = len(n_targets)
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    idx = rng.integers(0, n, size=(protocol["bootstrap_resamples"], n))
    if set(counts) != set(MODELS):
        raise ValueError("Expected exactly four model checkpoints")
    by_model = {}
    for key in MODELS:
        data = {c: np.asarray(counts[key][c]) for c in CONDITIONS}
        for cond, rows in data.items():
            if (rows.shape != (n, 3) or rows.dtype.kind not in "iu" or np.any(rows < 0)
                    or not np.array_equal(rows[:, 0] + rows[:, 2], n_targets)):
                raise ValueError(f"Inconsistent counts: {key}, {cond}")
        data["unused_pooled"] = sum(data[c] for c in CONDITIONS[2:])
        by_model[key] = data
    results = {}
    for cond in (*CONDITIONS, "unused_pooled"):
        random = by_model["random_aug"][cond]
        guided = by_model["pa_samis_guided"][cond]
        delta = 100 * (f1(guided) - f1(random))
        draws = 100 * (f1(guided[idx]) - f1(random[idx]))
        lo, hi = np.quantile(draws, [0.025, 0.975])
        results[cond] = (float(delta), float(lo), float(hi))
    return by_model, results


def verify(root=ROOT, include_controls=True):
    def read(rel):
        return json.loads((root / rel).read_text(encoding="utf-8"))

    main = read("results/raw/exp6_hardening.json")
    protocol = main["_protocol"]
    ids = protocol["test_frames"]
    if ids != [f"kitti_{i:04d}" for i in range(115, 150)]:
        raise ValueError("Expected test images 0115 to 0149 in order")
    if protocol["frame_count_columns"] != ["tp", "fp", "fn"] or protocol["frame_count_order"] != "test_frames":
        raise ValueError("Unrecognized frame count format")
    manifest = read("data/kitti_subset/manifest.json")
    sizes = {f["frame_id"]: len(f["boxes"]) for f in manifest["frames"]}
    gt = np.array([sizes[name] for name in ids])
    models = {v["key"]: v for k, v in main.items() if k != "_protocol"}
    rows = {k: v["frame_counts"] for k, v in models.items()}
    data, primary = intervals(rows, protocol, gt)
    for key, m in models.items():
        if m["inference_backend"]["fp16"] is not True or m["inference_backend"]["weight_dtype"] != "torch.float16":
            raise ValueError(f"{key} uses a different precision from the FP16 protocol")
        if len(m["p_fail_se_runs"]) != len(protocol["risk_seeds"]) or len(protocol["risk_seeds"]) != 3:
            raise ValueError(f"{key} must supply one standard error per risk run")
        for cond, arr in data[key].items():
            target = [m[cond][field] for field in ("tp", "fp", "fn")]
            np.testing.assert_array_equal(arr.sum(axis=0), target)
        np.testing.assert_allclose(np.linalg.norm(m["p_fail_se_runs"]) / 3,
                                   m["p_fail_se_pooled"], rtol=1e-12)
    for cond, row in primary.items():
        ref = protocol["guided_minus_random_bootstrap"][cond]
        np.testing.assert_allclose(row, [ref["diff_pp"], ref["ci95_low_pp"],
                                         ref["ci95_high_pp"]], rtol=0, atol=1e-10)
    results = {"main": primary}
    if include_controls:
        controls = read("results/supplement/exp6_controls.json")
        if controls["test_frames"] != ids:
            raise ValueError("Supplement and primary test frames differ")
        for name in ("fp32", "ignore_removed"):
            control, results[name] = intervals(controls[name], protocol, gt)
            if name == "ignore_removed":
                for key in MODELS:
                    for cond, arr in control[key].items():
                        src = data[key][cond]
                        np.testing.assert_array_equal(arr[:, [0, 2]], src[:, [0, 2]])
                        np.testing.assert_array_less(arr[:, 1], src[:, 1]+1)
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-only", action="store_true", help="Skip the two supplementary controls.")
    values = verify(include_controls=not parser.parse_args().main_only)
    print("Guided minus random | micro F1, percentage points | paired 95% interval")
    for name, rows in values.items():
        for cond, (delta, lo, hi) in rows.items():
            print(f"{name:16s} {cond:15s} {delta:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
