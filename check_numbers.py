"""Audit saved PA-SAMIS results with Python 3.9+, NumPy and SciPy.

Run python check_numbers.py PROJECT. This read-only check uses archived fronts,
counts and per-run summaries. It does not rerun detectors or estimate new Sobol
indices. Rates are fractions unless a key specifies percent or percentage points.
"""
import argparse
import json
from math import isclose
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PA = "PA-SAMIS (HD-SA-MOEA)"
SE = "SE-GP-MOEA"
REF = np.array([0.05, 3.50, 0.05])


def check(condition, message):
    if not condition:
        raise ValueError(message)


def series(rows, key):
    values = np.array([r[key] for r in rows], dtype=float)
    check(np.isfinite(values).all(), f"Nonfinite {key}")
    return values


def check_seeds(groups, n):
    check(groups, "Missing runs")
    expected = sorted(r["seed"] for r in next(iter(groups.values())))
    check(len(set(expected)) == len(expected) == n, f"Expected {n} distinct seeds")
    for name, rows in groups.items():
        check(sorted(r["seed"] for r in rows) == expected, f"Unpaired seeds in {name}")
    return expected


def front(rows):
    """Pool the saved feasible fronts, retaining ties as in the benchmark."""
    f = np.vstack([r["pareto_F"] for r in rows])
    le = (f[:, None] <= f[None, :] + 1e-12).all(axis=2)
    lt = (f[:, None] < f[None, :] - 1e-12).any(axis=2)
    return f[~(le & lt).any(axis=0)]


def hypervolume(f):
    """Independent three-objective check using x slabs and a yz staircase."""
    f = f[(f < REF).all(axis=1)]
    x, y, z = f[np.argsort(f[:, 0])].T
    volume = 0.0
    for i, dx in enumerate(np.diff(np.r_[x, REF[0]]), 1):
        order = np.argsort(y[:i])
        dy = np.diff(np.r_[y[order], REF[1]])
        height = REF[2] - np.minimum.accumulate(z[order])
        volume += dx * np.dot(dy, height)
    return volume


def igd_plus(f, ref):
    distances = np.linalg.norm(np.maximum(f[None, :] - ref[:, None], 0), axis=2)
    return distances.min(axis=1).mean()


def holm_p(values):
    tests = sorted((wilcoxon(values[PA], x, alternative="two-sided").pvalue, k)
                   for k, x in values.items() if k != PA)
    adjusted = {}
    floor = 0.0
    for i, (p, k) in enumerate(tests):
        floor = max(floor, min(1.0, p * (len(tests) - i)))
        adjusted[k] = floor
    return adjusted


def search(data):
    groups = {k: sorted(rows, key=lambda r: r["seed"]) for k, rows in data["runs"].items()}
    check(len(groups) == 6 and data["budget"] == 180, "Unexpected Exp 1 design")
    check(data["n_seeds"] == 10 and np.array_equal(data["ref_point"], REF), "Exp 1 metadata")
    seeds = check_seeds(groups, 10)
    rows = [r for runs in groups.values() for r in runs]
    pooled = front(rows)
    # Hold out the same seed for all six methods before constructing its reference.
    held_out = {s: front([r for r in rows if r["seed"] != s]) for s in seeds}
    check(sorted(pooled.tolist()) == sorted(data["ref_front"]), "Exp 1 front")
    hv = {k: series(rr, "hv_final") for k, rr in groups.items()}
    igd = {k: series(rr, "igd_plus") for k, rr in groups.items()}
    hv_p, igd_p = holm_p(hv), holm_p(igd)
    methods = {}
    for k, runs in groups.items():
        loo = []
        for r in runs:
            tag = f"Exp 1 {k}, seed {r['seed']}"
            f = np.asarray(r["pareto_F"])
            check(isclose(hypervolume(f), r["hv_final"]), tag + " HV")
            check(isclose(igd_plus(f, pooled), r["igd_plus"]), tag + " IGD+")
            check(r["eval_steps"][-1] == data["budget"] and
                  isclose(r["hv_history"][-1], r["hv_final"]), tag + " last budget")
            check(isclose(r["fdr"] * data["budget"], r["n_failures"]) and
                  0 <= r["fdr"] <= r["feasible_rate"] <= 1, tag + " FDR")
            loo.append(igd_plus(f, held_out[r["seed"]]))
        methods[k] = dict(hv=hv[k].mean(), igd_plus=igd[k].mean(), igd_plus_loso=np.mean(loo),
                          fdr=series(runs, "fdr").mean(), feasible=series(runs, "feasible_rate").mean(),
                          diversity=series(runs, "failure_diversity").mean(),
                          seconds=series(runs, "wall_time_s").mean())
        if k != PA:
            methods[k].update(hv_holm_p=hv_p[k], igd_holm_p=igd_p[k])
    return dict(hv=hv[PA].mean(), base_hv=hv[SE].mean(),
                gain_pct=100 * (hv[PA].mean() / hv[SE].mean() - 1),
                paired_wins=int((hv[PA] > hv[SE]).sum()), holm_p=hv_p[SE],
                hv90=np.mean([r["hv_history"][r["eval_steps"].index(90)] for r in groups[PA]]),
                methods=methods)


def check_risk(rows, n, alpha=0.0):
    """Check SE from ESS and the first two moments of weighted failures."""
    for r in rows:
        tag = f"Risk statistics for seed {r['seed']}"
        p, se, ess = r["p_fail_hat"], r["std_err"], r["ess_fail"]
        check(0 <= ess <= n + 1e-9 and p >= 0 and se >= 0, tag)
        if ess > 0:
            # ESS = sum(z)^2 / sum(z^2), SE^2 = sample_variance(z) / n.
            check(isclose(se**2, p**2 * (n / ess - 1) / (n - 1), abs_tol=1e-14), tag + " SE")
        else:
            check(p == se == 0, tag + " empty failure set")
        if "raw_failure_rate" in r:
            hits = n * r["raw_failure_rate"]
            check(isclose(hits, round(hits)) and ess <= hits + 1e-9 and 0 <= hits <= n, tag + " hits")
        if alpha:
            check(0 < r["max_weight"] <= 1 / alpha + 1e-9, tag + " weight cap")


def sampling(data):
    check(data["frozen_sampling"] == "iid" and data["n_total"] == 320, "Exp 2 sampling")
    check_seeds(data["runs"], 10)
    ref = data["ref_cmc"]
    check_risk([ref], data["n_ref"], 1.0)
    check(ref["n_eval_samples"] == data["n_ref"] == 2500, "Exp 2 reference draws")
    ratios = {}
    specs = {"crude": ("Crude MC", 320, 1.0),
             "guided": ("PA-MM-CE-AIS (Ours)", 200, 0.10),
             "single": ("Single-Gaussian CE-IS", 200, 0.05),
             "mixture": ("Vanilla MM-CE-IS", 200, 0.05)}
    for key, (name, n, alpha) in specs.items():
        runs = data["runs"][name]
        check_risk(runs, n, alpha)
        check(all(r["n_eval_samples"] == n and r["n_adapt_evals"] + n == data["n_total"]
                  for r in runs), f"Exp 2 budget for {name}")
        est, se = series(runs, "p_fail_hat"), series(runs, "std_err")
        ratios[key] = dict(mean=est.mean(), between_seed_sd_pp=100 * est.std(ddof=1),
                           median_se=np.median(se), median_estimated_variance=np.median(se**2),
                           mean_se=se.mean(), hit_rate=series(runs, "raw_failure_rate").mean(),
                           median_ess_fail=np.median(series(runs, "ess_fail")),
                           max_weight=series(runs, "max_weight").max())
    ratios["reference"] = dict(mean=ref["p_fail_hat"], hits=round(data["n_ref"] * ref["p_fail_hat"]),
                               ci95=[ref["ci_low"], ref["ci_high"]])
    mc, pa = ratios["crude"], ratios["guided"]
    ratios["median_estimated_variance_ratio"] = mc["median_estimated_variance"] / pa["median_estimated_variance"]
    ratios["empirical_variance_ratio"] = (mc["between_seed_sd_pp"] / pa["between_seed_sd_pp"])**2
    r = next(v for v in data["runs"][specs["guided"][0]] if v["seed"] == 484)
    total = r["p_fail_hat"] * r["n_eval_samples"]
    ratios["seed_484"] = {
        "sum_weights_on_failures": total, "max_weight_any": r["max_weight"],
        "max_must_be_nonfailure": r["max_weight"] > total, "failure_ess": r["ess_fail"],
        "running_estimates_by_frozen_count": {
            int(n - r["n_adapt_evals"]): float(p) for n, p in zip(r["running_n"], r["running_est"])
        },
    }
    return ratios


def cross_arch(data):
    check(data["_stage2_frozen_sampling"] == "iid", "Exp 3 sampling")
    detectors = {k: v for k, v in data.items() if not k.startswith("_")}
    check(len(detectors) == 3, "Exp 3 detectors")
    for stage in ("stage1_runs", "stage2_runs"):
        check_seeds({k: d[stage] for k, d in detectors.items()}, 3)
    out = {}
    for name, d in detectors.items():
        s1, s2, sobol = d["stage1_runs"], d["stage2_runs"], d["sobol"]
        for r in s1:
            check(isclose(hypervolume(np.asarray(r["pareto_F"])), r["hv"]), f"Exp 3 HV for {name}")
            check(0 <= r["fdr"] <= 1 and isclose(160*r["fdr"], round(160*r["fdr"])), f"Exp 3 FDR for {name}")
        check_risk(s2, 195)
        names = sobol["names"]
        swpf, picr = np.asarray(sobol["swpf_ST"]), np.asarray(sobol["picr_ST"])
        check(len(set(names)) == len(names) == len(swpf) == len(picr) == 16, "Exp 3 Sobol axes")
        speed = names.index("ego_speed_mps")
        ess = series(s2, "ess_fail")
        out[name] = dict(clean_swpf=d["clean_swpf"], hv=series(s1, "hv").mean(),
                         fdr=series(s1, "fdr").mean(), p_fail=series(s2, "p_fail_hat").mean(),
                         ess_fail_range=[ess.min(), ess.max()], speed_st_swpf=swpf[speed],
                         speed_st_picr=picr[speed],
                         top_swpf={names[i]: swpf[i] for i in np.argsort(-swpf)[:2]})
    return out


def ablation(data, out):
    check(data["stage2_frozen_sampling"] == "iid", "Exp 4 sampling")
    s1, s2 = data["stage1_ablation"], data["stage2_ablation"]
    check(len(s1) == 4 and len(s2) == 3, "Exp 4 configurations")
    check_seeds(s1, 5)
    check_seeds(s2, 5)
    out["ablation"] = {k: dict(hv=series(rr, "hv_sotif").mean(), fdr=series(rr, "sotif_fdr").mean(),
                               feasible=series(rr, "sotif_feas_rate").mean()) for k, rr in s1.items()}
    out["ablation_stage2"] = {}
    for k, runs in s2.items():
        check_risk(runs, 200, 0.0 if k == "w/o Defensive Mixture" else 0.10)
        out["ablation_stage2"][k] = dict(hit_rate=series(runs, "raw_failure_rate").mean(),
                                         mean_se=series(runs, "std_err").mean(),
                                         max_weight=series(runs, "max_weight").max())


def sensitivity(data):
    check(data["frozen_sampling"] == "iid", "Exp 5 sampling")
    out = {"alpha_sweep": {}, "m_sweep": {}, "dim_scaling": {}}
    for sweep, grid in [("alpha_sweep", {"0.00", "0.05", "0.10", "0.20", "0.35"}),
                        ("m_sweep", {"1", "2", "4", "6"})]:
        check(set(data[sweep]) == grid, f"Exp 5 {sweep}")
        check_seeds(data[sweep], 5)
        for k, runs in data[sweep].items():
            check_risk(runs, 195, float(k) if sweep == "alpha_sweep" else 0.0)
            se = series(runs, "std_err")
            stats = dict(mean_se=se.mean(), sd_se=se.std(ddof=1))
            if sweep == "alpha_sweep":
                stats["mean_max_weight"] = series(runs, "max_weight").mean()
            out[sweep][k] = stats
    for dim in ("6", "10", "16"):
        scores = data["dim_scaling"][dim]
        for method in (PA, SE, "NSGA-II"):
            values = np.asarray(scores[method])
            check(values.shape == (5,) and np.all(np.isfinite(values) & (values >= 0)),
                  f"Exp 5 HV for {method}, d={dim}")
        means = {k: np.mean(v) for k, v in scores.items()}
        out["dim_scaling"][dim] = dict(mean_hv=means, hv_gap=means[PA] - means[SE])
    return out


def audit(root):
    def read(name):
        return json.loads((root / "results" / "raw" / name).read_text(encoding="utf-8"))

    out = {"search": search(read("exp1_moea.json")),
           "sampling": sampling(read("exp2_risk.json")),
           "cross_arch": cross_arch(read("exp3_cross_arch.json"))}
    ablation(read("exp4_ablation.json"), out)
    out["sensitivity"] = sensitivity(read("exp5_sensitivity.json"))
    e6 = read("exp6_hardening.json")
    protocol = e6["_protocol"]
    test, val = set(protocol["test_frames"]), set(protocol["val_frames"])
    check(len(test) == 35 and len(val) == 15 and test.isdisjoint(val), "Exp 6 split")
    risk_frames = protocol["risk_ensemble_3frames"]
    check(len(set(risk_frames)) == 3 and set(risk_frames) <= test, "Exp 6 risk frames")
    for method, row in e6.items():
        if method.startswith("_"):
            continue
        for k in ("clean", "stress", "unused_1", "unused_2", "unused_3", "unused_pooled"):
            m = row[k]
            check(m["tp"] + m["fn"] == 162 * (3 if k == "unused_pooled" else 1), f"{method} {k} labels")
            f1 = 2 * m["tp"] / (2 * m["tp"] + m["fp"] + m["fn"])
            check(isclose(m["f1"], f1), f"{method} {k} F1")
        for k in ("tp", "fp", "fn"):
            total = sum(row[f"unused_{j}"][k] for j in (1, 2, 3))
            check(total == row["unused_pooled"][k], f"{method} pooled {k}")
        check(isclose(np.mean(row["p_fail_runs"]), row["p_fail_mean"]), f"{method} risk")
        if "p_fail_se_runs" in row:
            se = row["p_fail_se_runs"]
            check(len(se) == len(row["p_fail_runs"]) == 3 and
                  isclose(np.linalg.norm(se) / 3, row["p_fail_se_pooled"]), f"{method} pooled SE")
    guided, random = e6["PA-SAMIS Guided (Ours)"], e6["Random-Aug Fine-Tune"]
    out["localization"] = {}
    for k in ("clean", "stress", "unused_pooled"):
        delta = 100 * (guided[k]["f1"] - random[k]["f1"])
        check(isclose(delta, protocol["guided_minus_random_bootstrap"][k]["diff_pp"]), f"{k} delta")
        out["localization"][k] = dict(guided_pct=100 * guided[k]["f1"],
                                      random_pct=100 * random[k]["f1"], delta_pp=delta)
    g, a, p = guided["p_fail_mean"], random["p_fail_mean"], e6["Clean Pretrained"]["p_fail_mean"]
    out["test3"] = dict(risk_ensemble=risk_frames, guided=g, random=a, pretrained=p,
                        reduction_vs_random_pp=100 * (a - g),
                        reduction_vs_random_pct=100 * (1 - g/a),
                        reduction_vs_pretrained_pct=100 * (1 - g/p))
    # Match the exact number and order of RNG calls during training.
    n, dim = np.load(root / "results/raw/exp1_pareto_anchors.npy", allow_pickle=False).shape
    check((n, dim) == (200, 16), "Exp 1 failure bank shape")
    rng = np.random.default_rng(42)
    used = set()
    for _ in range(200):
        used.add(int(rng.integers(0, n)))
        rng.normal(0., .28, size=dim)
    pool = np.setdiff1d(np.arange(n), sorted(used))
    replay = np.random.default_rng(202612).integers(0, n, 50)[15:]
    draws = np.concatenate([np.random.default_rng(s).choice(pool, 35, replace=False)
                            for s in (202613, 202614, 202615)])
    shared = sum(int(i in used) for i in replay)
    out["centers"] = dict(pool=len(pool), draws=len(draws), distinct=len(np.unique(draws)),
                          shared_replay_draws=shared)
    check(len(pool) == protocol["unused_anchor_pool"] and shared == protocol["shared_anchor_draws_35"],
          "Exp 6 center overlap")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    print(json.dumps(audit(parser.parse_args().project), ensure_ascii=False, indent=2, allow_nan=False))
