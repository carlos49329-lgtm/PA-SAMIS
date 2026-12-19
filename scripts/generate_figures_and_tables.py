"""Export the paper's six generated tables and nine figures from the project root.

Run python -m scripts.generate_figures_and_tables. The --skip-gallery option
remains valid for existing callers. Both modes reuse the archived detections.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile
import sys

# Support the original PowerShell script as well as python -m scripts....
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pa_samis.analysis.stats_and_tables import (
    fmt_mean_std,
    holm_bonferroni_correction,
    paired_significance_test,
    write_latex_table,
)
from pa_samis.priors.naturalistic_prior import NaturalisticPrior

RAW_DIR = Path("results/raw")
TAB_DIRS = [Path("results/tables"), Path("paper/tables")]


def export_table_both(filename: str, **kwargs) -> None:
    for d in TAB_DIRS:
        write_latex_table(d / filename, **kwargs)


def make_table0_odd_space() -> None:
    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    unit_tex = {
        "m^-1": "$\\text{m}^{-1}$",
        "m/s^2": "$\\text{m/s}^2$",
        "norm_x": "norm",
        "norm_y": "norm",
        "norm_dx": "norm",
        "norm_dy": "norm",
    }
    rows = []
    for i, s in enumerate(prior.specs, start=1):
        med = float(prior.y_to_x(prior.mu_y)[i - 1])
        p95 = float(prior.y_to_x(prior.mu_y + 1.645 * prior.std_y)[i - 1])
        u_str = unit_tex.get(s.unit, s.unit.replace("_", "\\_"))
        rows.append(
            [
                f"$x_{{{i}}}$",
                s.name.replace("_", "\\_"),
                s.group.capitalize(),
                f"$[{s.low:.3g},\\,{s.high:.3g}]$ ({u_str})",
                f"$\\mathcal{{N}}({s.prior_mu_y:.2f},\\,{s.prior_std_y:.2f}^2)$",
                f"{med:.3g} / {p95:.3g}",
            ]
        )
    export_table_both(
        "tab0_odd_space.tex",
        caption="Specification of the 16-Dimensional Physics-Grounded ODD Scenario Space and Assumed Logit-Space Prior $p_0(\\mathbf{y})$.",
        label="tab:odd_space",
        headers=["Dim", "Parameter", "Domain", "Physical Range (Unit)", "Logit Prior $p_{0,k}(y_k)$", "Median / P95"],
        rows=rows,
        col_spec="cllccc",
        wide=True,
        note="Prior correlations in logit space: $\\rho(\\beta, c_{\\text{shift}})=-0.35$, $\\rho(R_d, k_b)=+0.25$, $\\rho(\\gamma_{\\text{dark}}, \\sigma_n)=+0.30$.",
    )


def make_exp1_outputs() -> None:
    fp = RAW_DIR / "exp1_moea.json"
    data = json.loads(fp.read_text(encoding="utf-8"))
    runs = {name: sorted(records, key=lambda r: r["seed"])
            for name, records in data["runs"].items()}
    algs = [
        "Sobol-RS",
        "NSGA-II",
        "MOEA/D",
        "RF-BO-DE (T-ITS'25)",
        "SE-GP-MOEA",
        "PA-SAMIS (HD-SA-MOEA)",
    ]
    ours = "PA-SAMIS (HD-SA-MOEA)"

    seeds = [r["seed"] for r in runs[ours]]
    if len(seeds) != len(set(seeds)) or any([r["seed"] for r in runs[a]] != seeds for a in algs):
        raise ValueError("Exp 1 requires the same set of distinct seeds for every method.")
    ours_hv = [r["hv_final"] for r in runs[ours]]
    ours_igd = [r["igd_plus"] for r in runs[ours]]

    raw_p_hv, raw_p_igd = [], []
    other_algs = [a for a in algs if a != ours]
    for a in other_algs:
        p1, _ = paired_significance_test(ours_hv, [r["hv_final"] for r in runs[a]], True)
        p2, _ = paired_significance_test(ours_igd, [r["igd_plus"] for r in runs[a]], False)
        raw_p_hv.append(p1)
        raw_p_igd.append(p2)
    adj_p_hv = dict(zip(other_algs, holm_bonferroni_correction(raw_p_hv)))
    adj_p_igd = dict(zip(other_algs, holm_bonferroni_correction(raw_p_igd)))

    best_hv90 = max(np.mean([r["hv_history"][r["eval_steps"].index(90)] for r in runs[a]]) for a in algs)
    best_hv = max(np.mean([r["hv_final"] for r in runs[a]]) for a in algs)
    best_igd = min(np.mean([r["igd_plus"] for r in runs[a]]) for a in algs)
    best_fdr = max(np.mean([100.0 * r["fdr"] for r in runs[a]]) for a in algs)
    best_feas = max(np.mean([100.0 * r["feasible_rate"] for r in runs[a]]) for a in algs)
    best_div = max(np.mean([r["failure_diversity"] for r in runs[a]]) for a in algs)

    rows = []
    for a in algs:
        hv90s = [r["hv_history"][r["eval_steps"].index(90)] for r in runs[a]]
        hvs = [r["hv_final"] for r in runs[a]]
        igds = [r["igd_plus"] for r in runs[a]]
        fdrs = [100.0 * r["fdr"] for r in runs[a]]
        feas = [100.0 * r["feasible_rate"] for r in runs[a]]
        divs = [r["failure_diversity"] for r in runs[a]]
        times = [r["wall_time_s"] for r in runs[a]]

        is_best_hv90 = abs(np.mean(hv90s) - best_hv90) < 1e-9
        is_best_hv = abs(np.mean(hvs) - best_hv) < 1e-9
        is_best_igd = abs(np.mean(igds) - best_igd) < 1e-9
        is_best_fdr = abs(np.mean(fdrs) - best_fdr) < 1e-9
        is_best_feas = abs(np.mean(feas) - best_feas) < 1e-9
        is_best_div = abs(np.mean(divs) - best_div) < 1e-9

        if a == ours:
            sig_hv, sig_igd = "", ""
            a_lbl = "\\textbf{PA-SAMIS (Ours)}"
        else:
            phv = adj_p_hv[a]
            pigd = adj_p_igd[a]
            sig_hv = "$^{**}$" if phv < 0.01 else ("$^{*}$" if phv < 0.05 else "")
            sig_igd = "$^{**}$" if pigd < 0.01 else ("$^{*}$" if pigd < 0.05 else "")
            a_lbl = "RF-BO-DE (adapted)" if "RF-BO-DE" in a else a

        rows.append(
            [
                a_lbl,
                f"\\textbf{{{np.mean(hv90s):.4f}}}" if is_best_hv90 else f"{np.mean(hv90s):.4f}",
                f"{fmt_mean_std(hvs, 4, is_best_hv)}{sig_hv}",
                f"{fmt_mean_std(igds, 4, is_best_igd)}{sig_igd}",
                fmt_mean_std(fdrs, 1, is_best_fdr),
                fmt_mean_std(feas, 1, is_best_feas),
                fmt_mean_std(divs, 2, is_best_div),
                f"{np.mean(times):.1f}",
            ]
        )

    export_table_both(
        "tab1_exp1_moea.tex",
        caption=f"Multi-Objective Scenario Search Benchmark on Three Fixed KITTI Scenes ({data['n_seeds']} Seeds, Budget $B={data['budget']}$).",
        label="tab:exp1_moea",
        headers=["Algorithm", "HV@90", "Final HV $\\uparrow$", "IGD$^+$ $\\downarrow$", "Valid FDR (\\%) $\\uparrow$", "Feas. (\\%)", "Div. $\\uparrow$", "Time (s)"],
        rows=rows,
        col_spec="lccccccc",
        wide=True,
        note=f"Two-sided paired Wilcoxon tests against PA-SAMIS, with Holm correction over five comparisons per metric. $^{{**}}p<0.01$, $^{{*}}p<0.05$ (SE-GP HV $p={adj_p_hv['SE-GP-MOEA']:.4f}$). Bold marks the best mean except for runtime.",
    )


def make_exp2_outputs() -> None:
    fp = RAW_DIR / "exp2_risk.json"
    data = json.loads(fp.read_text(encoding="utf-8"))
    ref_p = float(data["ref_cmc"]["p_fail_hat"])
    ref_se = float(data["ref_cmc"]["std_err"])
    runs = data["runs"]
    is_iid = data.get("frozen_sampling") == "iid"

    methods = [
        "Crude MC",
        "Single-Gaussian CE-IS",
        "Vanilla MM-CE-IS",
        "PA-MM-CE-AIS (Ours)",
    ]

    mc_med_se2 = float(np.median([r["std_err"] ** 2 for r in runs["Crude MC"]]))

    med_ses = {m: float(np.median([r["std_err"] for r in runs[m]])) for m in methods}
    mean_ses = {m: float(np.mean([r["std_err"] for r in runs[m]])) for m in methods}
    med_vrfs = {m: mc_med_se2 / max(float(np.median([r["std_err"] ** 2 for r in runs[m]])), 1e-18) for m in methods}
    med_ess = {m: float(np.median([r["ess_fail"] for r in runs[m]])) for m in methods}
    mean_hits = {m: float(np.mean([100.0 * r["raw_failure_rate"] for r in runs[m]])) for m in methods}

    best_med_se = min(med_ses.values())
    best_mean_se = min(mean_ses.values())
    best_med_vrf = max(med_vrfs.values())
    best_med_ess = max(med_ess.values())
    best_hit = max(mean_hits.values())

    rows = []
    for m in methods:
        ps = [r["p_fail_hat"] for r in runs[m]]
        max_w = [r["max_weight"] for r in runs[m]]
        is_ours = m == "PA-MM-CE-AIS (Ours)"
        lbl = "\\textbf{PA-MM-CE-AIS (Ours)}" if is_ours else m
        mse = med_ses[m]
        ase = mean_ses[m]
        mv = med_vrfs[m]
        me = med_ess[m]
        mh = mean_hits[m]
        rows.append(
            [
                lbl,
                f"{100*np.mean(ps):.2f} $\\pm$ {100*np.std(ps, ddof=1):.2f}",
                f"\\textbf{{{mse:.4f}}}" if abs(mse - best_med_se) < 1e-9 else f"{mse:.4f}",
                f"\\textbf{{{ase:.4f}}}" if abs(ase - best_mean_se) < 1e-9 else f"{ase:.4f}",
                f"\\textbf{{{mv:.2f}$\\times$}}" if abs(mv - best_med_vrf) < 1e-9 else f"{mv:.2f}$\\times$",
                f"\\textbf{{{me:.1f}}}" if abs(me - best_med_ess) < 1e-9 else f"{me:.1f}",
                f"\\textbf{{{mh:.1f}\\%}}" if abs(mh - best_hit) < 1e-9 else f"{mh:.1f}\\%",
                f"{np.max(max_w):.2f}",
            ]
        )

    proto_tag = "Frozen i.i.d.\\ Evaluation" if is_iid else "Archived Evaluation"
    export_table_both(
        "tab2_exp2_risk.tex",
        caption=f"Failure Probability Estimates ({proto_tag}, $N_{{\\text{{tot}}}}={data['n_total']}$, {data['n_seeds']} Seeds; Independent CMC Reference $P_{{\\text{{fail}}}}^{{\\text{{ref}}}}={100*ref_p:.2f}\\%\\pm{100*1.96*ref_se:.2f}\\%$ at $N_{{\\text{{ref}}}}={data['n_ref']}$).",
        label="tab:exp2_risk",
        headers=["Estimator", "$\\hat{P}_{\\text{fail}}$ (\\%)", "Med.\\ SE $\\downarrow$", "Mean SE $\\downarrow$", "Ratio $R$ $\\uparrow$", "Med.\\ ESS$_{\\text{fail}}$ $\\uparrow$", "Hit Rate", "$W_{\\max}$"],
        rows=rows,
        col_spec="lccccccc",
        wide=True,
        note='Entries show mean $\\pm$ SD across seeds. Each adaptive run uses 120 adaptation draws and 200 independent draws from its frozen proposal. $R$ divides the median estimated variance of crude MC by that of each method. The shared bank required 1,800 search calls.',
    )


def make_exp3_outputs() -> None:
    fp = RAW_DIR / "exp3_cross_arch.json"
    data = json.loads(fp.read_text(encoding="utf-8"))
    archs = [k for k in data.keys() if not k.startswith("_")]

    rows = []
    for a in archs:
        d = data[a]
        hvs = [r["hv"] for r in d["stage1_runs"]]
        fdrs = [100.0 * r["fdr"] for r in d["stage1_runs"]]
        ps = [100.0 * r["p_fail_hat"] for r in d["stage2_runs"]]
        st_swpf = np.array(d["sobol"]["swpf_ST"])
        st_picr = np.array(d["sobol"]["picr_ST"])
        speed_picr = float(st_picr[14])
        names = d["sobol"]["names"]
        top2 = np.argsort(-st_swpf)[:2]
        dom_parts = []
        for i in top2:
            escaped_name = names[i].replace("_", "\\_")
            dom_parts.append(f"{escaped_name} ({st_swpf[i]:.2f})")
        dom_str = ", ".join(dom_parts)
        rows.append(
            [
                a,
                f"{d['clean_swpf']:.3f}",
                fmt_mean_std(hvs, 4),
                fmt_mean_std(fdrs, 1),
                f"{np.mean(ps):.2f} $\\pm$ {np.std(ps, ddof=1):.2f}",
                f"{speed_picr:.2f}",
                dom_str,
            ]
        )

    export_table_both(
        "tab3_exp3_cross_arch.tex",
        caption="Cross-Architecture Stress Vulnerability and Exploratory Sobol Sensitivity Across Three Road Object Detector Families.",
        label="tab:exp3_cross_arch",
        headers=["Detector Architecture", "Clean SWPF", "Stage-1 HV", "FDR (\\%)", "$\\hat{P}_{\\text{fail}}$ (\\%)", "Speed $S_{T}$ (PICR)", "Top-2 SWPF Drivers"],
        rows=rows,
        col_spec="lcccccl",
        wide=True,
        note='Means $\\pm$ SD over three seeds. Search uses 160 evaluations. Risk estimation uses 105 adaptation draws and 195 independent draws from $q_{\\rm def}$, weighted by $p_0/q_{\\rm def}$.',
    )


def make_exp4_outputs() -> None:
    fp = RAW_DIR / "exp4_ablation.json"
    data = json.loads(fp.read_text(encoding="utf-8"))
    s1 = data["stage1_ablation"]
    s2 = data["stage2_ablation"]

    s1_best_hv = max(np.mean([v["hv_sotif"] for v in vals]) for vals in s1.values())
    s1_best_fdr = max(np.mean([100.0 * v["sotif_fdr"] for v in vals]) for vals in s1.values())
    s1_best_feas = max(np.mean([100.0 * v["sotif_feas_rate"] for v in vals]) for vals in s1.values())

    s2_best_hit = max(np.mean([100.0 * v["raw_failure_rate"] for v in vals]) for vals in s2.values())
    s2_best_se = min(np.mean([v["std_err"] for v in vals]) for vals in s2.values())
    s2_best_mw = min(np.max([v["max_weight"] for v in vals]) for vals in s2.values())

    s1_label_map = {
        "PA-SAMIS (Full)": "\\textbf{PA-SAMIS (Full)}",
        "w/o Matérn ARD Prior": "SE-GP, learned $f_2$",
        "w/o Uncertainty Acq.": "Mean-only objectives",
        "w/o SOTIF Constraint": "No search constraints",
    }

    rows = []
    for k, vals in s1.items():
        hvs = [v["hv_sotif"] for v in vals]
        fdrs = [100.0 * v["sotif_fdr"] for v in vals]
        feass = [100.0 * v["sotif_feas_rate"] for v in vals]
        rows.append(
            [
                s1_label_map.get(k, k),
                "Stage 1",
                fmt_mean_std(hvs, 4, abs(np.mean(hvs) - s1_best_hv) < 1e-9),
                fmt_mean_std(fdrs, 1, abs(np.mean(fdrs) - s1_best_fdr) < 1e-9),
                fmt_mean_std(feass, 1, abs(np.mean(feass) - s1_best_feas) < 1e-9),
                "---",
                "---",
            ]
        )
    rows.append(["\\midrule"])
    for k, vals in s2.items():
        hits = [100.0 * v["raw_failure_rate"] for v in vals]
        ses = [v["std_err"] for v in vals]
        mw = float(np.max([v["max_weight"] for v in vals]))
        lbl = f"\\textbf{{{k}}}" if "Full" in k else k.replace("w/o Pareto Warm-Start", "No bank, all axes")
        rows.append(
            [
                lbl,
                "Stage 2",
                "---",
                fmt_mean_std(hits, 1, abs(np.mean(hits) - s2_best_hit) < 1e-9),
                "---",
                fmt_mean_std(ses, 4, abs(np.mean(ses) - s2_best_se) < 1e-9),
                f"\\textbf{{{mw:.2f}}}" if abs(mw - s2_best_mw) < 1e-9 else f"{mw:.2f}",
            ]
        )

    export_table_both(
        "tab4_exp4_ablation.tex",
        caption="Component Ablation Study for Stage 1 ($B=180$) and Stage 2 ($N_{\\text{tot}}=320$, Frozen i.i.d.) Across 5 Seeds.",
        label="tab:exp4_ablation",
        headers=["Configuration", "Stage", "Feasible HV $\\uparrow$", "Valid FDR / Hit (\\%)", "Feas. (\\%)", "IS Mean SE $\\downarrow$", "$W_{\\max}$"],
        rows=rows,
        col_spec="lcccccc",
        wide=True,
        note='The same visibility and occlusion thresholds apply to all search results. Removing the bank also disables subspace selection. Values following $\\pm$ denote SD across seeds.',
    )


def make_exp6_outputs() -> None:
    fp = RAW_DIR / "exp6_hardening.json"
    data = json.loads(fp.read_text(encoding="utf-8"))
    if "_protocol" not in data:
        raise ValueError(f"{fp} lacks the 35-frame evaluation protocol.")

    regimes = [
        ("Clean Pretrained", "Pretrained YOLO11m"),
        ("Uniform-Robo Fine-Tune", "Single-axis augmentation"),
        ("Random-Aug Fine-Tune", "Random augmentation"),
        ("PA-SAMIS Guided (Ours)", "\\textbf{Guided augmentation (Ours)}"),
    ]

    best_clean = max(data[r]["clean"]["f1"] for r, _ in regimes)
    best_stress = max(data[r]["stress"]["f1"] for r, _ in regimes)
    best_unused = max(data[r]["unused_pooled"]["f1"] for r, _ in regimes)
    best_swpf = min(data[r]["stress_mean_swpf"] for r, _ in regimes)
    best_pfail = min(data[r]["p_fail_mean"] for r, _ in regimes)

    rows = []
    for r_key, r_disp in regimes:
        m = data[r_key]
        cf1 = 100.0 * m["clean"]["f1"]
        sf1 = 100.0 * m["stress"]["f1"]
        uf1 = 100.0 * m["unused_pooled"]["f1"]
        tp, fp_c, fn = m["stress"]["tp"], m["stress"]["fp"], m["stress"]["fn"]
        swpf = m["stress_mean_swpf"]
        pf = 100.0 * m["p_fail_mean"]
        pf_se = 100.0 * m["p_fail_se_pooled"]
        red = m["p_fail_reduction_pct"]
        red_str = "---" if r_key == "Clean Pretrained" else f"{-red:+.1f}\\%"
        if abs(m["p_fail_mean"] - best_pfail) < 1e-9:
            red_str = f"\\textbf{{{red_str}}}"

        rows.append(
            [
                r_disp,
                f"\\textbf{{{cf1:.2f}}}" if abs(m["clean"]["f1"] - best_clean) < 1e-9 else f"{cf1:.2f}",
                f"\\textbf{{{sf1:.2f}}}" if abs(m["stress"]["f1"] - best_stress) < 1e-9 else f"{sf1:.2f}",
                f"{tp} / {fp_c} / {fn}",
                f"\\textbf{{{uf1:.2f}}}" if abs(m["unused_pooled"]["f1"] - best_unused) < 1e-9 else f"{uf1:.2f}",
                f"\\textbf{{{swpf:.3f}}}" if abs(swpf - best_swpf) < 1e-9 else f"{swpf:.3f}",
                f"\\textbf{{{pf:.2f} $\\pm$ {pf_se:.2f}}}" if abs(m["p_fail_mean"] - best_pfail) < 1e-9 else f"{pf:.2f} $\\pm$ {pf_se:.2f}",
                red_str,
            ]
        )

    export_table_both(
        "tab5_exp6_hardening.tex",
        caption="Detector evaluation on 35 held-out KITTI images (\\texttt{0115}--\\texttt{0149}).",
        label="tab:exp6_hardening",
        headers=["Training Regime", "Clean F1 (\\%)", "Replay F1 (\\%)", "Replay TP/FP/FN", "Unused F1 (\\%)", "Replay SWPF $\\downarrow$", "$\\hat{P}_{\\text{fail}} \\pm$ SE (\\%)", "Risk $\\Delta$"],
        rows=rows,
        col_spec="lccccccc",
        wide=True,
        note='Class-agnostic micro F1 at IoU $\\ge 0.50$ and confidence $\\ge 0.20$ on 162 boxes. Unused F1 pools three rounds on the same images. Probability estimates for frames 0126, 0120 and 0119 give the three-run mean $\\pm$ one pooled SE. Relative changes use the pretrained model as baseline.',
    )


def export_tables() -> None:
    make_table0_odd_space()
    make_exp1_outputs()
    make_exp2_outputs()
    make_exp3_outputs()
    make_exp4_outputs()
    make_exp6_outputs()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-gallery", action="store_true",
        help="Compatibility flag. The gallery always uses archived detections.",
    )
    parser.parse_args()
    from scripts.plot_paper import plot_all

    plot_all()
    export_tables()
    target = Path("results/figures")
    target.mkdir(parents=True, exist_ok=True)
    for source in Path("paper/figures").glob("fig[0-8]_*"):
        if source.suffix.lower() in (".pdf", ".svg", ".png"):
            copyfile(source, target / source.name)
    print("Exported figures and tables to paper/ and results/.")


if __name__ == "__main__":
    main()
