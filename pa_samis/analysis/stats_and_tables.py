"""Statistical Testing (Wilcoxon + Holm-Bonferroni) & Automated LaTeX Table Exporter.

Implements Code-to-Paper Single Source of Truth: reads raw JSON/CSV experiment outputs
from `results/raw/` and writes publication-grade IEEE `booktabs` three-line LaTeX tables
directly to `paper/tables/*.tex` with zero manual transcription error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon


def holm_bonferroni_correction(p_values: Sequence[float]) -> List[float]:
    """Adjust p-values for multiple hypothesis testing via Holm-Bonferroni step-down."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda t: t[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[orig_i] = running_max
    return adjusted


def paired_significance_test(
    ours: Sequence[float],
    baseline: Sequence[float],
    higher_is_better: bool = True,
) -> Tuple[float, str]:
    """Run paired Wilcoxon signed-rank test (with Mann-Whitney fallback if ties/length differ).

    Returns:
        (p_value, symbol) where symbol is '++' (ours sig better p<0.01),
        '+' (p<0.05), '--'/'-' (ours sig worse), or '=' (not significant).
    """
    a = np.asarray(ours, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    diff = a - b
    if len(a) == len(b) and len(a) >= 5 and np.any(np.abs(diff) > 1e-12):
        try:
            _, p = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            p_val = float(p)
        except Exception:
            _, p = mannwhitneyu(a, b, alternative="two-sided")
            p_val = float(p)
    else:
        if np.allclose(a, b, atol=1e-12):
            return 1.0, "="
        _, p = mannwhitneyu(a, b, alternative="two-sided")
        p_val = float(p)

    better = (np.mean(a) > np.mean(b)) if higher_is_better else (np.mean(a) < np.mean(b))
    if p_val < 0.01:
        sym = "$\\uparrow\\uparrow$" if better else "$\\downarrow\\downarrow$"
    elif p_val < 0.05:
        sym = "$\\uparrow$" if better else "$\\downarrow$"
    else:
        sym = "$\\approx$"
    return p_val, sym


def fmt_mean_std(values: Sequence[float], decimals: int = 3, bold: bool = False) -> str:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return "--"
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    s = f"{mu:.{decimals}f} $\\pm$ {sd:.{decimals}f}"
    return f"\\textbf{{{s}}}" if bold else s


def write_latex_table(
    out_path: str | Path,
    caption: str,
    label: str,
    headers: List[str],
    rows: List[List[str]],
    col_spec: str | None = None,
    wide: bool = True,
    note: str = "",
) -> None:
    """Write a clean IEEE-style booktabs three-line table to a `.tex` file."""
    env = "table*" if wide else "table"
    if col_spec is None:
        col_spec = "l" + "c" * (len(headers) - 1)

    lines = [
        f"\\begin{{{env}}}[!t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4.5pt}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        if len(r) == 1 and r[0] == "\\midrule":
            lines.append("\\midrule")
        else:
            lines.append(" & ".join(r) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
        ]
    )
    if note:
        lines.append(f"\\\\[2pt]{{\\scriptsize {note}}}")
    lines.append(f"\\end{{{env}}}")

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
