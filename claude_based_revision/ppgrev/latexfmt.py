"""LaTeX formatting helpers reproducing the style of the manuscript tables."""
from __future__ import annotations

import math

import numpy as np

DOWN = r"$\triangledown$\,"
UP = r"$\triangle$\,"


def isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def f3(x):
    return "--" if isnan(x) else f"{x:.3f}"


def f2(x):
    return "--" if isnan(x) else f"{x:.2f}"


def signed(x, nd=3):
    if isnan(x):
        return "--"
    if abs(x) < 0.5 * 10 ** (-nd):
        x = 0.0
    return f"${x:+.{nd}f}$"


def ci(est, lo, hi, nd=3, nd_ci=2, sign=False):
    if isnan(est):
        return "--"
    e = signed(est, nd) if sign else f"{est:.{nd}f}"
    if isnan(lo) or isnan(hi):
        return e
    if sign:
        return f"{e} [${lo:.{nd_ci}f}$, ${hi:.{nd_ci}f}$]"
    return f"{e} [{lo:.{nd_ci}f}, {hi:.{nd_ci}f}]"


def pm(mu, sd, nd=3):
    if isnan(mu):
        return "--"
    return f"${mu:.{nd}f}\\pm{(0.0 if isnan(sd) else sd):.{nd}f}$"


def sci(x):
    """3.2e-04 -> $3.2\\times10^{-4}$"""
    if isnan(x):
        return "--"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.1f}\\times10^{{{e}}}$"


def quartile_marks(values, higher_is_better=True):
    """Marks of the manuscript tables: value <= Q1 -> down (bad) / up (good for SDs),
    value >= Q3 -> up / down; best value(s) in bold.  numpy linear quantiles per column."""
    v = np.array([np.nan if isnan(x) else x for x in values], dtype=float)
    ok = np.isfinite(v)
    out = [""] * len(v)
    bold = [False] * len(v)
    if ok.sum() == 0:
        return out, bold
    q1, q3 = np.percentile(v[ok], [25, 75])
    best = np.nanmax(v) if higher_is_better else np.nanmin(v)
    for i, x in enumerate(v):
        if not np.isfinite(x):
            continue
        r = round(x, 3)
        if r <= round(q1, 3) + 1e-12:
            out[i] = DOWN if higher_is_better else UP
        elif r >= round(q3, 3) - 1e-12:
            out[i] = UP if higher_is_better else DOWN
        bold[i] = abs(r - round(best, 3)) < 1e-12
    return out, bold


def marked_cells(values, higher_is_better=True):
    marks, bold = quartile_marks(values, higher_is_better)
    cells = []
    for x, m, b in zip(values, marks, bold):
        if isnan(x):
            cells.append("--")
            continue
        c = f"{m}{x:.3f}"
        cells.append(f"\\textbf{{{c}}}" if b else c)
    return cells


def results_rows(entries, with_projection=True, group_first_col=True):
    """entries: list of dict(name, proj, kappa_mean, kappa_sd, f1_mean, f1_sd, precision_mean, precision_sd).
    Returns the body rows (between \\midrule and \\bottomrule) of a results table."""
    cols = {}
    for key in ("kappa", "f1", "precision"):
        cols[key + "_mean"] = marked_cells([e[key + "_mean"] for e in entries], True)
        cols[key + "_sd"] = marked_cells([e[key + "_sd"] for e in entries], False)
    rows, prev = [], None
    for i, e in enumerate(entries):
        name = e["name"]
        first = "" if (group_first_col and name == prev) else name
        prev = name
        cells = [first]
        if with_projection:
            cells.append(r"\purpole{PMix}" if e["proj"] == "PMix" else e["proj"])
        for key in ("kappa", "f1", "precision"):
            cells.append(f"{cols[key + '_mean'][i]} $\\pm$ {cols[key + '_sd'][i]}")
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows)
