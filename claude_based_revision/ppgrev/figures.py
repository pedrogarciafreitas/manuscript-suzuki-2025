"""Figures of the revision (plain matplotlib; PDF for the LaTeX manuscript).

failure_cases.pdf   : full page width (7.2 in), representative false acceptances and
                      false rejections with their GASF, GADF, MTF and RP images
benchmark_common.pdf: one column (3.5 in), end-to-end latency per model under the
                      common benchmark protocol (median and inter-quartile range)
"""
from __future__ import annotations

import os

import numpy as np

SIZES = (9, 8, 7)          # base / annotation / ticks, in points at final size
OKABE = {"total": "#000000", "projection": "#0072B2", "forward": "#D55E00", "h2d": "#009E73"}


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": SIZES[0], "axes.titlesize": SIZES[0], "axes.labelsize": SIZES[0],
        "legend.fontsize": SIZES[1], "xtick.labelsize": SIZES[2], "ytick.labelsize": SIZES[2],
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "xtick.direction": "out", "ytick.direction": "out",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight",
    })


def _pick_cases(R, jobs, n_each=2):
    """Records misclassified by the most comparators: up to n_each FP and n_each FN."""
    import pandas as pd
    d = pd.concat([R.oof_of(j).assign(job=j.job_id) for j in jobs])
    d["err"] = d.y_true != d.y_pred
    g = d.groupby("record_id").agg(n_err=("err", "sum"), y_true=("y_true", "first"),
                                   subject=("subject", "first"), condition=("condition", "first"))
    cases = []
    for y, kind in ((0, "False acceptance"), (1, "False rejection")):
        sub = g[(g.y_true == y) & (g.n_err > 0)].sort_values(["n_err"], ascending=False).head(n_each)
        for rid, r in sub.iterrows():
            wrong = d[(d.record_id == rid) & d.err].job.tolist()
            cases.append(dict(record_id=rid, kind=kind, n_err=int(r.n_err), subject=r.subject,
                              condition=r.condition, y_true=y, wrong=wrong))
    return cases


def failure_cases(R, data_root, out_dir, n_each=2, reader="original"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import data as D
    from .config import PRINCIPAL
    from .projections import project_one, PMIX_CHANNEL_NAMES
    _style()
    ds = D.load_butppg(data_root, reader)
    cases = _pick_cases(R, PRINCIPAL, n_each)
    if not cases:
        return None
    order = ["GASF", "GADF", "MTF", "RP"]
    ncol, nrow = 5, len(cases)
    fig = plt.figure(figsize=(7.2, 1.45 * nrow + 0.35))
    gs = fig.add_gridspec(nrow, ncol, width_ratios=[2.6, 1, 1, 1, 1], wspace=0.08, hspace=0.55)
    for i, c in enumerate(cases):
        k = int(np.flatnonzero(ds.table.record_id.to_numpy() == c["record_id"])[0])
        sig = ds.X[k]
        fs = int(ds.table.fs.iloc[k]) or 30
        ax = fig.add_subplot(gs[i, 0])
        ax.plot(np.arange(len(sig)) / fs, sig, color="#222222", lw=0.8)
        ax.margins(x=0, y=0.08)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        if i == nrow - 1:
            ax.set_xlabel("Time (s)")
        else:
            ax.set_xticklabels([])
        lab = "low quality" if c["y_true"] == 0 else "high quality"
        ax.set_title(f"{c['kind']}: {c['subject']}, record {c['record_id']} ({c['condition']}, {lab})\n"
                     f"misclassified by {c['n_err']} of {len(PRINCIPAL)} comparators",
                     fontsize=SIZES[1], loc="left")
        P = project_one(sig, "PMix")
        chans = dict(zip(PMIX_CHANNEL_NAMES, P))
        for jx, name in enumerate(order):
            a = fig.add_subplot(gs[i, jx + 1])
            a.imshow(chans[name], cmap="viridis", origin="lower", interpolation="nearest")
            a.set_xticks([]), a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.5)
            if i == 0:
                a.set_title(name, loc="center")
    path = os.path.join(out_dir, "failure_cases.pdf")
    fig.savefig(path)
    fig.savefig(path[:-4] + ".png", dpi=150)
    plt.close(fig)
    with open(os.path.join(out_dir, "failure_cases_caption.txt"), "w") as f:
        f.write("Rows: recordings misclassified by the largest number of the six principal comparators "
                "(up to two false acceptances and two false rejections). Left: raw PPG (10 s, 30 Hz, arbitrary units). "
                "Right: its GASF, GADF, MTF and RP images (300x300, each on its own colour scale).\n")
        for c in cases:
            f.write(f"{c['record_id']}: wrong = {', '.join(c['wrong'])}\n")
    return path


def benchmark_figure(bench, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from .config import Job, AEON_MODELS, VISION_MODELS
    _style()
    items = []
    for jid, b in bench.items():
        j = Job.from_id(jid)
        name = f"{VISION_MODELS[j.model].display} + {j.variant}" if j.is_vision else AEON_MODELS[j.model]
        items.append((name, b, j.is_vision))
    items.sort(key=lambda t: t[1]["total"]["median"])
    fig, ax = plt.subplots(figsize=(3.5, 0.32 * len(items) + 0.9))
    for y, (name, b, vis) in enumerate(items):
        t = b["total"]
        ax.plot([t["q1"], t["q3"]], [y, y], color=OKABE["total"], lw=1.2, solid_capstyle="butt")
        ax.plot(t["median"], y, "o", color=OKABE["total"], ms=4.5, zorder=3)
        if vis:
            ax.plot(b["projection"]["median"], y, "^", mfc="none", mec=OKABE["projection"], ms=4.5, mew=1)
            ax.plot(b["forward"]["median"], y, "s", mfc="none", mec=OKABE["forward"], ms=4, mew=1)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([n for n, _, _ in items])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Latency per recording (ms, log scale)")
    ax.margins(y=0.08)
    xs = [v for _, b, vis in items for v in ([b["total"]["q1"], b["total"]["q3"]] +
                                              ([b["projection"]["median"], b["forward"]["median"]] if vis else []))]
    ax.set_xlim(min(xs) / 1.6, max(xs) * 1.6)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="k", marker="o", ms=4.5, lw=1.2, label="End-to-end (median, IQR)"),
         Line2D([], [], ls="", marker="^", mfc="none", mec=OKABE["projection"], ms=4.5, label="Projection (CPU)"),
         Line2D([], [], ls="", marker="s", mfc="none", mec=OKABE["forward"], ms=4, label="GPU forward pass")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=1, borderaxespad=0.3)
    path = os.path.join(out_dir, "benchmark_common.pdf")
    fig.savefig(path)
    fig.savefig(path[:-4] + ".png", dpi=200)
    plt.close(fig)
    return path
