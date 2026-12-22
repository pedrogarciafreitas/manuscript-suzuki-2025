"""Turn the fold logs into every number, table, figure and text draft of the revision.

Output folder (default <results>/analysis):
    oof_predictions.csv        all out-of-fold predictions (released with the code)
    foldwise_metrics.csv       per job x fold metrics (sklearn, as the original code)
    foldwise_summary.csv       per job: mean, SD (ddof=1), number of undefined folds
    pooled.csv / paired.csv    pooled OOF metrics + subject-cluster bootstrap CIs
    ablation.csv, ablation_pooled.csv, oversampling.csv, subject_errors.csv,
    condition_errors.csv, lr_selected.csv, benchmark.csv
    values.json                everything fill_manuscript_tables.py needs
    latex/                     the same content as .tex snippets (to paste by hand)
    figures/                   failure_cases.pdf, benchmark_common.pdf
    report.md                  summary, consistency checks of the manuscript claims
"""
from __future__ import annotations

import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from . import latexfmt as L
from . import metrics as M
from .config import (ABLATION_BACKBONES, AEON_MODELS, APP_LR, FAMILY_TABLES, MASTER_SEED,
                     N_BOOTSTRAP, OVERSAMPLING_MODELS, PRINCIPAL, REFERENCE, RESOURCES, RISEC, TDE,
                     TOP12, TOP12_VISION_MODELS, VISION_MODELS, Job, PROJECTIONS_ALL, PROJECTIONS_SINGLE,
                     V, A)
from .splits import TAG_BOOT, derive_seed

N_FOLDS = 12


# ============================================================== loading
def load_runs(results_dir):
    recs, meta = [], []
    for path in sorted(glob.glob(os.path.join(results_dir, "runs", "*", "fold_*.json"))):
        with open(path) as f:
            r = json.load(f)
        for p in r["predictions"]:
            recs.append(dict(job_id=r["job_id"], model=r["model"], variant=r["variant"],
                             oversample=r["oversample"], fold=r["fold"], **p))
        ff = r.get("final_fit") or {}
        meta.append(dict(job_id=r["job_id"], fold=r["fold"], test_subject=r["plan"]["test_subject"],
                         lr=r.get("lr"), n_trials=len(r.get("trials") or []),
                         n_pruned=sum(t["state"] == "PRUNED" for t in (r.get("trials") or [])),
                         final_epochs=ff.get("epochs_run"), final_best_epoch=ff.get("best_epoch"),
                         final_valid_acc=ff.get("best_valid_acc"), seconds=r.get("seconds"),
                         master_seed=r.get("master_seed"), n_trials_cfg=r.get("n_trials"),
                         max_epochs_cfg=r.get("max_epochs"), es_loss=r.get("es_loss"),
                         pretrained=r.get("pretrained"), versions=json.dumps(r.get("versions"))))
    oof = pd.DataFrame(recs)
    meta = pd.DataFrame(meta)
    return oof, meta


class Results:
    def __init__(self, results_dir, n_boot=N_BOOTSTRAP, seed=None):
        self.results_dir = results_dir
        self.oof, self.meta = load_runs(results_dir)
        if self.oof.empty:
            raise SystemExit(f"no fold results found under {results_dir}/runs - run the experiments first")
        self.seed = int(self.meta.master_seed.dropna().iloc[0]) if seed is None else seed
        self.n_folds_of = self.meta.groupby("job_id").fold.nunique().to_dict()
        self.subjects = sorted(self.oof.subject.unique())
        # fold-wise metrics
        rows = []
        for (jid, fold), d in self.oof.groupby(["job_id", "fold"]):
            rows.append(dict(job_id=jid, fold=fold, subject=d.subject.iloc[0], **M.foldwise(d.y_true, d.y_pred)))
        self.fw = pd.DataFrame(rows)
        self.summary = pd.DataFrame(
            [dict(job_id=j, n_folds=len(d), **M.summarize_folds(d)) for j, d in self.fw.groupby("job_id")]
        ).set_index("job_id")
        self.W = M.bootstrap_weights(len(self.subjects), n_boot, derive_seed(self.seed, 0, TAG_BOOT))
        self.n_boot = n_boot
        # recording-level ground truth (from any complete job)
        any_job = self.oof.groupby("job_id").record_id.nunique().idxmax()
        self.truth = (self.oof[self.oof.job_id == any_job]
                      .drop_duplicates("record_id")[["record_id", "subject", "condition", "y_true"]]
                      .sort_values("record_id").reset_index(drop=True))

    # ------------------------------------------------------------------
    def complete(self, job: Job) -> bool:
        return self.n_folds_of.get(job.job_id, 0) >= len(self.subjects)

    def s(self, job: Job):
        return self.summary.loc[job.job_id] if job.job_id in self.summary.index else None

    def per_subject(self, job: Job):
        d = self.oof[self.oof.job_id == job.job_id]
        return M.subject_counts(d, self.subjects)

    def pooled(self, job: Job):
        return M.pooled_with_ci(self.per_subject(job), self.W)

    def paired(self, a: Job, b: Job):
        return M.paired_diff_ci(self.per_subject(a), self.per_subject(b), self.W)

    def oof_of(self, job: Job):
        return self.oof[self.oof.job_id == job.job_id]


def name_of(job: Job, with_proj=False):
    return job.display(with_variant=with_proj)


def short(job: Job):
    """'WiResNet: 101-2 + PMix' style used in the manuscript's row labels"""
    if job.is_vision:
        return f"{VISION_MODELS[job.model].display} + {job.variant}"
    return AEON_MODELS[job.model]


# ============================================================== table builders
def entry(R: Results, job: Job, proj_label=None):
    s = R.s(job)
    return dict(name=name_of(job), proj=proj_label or (job.variant if job.is_vision else "N.A."),
                kappa_mean=s.kappa_mean, kappa_sd=s.kappa_sd, f1_mean=s.f1_mean, f1_sd=s.f1_sd,
                precision_mean=s.precision_mean, precision_sd=s.precision_sd)


def family_tables(R: Results):
    out, missing = {}, {}
    for label, fam in FAMILY_TABLES:
        jobs = [V(m, p) for m in sorted(k for k, v in VISION_MODELS.items() if v.family == fam)
                for p in PROJECTIONS_ALL]
        miss = [j.job_id for j in jobs if not R.complete(j)]
        if miss:
            missing[label] = miss
            continue
        out[label] = L.results_rows([entry(R, j) for j in jobs], with_projection=True)
    jobs = [A(m) for m in sorted(AEON_MODELS)]
    ok = [j for j in jobs if R.complete(j)]
    miss = [j.job_id for j in jobs if not R.complete(j)]
    if ok and not miss:
        out["Non-CV"] = L.results_rows([entry(R, j) for j in ok], with_projection=False, group_first_col=False)
    elif miss:
        missing["Non-CV"] = miss
    miss = [j.job_id for j in TOP12 if not R.complete(j)]
    if not miss:
        out["best models"] = L.results_rows([entry(R, j) for j in TOP12], with_projection=True, group_first_col=False)
    else:
        missing["best models"] = miss
    return out, missing


def rows_pooled(R, pooled):
    lines = []
    for j in PRINCIPAL:
        p = pooled[j.job_id]
        c = p["counts"]
        name = VISION_MODELS[j.model].display if j.is_vision else AEON_MODELS[j.model]
        proj = j.variant if j.is_vision else "N.A."
        cells = [name, proj, str(c["TP"]), str(c["FN"]), str(c["FP"]), str(c["TN"])]
        for k in ("kappa", "sensitivity", "specificity", "precision", "f1", "bacc"):
            cells.append(L.ci(p[k]["est"], p[k]["lo"], p[k]["hi"]))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def rows_paired(R, paired):
    lines = []
    for j in PRINCIPAL[1:]:
        d = paired[j.job_id]
        cells = [short(j)]
        for k in ("kappa", "f1", "precision", "bacc"):
            x = d[k]
            c = L.ci(x["est"], x["lo"], x["hi"], sign=True)
            cells.append(c + ("$^{*}$" if x["excludes_zero"] else ""))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def ablation_analysis(R):
    rows, pooled_rows, tex = [], [], []
    for m in ABLATION_BACKBONES:
        jobs = {v: V(m, v) for v in ("GAF", "MTF", "RP", "STACK", "AVG", "PMix")}
        if not all(R.complete(j) for j in jobs.values()):
            return None, None, None
        singles = sorted(PROJECTIONS_SINGLE, key=lambda p: (-np.nan_to_num(R.s(jobs[p]).kappa_mean, nan=-9),
                                                            -np.nan_to_num(R.s(jobs[p]).f1_mean, nan=-9),
                                                            PROJECTIONS_SINGLE.index(p)))
        best = singles[0]
        cols = {"single": jobs[best], "STACK": jobs["STACK"], "AVG": jobs["AVG"], "PMix": jobs["PMix"]}
        row = dict(model=m, display=VISION_MODELS[m].display, best_single=best)
        cells = [VISION_MODELS[m].display]
        for key, j in cols.items():
            s = R.s(j)
            row[f"{key}_kappa_mean"], row[f"{key}_kappa_sd"] = s.kappa_mean, s.kappa_sd
            row[f"{key}_f1_mean"], row[f"{key}_f1_sd"] = s.f1_mean, s.f1_sd
            k = L.pm(s.kappa_mean, s.kappa_sd)
            if key == "single":
                k += f"\\textsuperscript{{{best}}}"
            cells += [k, L.pm(s.f1_mean, s.f1_sd)]
        rows.append(row)
        tex.append(" & ".join(cells) + r" \\")
        for other in ("single", "STACK", "AVG"):
            d = R.paired(jobs["PMix"], cols[other])
            pk = R.pooled(cols[other])["kappa"]
            pooled_rows.append(dict(model=m, display=VISION_MODELS[m].display, comparator=other,
                                    comparator_variant=cols[other].variant,
                                    pmix_pooled_kappa=R.pooled(jobs["PMix"])["kappa"]["est"],
                                    comparator_pooled_kappa=pk["est"],
                                    dkappa=d["kappa"]["est"], dkappa_lo=d["kappa"]["lo"], dkappa_hi=d["kappa"]["hi"],
                                    dkappa_excl0=d["kappa"]["excludes_zero"],
                                    df1=d["f1"]["est"], df1_lo=d["f1"]["lo"], df1_hi=d["f1"]["hi"]))
    return pd.DataFrame(rows), pd.DataFrame(pooled_rows), "\n".join(tex)


def subject_error_tables(R):
    jobs = PRINCIPAL
    if not all(R.complete(j) for j in jobs):
        return None, None, None, None
    sub_rows, tex = [], []
    for s in R.subjects:
        t = R.truth[R.truth.subject == s]
        bad = t[t.y_true == 0]
        lowq = "0" if bad.empty else f"{len(bad)} ({','.join('W' if c == 'walking' else 'S' for c in bad.condition)})"
        cells = [s, lowq]
        row = dict(subject=s, low_quality=len(bad))
        for j in jobs:
            d = R.oof_of(j)
            d = d[d.subject == s]
            fp = d[(d.y_true == 0) & (d.y_pred == 1)]
            fn = d[(d.y_true == 1) & (d.y_pred == 0)]
            parts = []
            for lab, e in (("FP", fp), ("FN", fn)):
                if len(e):
                    conds = ",".join("W" if c == "walking" else "S" for c in e.condition)
                    parts.append(f"{len(e)} {lab} ({conds})")
            cells.append("; ".join(parts) if parts else "--")
            row[f"{j.job_id}_FP"], row[f"{j.job_id}_FN"] = len(fp), len(fn)
        sub_rows.append(row)
        tex.append(" & ".join(cells) + r" \\")
    cond_rows, ctex = [], []
    for j in jobs:
        d = R.oof_of(j)
        r = {}
        for cond, cl in (("static", "Static"), ("walking", "Walking")):
            dd = d[d.condition == cond]
            r[f"{cl} FP"] = int(((dd.y_true == 0) & (dd.y_pred == 1)).sum())
            r[f"{cl} FN"] = int(((dd.y_true == 1) & (dd.y_pred == 0)).sum())
        cond_rows.append(dict(job_id=j.job_id, display=short(j), **r))
        ctex.append(" & ".join([short(j)] + [str(r[k]) for k in ("Static FP", "Static FN", "Walking FP", "Walking FN")]) + r" \\")
    return pd.DataFrame(sub_rows), "\n".join(tex), pd.DataFrame(cond_rows), "\n".join(ctex)


def oversampling_analysis(R):
    rows, tex = [], []
    for m in OVERSAMPLING_MODELS:
        a, b = V(m, "PMix", True), V(m, "PMix", False)
        if not (R.complete(a) and R.complete(b)):
            return None, None
        pa, pb = R.pooled(a), R.pooled(b)
        d = R.paired(b, a)
        cells = [short(a)]
        row = dict(model=m, display=short(a))
        for tag, p in (("with", pa), ("without", pb)):
            for k in ("kappa", "sensitivity", "specificity", "precision", "f1"):
                cells.append(L.f3(p[k]["est"]))
                row[f"{tag}_{k}"] = p[k]["est"]
        for k in ("kappa", "f1", "precision", "sensitivity", "specificity"):
            row[f"delta_{k}"], row[f"delta_{k}_lo"], row[f"delta_{k}_hi"] = d[k]["est"], d[k]["lo"], d[k]["hi"]
        rows.append(row)
        tex.append(" & ".join(cells) + r" \\")
    return pd.DataFrame(rows), "\n".join(tex)


def lr_analysis(R):
    rows, tex = [], []
    try:
        from .models import build_model, count_trainable
        have_torch = True
    except Exception:
        have_torch = False
    for m in TOP12_VISION_MODELS:
        spec = VISION_MODELS[m]
        row = dict(model=m, display=spec.display, size=spec.size)
        cells = [spec.display]
        params = None
        if have_torch:
            try:
                params = count_trainable(build_model(m, "PMix", pretrained=False))
            except Exception:
                params = None
        row["trainable_params_pmix"] = params
        cells.append("--" if params is None else f"{params / 1e6:.2f}")
        cells.append(f"${spec.size}\\times{spec.size}$")
        for p in ("PMix", "RP"):
            j = V(m, p)
            lrs = R.meta[R.meta.job_id == j.job_id].lr.dropna().to_numpy()
            if R.complete(j) and len(lrs):
                row[f"lr_{p}_median"], row[f"lr_{p}_min"], row[f"lr_{p}_max"] = np.median(lrs), lrs.min(), lrs.max()
                cells.append(f"{L.sci(np.median(lrs))} [{L.sci(lrs.min())}, {L.sci(lrs.max())}]")
            else:
                cells.append(r"\TBD")
        rows.append(row)
        tex.append(" & ".join(cells) + r" \\")
    return pd.DataFrame(rows), "\n".join(tex)


def load_benchmarks(results_dir):
    out = {}
    for p in glob.glob(os.path.join(results_dir, "benchmark", "*.json")):
        with open(p) as f:
            b = json.load(f)
        out[b["job_id"]] = b
    return out


def rows_resources(bench):
    tex, rows = [], []
    for j in RESOURCES:
        b = bench.get(j.job_id)
        if b is None:
            return None, None
        vis = j.is_vision

        def med(k):
            return b[k]["median"] if (vis and k in b) else None
        tot = b["total"]
        cells = [short(j) if vis else AEON_MODELS[j.model],
                 f"{b['storage_mb']:.2f}", f"{b['peak_rss_mb']:.0f}",
                 "--" if b.get("peak_gpu_alloc_mb") is None else f"{b['peak_gpu_alloc_mb']:.0f}",
                 "--" if not vis else f"{med('projection'):.2f}",
                 "--" if not vis else f"{med('h2d'):.3f}",
                 "--" if not vis else f"{med('forward'):.2f}",
                 f"{tot['median']:.2f} [{tot['q1']:.2f}, {tot['q3']:.2f}]"]
        tex.append(" & ".join(cells) + r" \\")
        rows.append(dict(job_id=j.job_id, display=short(j), storage_mb=b["storage_mb"], peak_rss_mb=b["peak_rss_mb"],
                         peak_gpu_mb=b.get("peak_gpu_alloc_mb"), projection_ms=med("projection"),
                         h2d_ms=med("h2d"), forward_ms=med("forward"), total_ms=tot["median"],
                         total_q1=tot["q1"], total_q3=tot["q3"], device=b.get("device_name")))
    return pd.DataFrame(rows), "\n".join(tex)


# ============================================================== main
def run(results_dir, out_dir=None, data_root=None, n_boot=N_BOOTSTRAP, make_figures=True, reader="original"):
    from . import texts
    out_dir = out_dir or os.path.join(results_dir, "analysis")
    os.makedirs(os.path.join(out_dir, "latex"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    R = Results(results_dir, n_boot=n_boot)
    values = dict(rows={}, family_tables={}, inline={}, drafts={}, notes=[], missing={})

    R.oof.to_csv(os.path.join(out_dir, "oof_predictions.csv"), index=False)
    R.fw.to_csv(os.path.join(out_dir, "foldwise_metrics.csv"), index=False)
    summ = R.summary.copy()
    summ.insert(0, "display", [short(Job.from_id(j)) for j in summ.index])
    summ.to_csv(os.path.join(out_dir, "foldwise_summary.csv"))
    R.meta.to_csv(os.path.join(out_dir, "lr_selected.csv"), index=False)
    incomplete = {j: n for j, n in R.n_folds_of.items() if n < len(R.subjects)}
    if incomplete:
        values["notes"].append(f"incomplete jobs (folds done): {incomplete}")

    # ---------------- family + top-12 tables
    fam, miss = family_tables(R)
    values["family_tables"] = fam
    values["missing"]["family_tables"] = {k: len(v) for k, v in miss.items()}
    for label, rows in fam.items():
        with open(os.path.join(out_dir, "latex", f"table_Averages_of_{label.replace(' ', '_')}.tex"), "w") as f:
            f.write(rows + "\n")

    # ---------------- pooled & paired
    principal_ok = all(R.complete(j) for j in PRINCIPAL)
    pooled = paired = None
    if principal_ok:
        pooled = {j.job_id: R.pooled(j) for j in PRINCIPAL}
        paired = {j.job_id: R.paired(REFERENCE, j) for j in PRINCIPAL[1:]}
        values["rows"]["pooled"] = rows_pooled(R, pooled)
        values["rows"]["paired"] = rows_paired(R, paired)
        pd.DataFrame([dict(job_id=k, display=short(Job.from_id(k)), metric=m, **({"est": v[m]["est"], "lo": v[m]["lo"], "hi": v[m]["hi"]} if m != "counts" else v[m]))
                      for k, v in pooled.items() for m in v]).to_csv(os.path.join(out_dir, "pooled.csv"), index=False)
        pd.DataFrame([dict(comparator=k, display=short(Job.from_id(k)), metric=m, **v[m])
                      for k, v in paired.items() for m in v]).to_csv(os.path.join(out_dir, "paired.csv"), index=False)
    else:
        values["missing"]["pooled"] = [j.job_id for j in PRINCIPAL if not R.complete(j)]

    # ---------------- ablation
    ab, ab_pooled, ab_tex = ablation_analysis(R)
    if ab is not None:
        ab.to_csv(os.path.join(out_dir, "ablation.csv"), index=False)
        ab_pooled.to_csv(os.path.join(out_dir, "ablation_pooled.csv"), index=False)
        values["rows"]["ablation"] = ab_tex

    # ---------------- failure modes
    se, se_tex, ce, ce_tex = subject_error_tables(R)
    if se is not None:
        se.to_csv(os.path.join(out_dir, "subject_errors.csv"), index=False)
        ce.to_csv(os.path.join(out_dir, "condition_errors.csv"), index=False)
        values["rows"]["subject_errors"] = se_tex
        values["rows"]["condition_errors"] = ce_tex

    # ---------------- oversampling
    ov, ov_tex = oversampling_analysis(R)
    if ov is not None:
        ov.to_csv(os.path.join(out_dir, "oversampling.csv"), index=False)
        values["rows"]["oversampling"] = ov_tex

    # ---------------- learning rates (appendix)
    lr_df, lr_tex = lr_analysis(R)
    lr_df.to_csv(os.path.join(out_dir, "lr_appendix.csv"), index=False)
    if all(R.complete(j) for j in APP_LR):
        values["rows"]["app_lr"] = lr_tex
    else:
        values["rows"]["app_lr_partial"] = lr_tex

    # ---------------- benchmark
    bench = load_benchmarks(results_dir)
    bdf, btex = rows_resources(bench)
    if bdf is not None:
        bdf.to_csv(os.path.join(out_dir, "benchmark.csv"), index=False)
        values["rows"]["resources"] = btex
    values["benchmark"] = bench

    # ---------------- environment
    env_path = os.path.join(results_dir, "env.json")
    values["env"] = json.load(open(env_path)) if os.path.exists(env_path) else None

    # ---------------- texts, inline values and checks
    texts.build(R, values, pooled, paired, ab, ab_pooled, se, ce, ov, bdf)

    # ---------------- figures
    if make_figures:
        from . import figures
        try:
            if se is not None and data_root:
                p = figures.failure_cases(R, data_root, os.path.join(out_dir, "figures"), reader=reader)
                values["figures"] = values.get("figures", {}) | {"failure_cases": p}
        except Exception as e:  # dataset not reachable etc.
            values["notes"].append(f"failure figure not produced: {e}")
        try:
            if bench:
                p = figures.benchmark_figure(bench, os.path.join(out_dir, "figures"))
                values["figures"] = values.get("figures", {}) | {"benchmark_common": p}
        except Exception as e:
            values["notes"].append(f"benchmark figure not produced: {e}")

    # ---------------- write
    for name, rows in values["rows"].items():
        with open(os.path.join(out_dir, "latex", f"rows_{name}.tex"), "w") as f:
            f.write(rows + "\n")
    with open(os.path.join(out_dir, "latex", "inline_values_and_drafts.tex"), "w") as f:
        for k, v in values["inline"].items():
            f.write(f"% {k}\n{v}\n\n")
        for k, v in values["drafts"].items():
            f.write(f"% ---- draft: {k}\n{v}\n\n")
    with open(os.path.join(out_dir, "values.json"), "w") as f:
        json.dump(values, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    texts.write_report(R, values, os.path.join(out_dir, "report.md"))
    print(f"analysis written to {out_dir}")
    for n in values["notes"]:
        print("NOTE:", n)
    for c in values.get("checks", []):
        print(("PASS " if c["ok"] else "FAIL ") + c["claim"])
    return values
