"""Inline values, data-driven text drafts and consistency checks of the manuscript claims.

Every sentence produced here is built only from the computed numbers and uses
conservative wording; the drafts are inserted by the filler preceded by a LaTeX
comment so that the authors can find and check them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import latexfmt as L


def md(df, **kw):
    try:
        return df.to_markdown(**kw)
    except ImportError:          # 'tabulate' not installed
        return "```\n" + df.to_string(index=kw.get("index", True)) + "\n```"
from .config import (ABLATION_BACKBONES, AEON_MODELS, FAMILIES, OVERSAMPLING_MODELS, PRINCIPAL,
                     REFERENCE, RISEC, TDE, TOP12, VISION_MODELS, Job, MASTER_SEED, V, A)

WRN = REFERENCE
WRN_RP = V("WideResNet101_2", "RP")
R50 = V("ResNet50", "PMix")
MNAS = V("MNASNet_1_0", "PMix")
TDEJ, RISECJ = A(TDE), A(RISEC)

NICE = {  # names as used in the running text of the manuscript
    WRN.job_id: "Wide ResNet 101-2 with PMix", WRN_RP.job_id: "Wide ResNet 101-2 with RP",
    R50.job_id: "ResNet 50 with PMix", MNAS.job_id: "MNASNet 1.0 with PMix",
    TDEJ.job_id: "TDE", RISECJ.job_id: "RISEC",
}


def nice(job):
    if job.job_id in NICE:
        return NICE[job.job_id]
    if job.is_vision:
        return f"{VISION_MODELS[job.model].display} with {job.variant}"
    return AEON_MODELS[job.model]


def _pm(R, job, metric="kappa"):
    s = R.s(job)
    return None if s is None else L.pm(s[f"{metric}_mean"], s[f"{metric}_sd"])


def _ci_text(x, sign=True, nd=3):
    e = f"{x['est']:+.{nd}f}" if sign else f"{x['est']:.{nd}f}"
    return f"${e}$ [${x['lo']:.2f}$, ${x['hi']:.2f}$]"


def _list(items):
    items = list(items)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


# ======================================================================
def build(R, values, pooled, paired, ab, ab_pooled, se, ce, ov, bdf):
    inline, drafts, checks = values["inline"], values["drafts"], []
    values["checks"] = checks
    have = lambda *jobs: all(R.complete(j) for j in jobs)

    # ---------------- seeds (Sections 3.4 and Appendix A)
    seed = R.seed
    inline["seeds"] = (f"master seed {seed}; every fold, trial, data-split and bootstrap seed is derived from it "
                       r"with NumPy's \texttt{SeedSequence} and stored with the out-of-fold predictions")
    inline["seeds_appendix"] = (f"master seed {seed}; derived seeds (NumPy \\texttt{{SeedSequence}}) "
                                "stored in the released fold logs")

    # ---------------- undefined folds (Section 3.5)
    s = R.summary
    nk, npr, nf = int(s.kappa_n_undefined.max()), int(s.precision_n_undefined.max()), int(s.f1_n_undefined.max())
    ref_txt = ""
    if WRN.job_id in s.index:
        ref_txt = (f" ({int(s.loc[WRN.job_id, 'kappa_n_undefined'])} for $\\kappa$ and "
                   f"{int(s.loc[WRN.job_id, 'precision_n_undefined'])} for precision in the case of Wide ResNet 101-2 with PMix)")
    inline["undefined_folds"] = (
        "folds in which a metric is undefined are excluded from $\\mu$ and $\\sigma$ (pandas \\texttt{skipna}); "
        f"across all {len(s)} evaluated configurations this concerned at most {nk} of the 12 folds for $\\kappa$, "
        f"{npr} for precision and {nf} for F1{ref_txt}, and the number of folds behind every mean is given in the released summary file")

    # ---------------- top-model numbers (abstract, Section 4.3)
    if have(WRN):
        inline["kappa_wrn_pmix"] = _pm(R, WRN)
    if have(TDEJ, RISECJ):
        kt, kr = _pm(R, TDEJ), _pm(R, RISECJ)
        inline["kappa_tde_risec_phrase"] = f"{kt} for TDE and RISEC" if kt == kr else f"{kt} for TDE and {kr} for RISEC"
    if have(R50, MNAS):
        a, b = _pm(R, R50), _pm(R, MNAS)
        inline["lighter_phrase"] = (f"reach the same Cohen's $\\kappa$ of {a}" if a == b else
                                    f"reach Cohen's $\\kappa$ of {a} and {b}, respectively,")
    if have(WRN, TDEJ, RISECJ):
        sw, st, sr = R.s(WRN), R.s(TDEJ), R.s(RISECJ)

        def two(m):
            vt, vr = L.pm(st[f"{m}_mean"], st[f"{m}_sd"]), L.pm(sr[f"{m}_mean"], sr[f"{m}_sd"])
            return vt if vt == vr else f"{vt} (TDE) and {vr} (RISEC)"
        inline["f1_prec_parenthesis"] = (f"(F1 {two('f1')} versus {L.pm(sw.f1_mean, sw.f1_sd)}; "
                                         f"precision {two('precision')} versus {L.pm(sw.precision_mean, sw.precision_sd)})")

        def sds(m):
            a = f"{st[f'{m}_sd']:.3f}" if abs(st[f'{m}_sd'] - sr[f'{m}_sd']) < 5e-4 else f"{st[f'{m}_sd']:.3f}/{sr[f'{m}_sd']:.3f}"
            return f"${sw[f'{m}_sd']:.3f}$ versus ${a}$"
        lower = lambda m: sw[f"{m}_sd"] < min(st[f"{m}_sd"], sr[f"{m}_sd"])
        higher = lambda m: sw[f"{m}_sd"] > max(st[f"{m}_sd"], sr[f"{m}_sd"])
        k_word = "lower" if lower("kappa") else ("higher" if higher("kappa") else "neither lower nor higher")
        fp_word = ("higher" if higher("f1") and higher("precision") else
                   "lower" if lower("f1") and lower("precision") else "mixed")
        inline["sd_sentence"] = (
            f"\\blue{{The fold-wise $\\sigma$ of $\\kappa$ is {k_word} for this model than for TDE and RISEC "
            f"({sds('kappa')}), and for F1 and precision it is {fp_word} ({sds('f1')} and {sds('precision')}), "
            "so the standard deviations do not single out one family as more consistent.}")

        # consistency checks
        all_cfg = [Job.from_id(j) for j in s.index]
        complete = [j for j in all_cfg if R.complete(j) and j.oversample
                    and j.variant in ("GAF", "MTF", "RP", "PMix", "RAW")]
        best = max(complete, key=lambda j: np.nan_to_num(R.s(j).kappa_mean, nan=-9))
        checks.append(dict(claim="Wide ResNet 101-2 + PMix has the highest fold-averaged kappa of all evaluated "
                                 "configurations (abstract, highlights, Sec. 4.3, conclusions)",
                           ok=best.job_id == WRN.job_id or np.isclose(R.s(best).kappa_mean, sw.kappa_mean),
                           detail=f"best = {best.job_id} ({R.s(best).kappa_mean:.3f}); WRN+PMix {sw.kappa_mean:.3f}; "
                                  f"{len(complete)} complete configurations compared"))
        for m in ("f1", "precision"):
            checks.append(dict(claim=f"TDE and RISEC have a higher fold-averaged {m} than Wide ResNet 101-2 + PMix "
                                     "(abstract, highlights, Sec. 4.3, conclusions)",
                               ok=bool(st[f"{m}_mean"] > sw[f"{m}_mean"] and sr[f"{m}_mean"] > sw[f"{m}_mean"]),
                               detail=f"TDE {st[f'{m}_mean']:.3f}, RISEC {sr[f'{m}_mean']:.3f}, WRN+PMix {sw[f'{m}_mean']:.3f}"))
        top = [j for j in TOP12 if R.complete(j)]
        for m in ("f1", "precision"):
            best_m = max(top, key=lambda j: np.nan_to_num(R.s(j)[f"{m}_mean"], nan=-9))
            checks.append(dict(claim=f"TDE and RISEC achieve the highest {m} of the top-12 table (Sec. 4.3)",
                               ok=best_m.job_id in (TDEJ.job_id, RISECJ.job_id),
                               detail=f"highest = {best_m.job_id} ({R.s(best_m)[f'{m}_mean']:.3f})"))
    if have(WRN, R50, MNAS):
        sw = R.s(WRN)
        below = all(R.s(j).kappa_mean <= sw.kappa_mean for j in (R50, MNAS))
        checks.append(dict(claim="ResNet 50 + PMix and MNASNet 1.0 + PMix are below Wide ResNet 101-2 + PMix in kappa, "
                                 "with overlapping SDs (Sec. 4.3, conclusions)",
                           ok=below, detail=f"R50 {R.s(R50).kappa_mean:.3f}, MNAS {R.s(MNAS).kappa_mean:.3f}, WRN {sw.kappa_mean:.3f}"))
    # Non-CV section claim
    aeon_jobs = [A(m) for m in AEON_MODELS if R.complete(A(m))]
    if len(aeon_jobs) == len(AEON_MODELS):
        for m in ("kappa", "f1", "precision"):
            mx = max(R.s(j)[f"{m}_mean"] for j in aeon_jobs)
            ok = all(np.isclose(R.s(j)[f"{m}_mean"], mx) or R.s(j)[f"{m}_mean"] >= mx for j in (TDEJ, RISECJ))
            checks.append(dict(claim=f"RISEC and TDE surpass the other 1D models in {m} (Sec. 4.2)", ok=bool(ok),
                               detail=f"max over 1D = {mx:.3f}; TDE {R.s(TDEJ)[f'{m}_mean']:.3f}, RISEC {R.s(RISECJ)[f'{m}_mean']:.3f}"))
    # PMix 'most often among the top' (conclusions)
    fam_jobs = [j for j in FAMILIES if j.is_vision]
    if all(R.complete(j) for j in fam_jobs):
        winners = []
        for mdl in sorted(VISION_MODELS):
            ks = {p: R.s(V(mdl, p)).kappa_mean for p in ("GAF", "MTF", "RP", "PMix")}
            mx = max(np.nan_to_num(v, nan=-9) for v in ks.values())
            winners += [p for p, v in ks.items() if np.isclose(np.nan_to_num(v, nan=-9), mx)]
        cnt = pd.Series(winners).value_counts()
        checks.append(dict(claim="PMix is most often the best projection (fold-wise kappa) across the 71 backbones (conclusions)",
                           ok=cnt.idxmax() == "PMix", detail="ties counted for every winner: " + cnt.to_dict().__repr__()))
        values["projection_wins"] = cnt.to_dict()

    # ---------------- identical (mu, sigma) pairs paragraph (Sec. 4.3)
    vis = [Job.from_id(j) for j in s.index if Job.from_id(j).is_vision and Job.from_id(j).oversample
           and Job.from_id(j).variant in ("GAF", "MTF", "RP", "PMix") and R.complete(Job.from_id(j))]
    groups = {}
    for j in vis:
        key = (round(R.s(j).kappa_mean, 3), round(R.s(j).kappa_sd, 3))
        groups.setdefault(key, []).append(j)
    big = sorted([(k, g) for k, g in groups.items() if len(g) >= 3], key=lambda kg: -len(kg[1]))[:2]
    if big:
        parts = []
        for (mu, sd), g in big:
            names = [f"{VISION_MODELS[j.model].display} ({j.variant})" for j in sorted(g)]
            shown = names if len(names) <= 10 else names[:10] + [f"{len(names) - 10} further configurations"]
            parts.append(f"${mu:.3f}\\pm{sd:.3f}$ for {len(g)} configurations ({_list(shown)})")
        inline["identical_pairs_paragraph"] = (
            "\\blue{Several architecturally unrelated configurations report exactly the same fold-wise "
            f"$(\\mu,\\sigma)$ pair for Cohen's $\\kappa$: {' and '.join(parts)}. "
            "Identical summary statistics are compatible with, but do not prove, identical subject-level error "
            "patterns: different models could err on different subjects and still produce the same $(\\mu,\\sigma)$, "
            "because fold-wise $\\kappa$ takes only a few discrete values. We therefore draw no inference from these "
            "coincidences; the subject$\\times$model error matrix is examined directly in Section~\\ref{sec:failure}.}")
    elif vis:
        inline["identical_pairs_paragraph"] = (
            "\\blue{Because fold-wise $\\kappa$ takes only a few discrete values, different models can produce the "
            "same $(\\mu,\\sigma)$ without making the same subject-level errors; we therefore draw no inference "
            "from summary statistics about which subjects drive the errors, and examine the subject$\\times$model "
            "error matrix directly in Section~\\ref{sec:failure}.}")

    # ---------------- pooled analysis draft (Sec. 4.4)
    if pooled is not None:
        p = pooled[WRN.job_id]
        n_bad = int(R.truth.y_true.eq(0).sum())
        n_good = int(R.truth.y_true.eq(1).sum())
        sent = [f"Pooled over the {len(R.truth)} out-of-fold predictions, Wide ResNet 101-2 with PMix reached "
                f"$\\kappa={p['kappa']['est']:.3f}$ [{p['kappa']['lo']:.2f}, {p['kappa']['hi']:.2f}], a sensitivity of "
                f"{p['sensitivity']['est']:.3f} and a specificity of {p['specificity']['est']:.3f}."]
        excl = [(cid, m, d[m]) for cid, d in paired.items() for m in ("kappa", "f1", "precision", "bacc") if d[m]["excludes_zero"]]
        lab = {"kappa": "$\\Delta\\kappa$", "f1": "$\\Delta$F1", "precision": "$\\Delta$precision", "bacc": "$\\Delta$balanced accuracy"}
        if not excl:
            sent.append("None of the paired differences in Table~\\ref{tab:paired} has a 95\\% interval that excludes zero.")
        else:
            sent.append("The paired differences whose 95\\% interval excludes zero are "
                        + _list([f"{lab[m]} versus {nice(Job.from_id(c))} ({_ci_text(x)})" for c, m, x in excl])
                        + "; all other intervals include zero.")
        frag = []
        for cj in (TDEJ, RISECJ):
            d = paired[cj.job_id]
            frag.append(f"{nice(cj)}: $\\Delta$F1 {_ci_text(d['f1'])}, $\\Delta$precision {_ci_text(d['precision'])}")
        both_neg = all(paired[c.job_id][m]["est"] < 0 for c in (TDEJ, RISECJ) for m in ("f1", "precision"))
        both_sig = all(paired[c.job_id][m]["hi"] < 0 for c in (TDEJ, RISECJ) for m in ("f1", "precision"))
        if both_sig:
            verdict = "so the F1 and precision advantage of TDE and RISEC is supported by the pooled analysis"
        elif both_neg:
            verdict = ("so the higher F1 and precision of TDE and RISEC are consistent in direction but not supported "
                       "by intervals that exclude zero")
        else:
            verdict = ("so the pooled analysis does not reproduce a consistent F1 and precision advantage of TDE and "
                       "RISEC over the reference model")
        sent.append(f"Relative to TDE and RISEC (Wide ResNet 101-2 with PMix minus comparator; {'; '.join(frag)}), {verdict}.")
        cnt = [f"{nice(j)} {pooled[j.job_id]['counts']['FP']} and {pooled[j.job_id]['counts']['FN']}" for j in PRINCIPAL]
        sent.append(f"In absolute numbers, among the {n_bad} low-quality and {n_good} high-quality recordings the "
                    f"numbers of false acceptances (FP) and false rejections (FN) were: {_list(cnt)}.")
        drafts["pooled"] = "\\blue{" + " ".join(sent) + "}"
        # conclusion sentence
        adv = [c for c in (TDEJ, RISECJ) if paired[c.job_id]["kappa"]["lo"] > 0]
        if adv:
            drafts["conclusion_pooled"] = ("the pooled out-of-fold analysis shows a $\\kappa$ advantage of Wide ResNet 101-2 "
                                           f"with PMix over {_list([nice(c) for c in adv])} whose 95\\% interval excludes zero")
        else:
            drafts["conclusion_pooled"] = ("the pooled out-of-fold analysis does not support a statistically meaningful "
                                           "advantage of PMix-based models")

    # ---------------- ablation draft (Sec. 4.5)
    if ab is not None:
        variants = {"single": "the strongest single projection", "STACK": "channel stacking",
                    "AVG": "fixed averaging", "PMix": "PMix"}
        n_best = []
        for _, r in ab.iterrows():
            ks = {k: np.nan_to_num(r[f"{k}_kappa_mean"], nan=-9) for k in variants}
            if ks["PMix"] >= max(ks.values()) - 1e-12:
                n_best.append(r.display)
        sent = [f"Learnable PMix had the highest (or tied highest) fold-wise mean $\\kappa$ of the four input strategies "
                f"for {len(n_best)} of the {len(ab)} backbones" + (f" ({_list(n_best)})." if n_best else ".")]
        for comp, word in (("STACK", "channel stacking"), ("AVG", "fixed averaging"), ("single", "the strongest single projection")):
            d = ab_pooled[ab_pooled.comparator == comp]
            pos = d[(d.dkappa_lo > 0)].display.tolist()
            neg = d[(d.dkappa_hi < 0)].display.tolist()
            txt = (f"The pooled paired difference PMix minus {word} had a 95\\% interval above zero for "
                   + (_list(pos) if pos else "none of the backbones"))
            if neg:
                txt += f" and below zero for {_list(neg)}"
            rng = f"$\\Delta\\kappa$ from ${d.dkappa.min():+.3f}$ to ${d.dkappa.max():+.3f}$"
            sent.append(txt + f" ({rng}).")
        sup = ab_pooled[(ab_pooled.comparator.isin(["STACK", "AVG"]))]
        both = [m for m in ab.display if all(sup[(sup.display == m)].dkappa_lo > 0)]
        if not both:
            sent.append("Following the decision rule stated above, our data do not support the claim that learnable "
                        "fusion adds value over a fixed combination of the four projections.")
            drafts["conclusion_fusion"] = ("The fusion ablation did not show an advantage of the learnable $1\\times1$ "
                                           "fusion over channel stacking or fixed equal-weight averaging whose 95\\% "
                                           "interval excludes zero, so PMix should be regarded as one reasonable way of "
                                           "combining the projections rather than as a source of the performance.")
        else:
            sent.append(f"Following the decision rule stated above, learnable fusion improved on both fixed alternatives "
                        f"with intervals excluding zero only for {_list(both)}; for the remaining backbones the claim is not supported.")
            drafts["conclusion_fusion"] = (f"In the fusion ablation, learnable fusion improved on both channel stacking and "
                                           f"fixed averaging with 95\\% intervals excluding zero only for {_list(both)}, "
                                           "so its benefit is backbone-dependent and not general.")
        drafts["ablation"] = "\\blue{" + " ".join(sent) + "}"

    # ---------------- failure-mode draft (Sec. 4.6)
    if se is not None:
        tot_by_subj = {}
        for _, r in se.iterrows():
            tot_by_subj[r.subject] = sum(r[f"{j.job_id}_FP"] + r[f"{j.job_id}_FN"] for j in PRINCIPAL)
        total = sum(tot_by_subj.values())
        ranked = sorted(tot_by_subj.items(), key=lambda kv: -kv[1])
        clean = [s_ for s_, v in tot_by_subj.items() if v == 0]
        sent = []
        if total == 0:
            sent.append("None of the six comparators made an out-of-fold error.")
        else:
            top = [kv for kv in ranked if kv[1] > 0][:3]
            share = sum(v for _, v in top) / total
            sent.append(f"Across the six comparators there were {total} out-of-fold errors (summed over models); "
                        f"{_list([f'{s_} ({v})' for s_, v in top])} account for {100 * share:.0f}\\% of them, and "
                        f"{len(clean)} of the 12 subjects were classified without error by all six models.")
            cw = ce[["Walking FP", "Walking FN"]].to_numpy().sum()
            cs = ce[["Static FP", "Static FN"]].to_numpy().sum()
            n_walk = int((R.truth.condition == "walking").sum())
            sent.append(f"{cw} of the {cw + cs} errors ({100 * cw / (cw + cs):.0f}\\%) occurred in walking recordings, which "
                        f"make up {100 * n_walk / len(R.truth):.0f}\\% of the data; false acceptances numbered "
                        f"{int(ce[['Static FP', 'Walking FP']].to_numpy().sum())} and false rejections "
                        f"{int(ce[['Static FN', 'Walking FN']].to_numpy().sum())}.")
            # confidence of vision models on their errors
            vis_err = pd.concat([R.oof_of(j) for j in PRINCIPAL if j.is_vision])
            err = vis_err[vis_err.y_true != vis_err.y_pred]
            ok = vis_err[vis_err.y_true == vis_err.y_pred]
            if len(err):
                sent.append(f"For the vision models, the median distance of the predicted probability of high quality "
                            f"from 0.5 was {np.median(np.abs(err.p_good - 0.5)):.2f} for misclassified recordings and "
                            f"{np.median(np.abs(ok.p_good - 0.5)):.2f} for correctly classified ones.")
            sent.append("\\tbdl{From Figure~\\ref{fig:failure_cases}: state whether the misclassified recordings look "
                        "borderline or severely corrupted.}")
        drafts["failure"] = "\\blue{" + " ".join(sent) + "}"

    # ---------------- oversampling draft (Sec. 4.7)
    if ov is not None:
        def rng_(k):
            v = ov[f"delta_{k}"]
            return f"from ${v.min():+.3f}$ to ${v.max():+.3f}$" if len(v) > 1 else f"${v.iloc[0]:+.3f}$"
        sig = []
        for k in ("kappa", "f1", "precision", "sensitivity", "specificity"):
            hit = ov[(ov[f"delta_{k}_lo"] > 0) | (ov[f"delta_{k}_hi"] < 0)].display.tolist()
            if hit:
                sig.append(f"{k} for {_list(hit)}")
        sent = [f"Without oversampling (minus with), the pooled F1 changed by {rng_('f1')}, precision by {rng_('precision')}, "
                f"sensitivity by {rng_('sensitivity')}, specificity by {rng_('specificity')} and $\\kappa$ by {rng_('kappa')} "
                "across the three models."]
        sent.append("Paired 95\\% intervals excluded zero only for " + _list(sig) + "." if sig else
                    "None of these paired differences has a 95\\% interval that excludes zero, so on this dataset "
                    "random oversampling has no detectable effect on F1, precision or recall.")
        drafts["oversampling"] = "\\blue{" + " ".join(sent) + "}"

    # ---------------- benchmark sentence (Sec. 4.8)
    if bdf is not None:
        b = bdf.sort_values("total_ms")
        f_, s_ = b.iloc[0], b.iloc[-1]
        drafts["resources"] = (f"\\blue{{Under this protocol the end-to-end latency per recording ranged from "
                               f"{f_.total_ms:.2f}~ms ({f_.display}) to {s_.total_ms:.2f}~ms ({s_.display}) "
                               f"(Figure~\\ref{{fig:latency_common}}); for the vision models, projection generation on the CPU took "
                               f"{b.projection_ms.dropna().min():.1f}--{b.projection_ms.dropna().max():.1f}~ms of the total.}}")

    # ---------------- appendix environment
    env = values.get("env")
    if env:
        inline["mtf_bins"] = f"n\\_bins = {env.get('pyts_mtf_default_n_bins')} (default of the installed PyTS {env.get('pyts')})"
        gpu = env.get("gpu") or "no GPU"
        inline["hardware"] = (f"{gpu}; CPU {env.get('cpu')} ({env.get('cpu_logical_cores')} logical cores); "
                              f"RAM {env.get('ram_gb')}~GB; OS {env.get('os')}").replace("_", "\\_")
        inline["software"] = ", ".join(f"{k} {env.get(k)}" for k in
                                       ("PyTorch", "torchvision", "pyts", "aeon", "imbalanced-learn", "Optuna", "scikit-learn")
                                       ) + f" (Python {env.get('python')}, CUDA {env.get('cuda_runtime')})"


# ======================================================================
def write_report(R, values, path):
    L_ = []
    L_.append("# Revision results report\n")
    L_.append(f"Results folder: `{R.results_dir}`  \nmaster seed: {R.seed}  \nbootstrap resamples: {R.n_boot}\n")
    meta = R.meta
    cfgs = meta[["n_trials_cfg", "max_epochs_cfg", "es_loss", "pretrained"]].drop_duplicates()
    L_.append("Run settings found in the fold logs:\n\n" + md(cfgs, index=False) + "\n")
    if (meta.n_trials_cfg.dropna() < 50).any() or (meta.max_epochs_cfg.dropna() < 5000).any() or (meta.pretrained == False).any():
        L_.append("**WARNING: some units were produced with reduced settings (smoke test?). Do not use them in the paper.**\n")
    L_.append("## Completeness\n")
    comp = pd.Series(R.n_folds_of).sort_index()
    L_.append(f"{(comp >= len(R.subjects)).sum()} of {len(comp)} jobs complete (all {len(R.subjects)} folds).\n")
    inc = comp[comp < len(R.subjects)]
    if len(inc):
        L_.append("Incomplete: " + ", ".join(f"{k} ({v})" for k, v in inc.items()) + "\n")
    L_.append("## Consistency checks of claims in the manuscript\n")
    for c in values.get("checks", []):
        L_.append(f"- **{'PASS' if c['ok'] else 'FAIL'}** {c['claim']}  \n  {c['detail']}")
    if not values.get("checks"):
        L_.append("(not enough completed jobs to check the claims)")
    L_.append("\nA FAIL means the sentence cited in parentheses must be rewritten; the filler does not change it.\n")
    L_.append("## Fold-wise summaries (mean ± SD over defined folds; n undefined)\n")
    s = R.summary.copy()
    s.insert(0, "config", [Job.from_id(j).display() for j in s.index])
    s = s.sort_values("kappa_mean", ascending=False)
    cols = ["config", "n_folds", "kappa_mean", "kappa_sd", "kappa_n_undefined", "f1_mean", "f1_sd",
            "precision_mean", "precision_sd", "precision_n_undefined"]
    L_.append(md(s[cols].round(3), index=False))
    if "projection_wins" in values:
        L_.append(f"\nBest projection per backbone (fold-wise kappa, ties counted for each): {values['projection_wins']}\n")
    L_.append("\n## Selected learning rates (per job, over folds)\n")
    lr = R.meta.dropna(subset=["lr"]).groupby("job_id").lr.agg(["median", "min", "max", "count"])
    L_.append(md(lr, floatfmt=".2e"))
    L_.append("\n## Text drafts\n")
    for k, v in values["drafts"].items():
        L_.append(f"**{k}**\n\n```latex\n{v}\n```\n")
    for n in values["notes"]:
        L_.append(f"- NOTE: {n}")
    with open(path, "w") as f:
        f.write("\n".join(L_) + "\n")
    print("report:", path)
