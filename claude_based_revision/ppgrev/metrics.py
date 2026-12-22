"""Fold-wise and pooled metrics, subject-cluster bootstrap.

Positive class = 1 = high quality ("good").  Confusion-matrix orientation as in
the manuscript: FP = low-quality recording accepted (false acceptance), FN =
high-quality recording rejected (false rejection).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

POOLED_METRICS = ["kappa", "sensitivity", "specificity", "precision", "f1", "bacc", "far", "frr", "accuracy"]


# ---------------------------------------------------------------- fold-wise
def foldwise(y_true, y_pred):
    """Exactly the original MetricMeasurer (sklearn, zero_division=nan)."""
    import sklearn.metrics as M
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = M.cohen_kappa_score(y_true, y_pred)
        return dict(
            accuracy=M.accuracy_score(y_true, y_pred),
            kappa=float(k) if k is not None else np.nan,
            f1=M.f1_score(y_true, y_pred, zero_division=np.nan),
            precision=M.precision_score(y_true, y_pred, zero_division=np.nan),
            recall=M.recall_score(y_true, y_pred, zero_division=np.nan),
        )


def summarize_folds(df: pd.DataFrame, cols=("kappa", "f1", "precision", "recall", "accuracy")):
    """mean and sample SD (ddof=1) over folds where the metric is defined; NaN folds counted."""
    out = {}
    for c in cols:
        v = df[c].astype(float)
        out[f"{c}_mean"] = v.mean(skipna=True)
        out[f"{c}_sd"] = v.std(ddof=1, skipna=True)
        out[f"{c}_n_undefined"] = int(v.isna().sum())
    return out


# ---------------------------------------------------------------- pooled (vectorised)
def confusion_counts(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    return np.array([tp, fn, fp, tn], dtype=float)


def metrics_from_counts(C):
    """C: (..., 4) array of [TP, FN, FP, TN] -> dict of arrays (NaN where undefined)."""
    C = np.asarray(C, dtype=float)
    tp, fn, fp, tn = (C[..., i] for i in range(4))
    n = tp + fn + fp + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        po = (tp + tn) / n
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
        kappa = np.where(np.isclose(pe, 1.0), np.nan, (po - pe) / (1 - pe))
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        prec = tp / (tp + fp)
        f1 = np.where((2 * tp + fp + fn) > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
        bacc = (sens + spec) / 2
    return dict(kappa=kappa, sensitivity=sens, specificity=spec, precision=prec, f1=f1, bacc=bacc,
                far=1 - spec, frr=1 - sens, accuracy=po)


def subject_counts(oof: pd.DataFrame, subjects):
    """(n_subjects, 4) confusion counts per subject for one model."""
    out = np.zeros((len(subjects), 4))
    for i, s in enumerate(subjects):
        d = oof[oof.subject == s]
        out[i] = confusion_counts(d.y_true, d.y_pred)
    return out


def bootstrap_weights(n_subjects, n_boot, seed):
    """(n_boot, n_subjects) multiplicities of a subject-cluster bootstrap."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_subjects, size=(n_boot, n_subjects))
    W = np.zeros((n_boot, n_subjects))
    np.add.at(W, (np.arange(n_boot)[:, None], draws), 1)
    return W


def pooled_with_ci(per_subject: np.ndarray, W: np.ndarray, alpha=0.05):
    point = metrics_from_counts(per_subject.sum(axis=0))
    boot = metrics_from_counts(W @ per_subject)
    res = {}
    for k in POOLED_METRICS:
        b = boot[k]
        lo, hi = (np.nanpercentile(b, [100 * alpha / 2, 100 * (1 - alpha / 2)])
                  if np.isfinite(b).any() else (np.nan, np.nan))
        res[k] = dict(est=float(point[k]), lo=float(lo), hi=float(hi), n_undefined=int(np.isnan(b).sum()))
    tp, fn, fp, tn = per_subject.sum(axis=0)
    res["counts"] = dict(TP=int(tp), FN=int(fn), FP=int(fp), TN=int(tn))
    return res


def paired_diff_ci(ps_a: np.ndarray, ps_b: np.ndarray, W: np.ndarray, alpha=0.05,
                   metrics=("kappa", "f1", "precision", "bacc", "sensitivity", "specificity")):
    pa, pb = metrics_from_counts(ps_a.sum(0)), metrics_from_counts(ps_b.sum(0))
    ba, bb = metrics_from_counts(W @ ps_a), metrics_from_counts(W @ ps_b)
    res = {}
    for k in metrics:
        d = ba[k] - bb[k]
        lo, hi = (np.nanpercentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
                  if np.isfinite(d).any() else (np.nan, np.nan))
        res[k] = dict(est=float(pa[k] - pb[k]), lo=float(lo), hi=float(hi),
                      excludes_zero=bool(np.isfinite(lo) and (lo > 0 or hi < 0)),
                      n_undefined=int(np.isnan(d).sum()))
    return res
