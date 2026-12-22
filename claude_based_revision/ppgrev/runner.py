"""Nested-LOSO runner: (job x outer fold) units, resumable and parallel-safe.

Each unit writes  <results>/runs/<job_id>/fold_XX.json  containing the subject
assignment, seeds, every Optuna trial, the selected learning rate, the final fit
and the out-of-fold predictions of the held-out subject's four recordings.
A unit whose JSON exists is skipped, so an interrupted run resumes where it
stopped.  Several processes (e.g. one per GPU) can share the same results folder:
units are claimed with an atomic lock file.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import sys
import time
import traceback
from typing import List

import numpy as np

from . import data as D
from .config import Job, RunConfig
from .splits import plan_fold


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _atomic_write_json(path, obj):
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class UnitLock:
    def __init__(self, path):
        self.path = path
        self.fd = None

    def __enter__(self):
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(self.fd, f"{socket.gethostname()} pid={os.getpid()} {time.ctime()}\n".encode())
            return True
        except FileExistsError:
            return False

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass
        return False


def fold_path(cfg: RunConfig, job: Job, fold: int):
    return os.path.join(cfg.runs_dir, job.job_id, f"fold_{fold:02d}.json")


def _versions():
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "torch", "torchvision", "pyts", "aeon", "optuna", "imblearn", "sklearn"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


class _VisionData:
    """Projected + resized inputs of all 48 recordings for one (variant, size), on device."""

    def __init__(self, ds, cfg):
        self.ds, self.cfg = ds, cfg
        self.key, self.X = None, None
        self.cache_dir = os.path.join(cfg.results_dir, "cache")

    def get(self, variant, size):
        import torch
        from .projections import project_all, resize, base_kind
        key = (base_kind(variant), size)
        if key != self.key:
            self.X = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            P = project_all(self.ds.X, variant, self.cache_dir)
            self.X = resize(P, size).to(self.cfg.device)
            self.key = key
        return self.X


def run_unit(job: Job, fold: int, ds, cfg: RunConfig, vdata: _VisionData):
    from .config import VISION_MODELS
    plan = plan_fold(ds.subjects, fold, cfg.seed)
    idx = lambda subs: ds.indices_of(subs)
    test_idx = idx([plan.test_subject])
    rec = dict(job_id=job.job_id, model=job.model, variant=job.variant, oversample=job.oversample,
               fold=fold, plan=plan.to_dict(), master_seed=cfg.seed, n_trials=cfg.n_trials,
               max_epochs=cfg.max_epochs, es_loss=cfg.es_loss, pretrained=cfg.pretrained,
               versions=_versions(), started=time.ctime())
    t0 = time.time()
    if job.is_vision:
        import torch
        from .train import fit, lr_search, predict
        spec = VISION_MODELS[job.model]
        X = vdata.get(job.variant, spec.size)
        y = torch.as_tensor(ds.y, device=cfg.device)
        log(f"   LR search: train {plan.lr_train} valid {plan.lr_valid}")
        lr, lr_value, trials = lr_search(job.model, job.variant, X, y, plan, idx(plan.lr_train),
                                         idx(plan.lr_valid), cfg, cfg.seed, oversample=job.oversample,
                                         log=log)
        log(f"   selected lr={lr:.4e} (valid acc {lr_value:.3f}); final fit: train {plan.fit_train} valid {plan.fit_valid}")
        res = fit(job.model, job.variant, X, y, idx(plan.fit_train), idx(plan.fit_valid), lr,
                  plan.seed_fit, cfg, oversample=job.oversample)
        pred, p_good = predict(job.model, job.variant, res.best_state, X, test_idx, cfg)
        rec.update(lr=lr, lr_search_best_valid_acc=lr_value, trials=trials,
                   final_fit=dict(best_valid_acc=res.best_valid_acc, best_epoch=res.best_epoch,
                                  epochs_run=res.epochs_run, stopped_early=res.stopped_early,
                                  seconds=res.seconds))
        del res
    else:
        from . import aeon_models
        from .splits import training_order
        train_idx = idx(plan.fit_train)
        order = training_order(train_idx, ds.y, job.oversample, plan.seed_fit)
        seed = plan.seed_aeon if cfg.aeon_seed else None
        _, pred, p_good = aeon_models.fit_predict(job.model, ds.X[order], ds.y[order], ds.X[test_idx], seed)
        rec.update(lr=None, trials=[], final_fit=dict(n_train=len(order), random_state=seed))
    t = ds.table.iloc[test_idx]
    rec["predictions"] = [dict(record_id=r.record_id, subject=r.subject, condition=r.condition,
                               y_true=int(r.label), y_pred=int(pp), p_good=float(pg))
                          for r, pp, pg in zip(t.itertuples(), pred, p_good)]
    rec["seconds"] = time.time() - t0
    rec["finished"] = time.ctime()
    return rec


def run_jobs(jobs: List[Job], cfg: RunConfig, stop_on_error=False):
    os.makedirs(cfg.runs_dir, exist_ok=True)
    if cfg.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if any(j.is_vision for j in jobs):
        import torch
        if cfg.device.startswith("cuda") and not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available; pass --device cpu (slow) or fix the GPU setup.")
        if cfg.deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True, warn_only=True)
    ds = D.load_butppg(cfg.data_root, cfg.reader)
    folds = cfg.folds if cfg.folds is not None else list(range(len(ds.subjects)))
    vdata = _VisionData(ds, cfg)
    n_done = n_new = n_err = 0
    for ji, job in enumerate(jobs):
        jdir = os.path.join(cfg.runs_dir, job.job_id)
        os.makedirs(jdir, exist_ok=True)
        for fold in folds:
            out = fold_path(cfg, job, fold)
            if os.path.exists(out):
                n_done += 1
                continue
            with UnitLock(out + ".lock") as acquired:
                if not acquired:
                    log(f"[{ji + 1}/{len(jobs)}] {job.job_id} fold {fold}: claimed by another process, skipping")
                    continue
                log(f"[{ji + 1}/{len(jobs)}] {job.job_id} fold {fold} ...")
                try:
                    rec = run_unit(job, fold, ds, cfg, vdata)
                    _atomic_write_json(out, rec)
                    n_new += 1
                    stale = os.path.join(jdir, f"fold_{fold:02d}.error.txt")
                    if os.path.exists(stale):
                        os.remove(stale)
                    acc = np.mean([p["y_true"] == p["y_pred"] for p in rec["predictions"]])
                    log(f"   done in {rec['seconds']:.0f}s, test accuracy {acc:.2f}")
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    n_err += 1
                    err = os.path.join(jdir, f"fold_{fold:02d}.error.txt")
                    with open(err, "w") as f:
                        f.write(traceback.format_exc())
                    log(f"   ERROR ({type(e).__name__}: {e}); traceback in {err}")
                    if stop_on_error:
                        raise
    log(f"finished: {n_new} new units, {n_done} already present, {n_err} errors")
    return n_err
