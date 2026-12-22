"""Common-methodology runtime benchmark (manuscript Section 3.5 'Benchmarking metrics').

Latency: wall-clock time.perf_counter from a raw 1D recording held in host memory
to the predicted class, batch size 1, BENCH_WARMUP warm-up iterations followed by
BENCH_REPS timed repetitions; for GPU pipelines torch.cuda.synchronize() is called
before the timer starts and before every intermediate/final reading, so the
components are
    projection   : PyTS projections + float32 cast + bilinear resize, on the CPU
    H2D copy     : host-to-device transfer of the input tensor
    GPU forward  : model forward pass
    total        : start -> predicted label available on the host
The 1D classifiers are timed from the raw array to the predicted label on the CPU.

Memory: serialised model size (torch.save(state_dict) / pickle for Aeon), peak
resident set size of the benchmarking process (a fresh process per model), peak
GPU memory allocated by PyTorch, and the input/projection tensor sizes.

Prediction quality does not depend on these numbers, so the vision models are timed
with their architecture as trained (pretrained backbone + adapters) without
re-training; the 1D models are fitted once on the training subjects of outer fold 0.
"""
from __future__ import annotations

import io
import json
import os
import pickle
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from .config import BENCH_REPS, BENCH_WARMUP, VISION_MODELS, Job, RunConfig


def _rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return float("nan")


def _peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def _summ(a):
    a = np.asarray(a, dtype=float)
    return dict(median=float(np.median(a)), q1=float(np.percentile(a, 25)),
                q3=float(np.percentile(a, 75)), mean=float(a.mean()), n=int(a.size))


def bench_vision(job: Job, cfg: RunConfig, ds, warmup, reps):
    import torch
    from .models import build_model, count_trainable
    from .projections import project_one, n_channels
    from torchvision import transforms
    spec = VISION_MODELS[job.model]
    dev = torch.device(cfg.device)
    cuda = dev.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    model = build_model(job.model, job.variant, pretrained=cfg.pretrained).to(dev).eval()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    storage = buf.tell()
    resize = transforms.Resize((spec.size, spec.size), antialias=True)
    rng = np.random.default_rng(cfg.seed)

    def once(sig, record):
        sync()
        t0 = time.perf_counter()
        P = project_one(sig, job.variant)                      # CPU, PyTS
        x = resize(torch.from_numpy(P)).unsqueeze(0)
        t1 = time.perf_counter()
        xd = x.to(dev, non_blocking=False)
        sync()
        t2 = time.perf_counter()
        with torch.no_grad():
            out = model(xd)
        sync()
        t3 = time.perf_counter()
        _ = int(out.argmax(dim=1).item())
        t4 = time.perf_counter()
        if record is not None:
            record["projection"].append((t1 - t0) * 1e3)
            record["h2d"].append((t2 - t1) * 1e3)
            record["forward"].append((t3 - t2) * 1e3)
            record["total"].append((t4 - t0) * 1e3)
        return P, x

    rss_before = _rss_mb()
    for _ in range(warmup):
        once(ds.X[rng.integers(len(ds.X))], None)
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)
    rec = {"projection": [], "h2d": [], "forward": [], "total": []}
    for _ in range(reps):
        P, x = once(ds.X[rng.integers(len(ds.X))], rec)
    out = dict(
        storage_mb=storage / 1e6,
        trainable_params=count_trainable(model),
        peak_rss_mb=_peak_rss_mb(), rss_after_load_mb=rss_before,
        peak_gpu_alloc_mb=(torch.cuda.max_memory_allocated(dev) / 2 ** 20) if cuda else None,
        peak_gpu_reserved_mb=(torch.cuda.max_memory_reserved(dev) / 2 ** 20) if cuda else None,
        projection_tensor_bytes=int(P.nbytes), input_tensor_bytes=int(x.element_size() * x.nelement()),
        input_size=spec.size, n_channels=n_channels(job.variant),
        torch_threads=torch.get_num_threads(), device=str(dev),
        device_name=torch.cuda.get_device_name(dev) if cuda else platform.processor(),
    )
    out.update({k: _summ(v) for k, v in rec.items()})
    return out


def bench_aeon(job: Job, cfg: RunConfig, ds, warmup, reps):
    from . import aeon_models
    from .splits import plan_fold, training_order
    plan = plan_fold(ds.subjects, 0, cfg.seed)
    tr = ds.indices_of(plan.fit_train)
    order = training_order(tr, ds.y, True, plan.seed_fit)
    model, _, _ = aeon_models.fit_predict(job.model, ds.X[order], ds.y[order], ds.X[:1],
                                          plan.seed_aeon if cfg.aeon_seed else None)
    storage = len(pickle.dumps(model))
    rng = np.random.default_rng(cfg.seed)
    rec = {"total": []}
    rss_before = _rss_mb()
    for i in range(warmup + reps):
        x = ds.X[rng.integers(len(ds.X))][None, :]
        t0 = time.perf_counter()
        _ = int(np.asarray(model.predict(x))[0])
        t1 = time.perf_counter()
        if i >= warmup:
            rec["total"].append((t1 - t0) * 1e3)
    try:
        from pympler import asizeof
        asz = asizeof.asizeof(model) / 1e6
    except Exception:
        asz = None
    return dict(storage_mb=storage / 1e6, pympler_asizeof_mb=asz, peak_rss_mb=_peak_rss_mb(),
                rss_after_load_mb=rss_before, peak_gpu_alloc_mb=None, input_tensor_bytes=int(ds.X[0].nbytes),
                device="cpu", device_name=platform.processor(), total=_summ(rec["total"]))


def bench_one(job_id: str, cfg: RunConfig, warmup: int, reps: int):
    from . import data as D
    job = Job.from_id(job_id)
    ds = D.load_butppg(cfg.data_root, cfg.reader)
    t0 = time.time()
    res = bench_vision(job, cfg, ds, warmup, reps) if job.is_vision else bench_aeon(job, cfg, ds, warmup, reps)
    res.update(job_id=job_id, warmup=warmup, reps=reps, seconds=time.time() - t0, date=time.ctime())
    out_dir = os.path.join(cfg.results_dir, "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{job_id}.json"), "w") as f:
        json.dump(res, f, indent=1)
    tot = res["total"]["median"]
    print(f"{job_id}: total median {tot:.2f} ms, storage {res['storage_mb']:.2f} MB, peak RSS {res['peak_rss_mb']:.0f} MB",
          flush=True)


def run_benchmarks(jobs, cfg: RunConfig, warmup=BENCH_WARMUP, reps=BENCH_REPS, overwrite=False):
    """One fresh Python process per model, so that peak RSS is per model."""
    out_dir = os.path.join(cfg.results_dir, "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    for job in jobs:
        path = os.path.join(out_dir, f"{job.job_id}.json")
        if os.path.exists(path) and not overwrite:
            print(f"{job.job_id}: already benchmarked ({path})")
            continue
        cmd = [sys.executable, "-m", "ppgrev", "_bench_one", "--job", job.job_id,
               "--data-root", cfg.data_root, "--results-dir", cfg.results_dir, "--device", cfg.device,
               "--seed", str(cfg.seed), "--warmup", str(warmup), "--reps", str(reps), "--reader", cfg.reader]
        if not cfg.pretrained:
            cmd.append("--no-pretrained")
        print("running:", " ".join(cmd), flush=True)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.pathsep + env.get("PYTHONPATH", "")
        r = subprocess.run(cmd, env=env)
        if r.returncode != 0:
            print(f"{job.job_id}: benchmark FAILED (exit {r.returncode})", flush=True)
