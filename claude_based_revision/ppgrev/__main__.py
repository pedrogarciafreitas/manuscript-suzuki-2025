"""Command-line interface:  python -m ppgrev <command> [options]

    check-data    verify the BUT PPG folder (48 recordings, 12 subjects, labels, conditions)
    list          show the experiment sets and how many training units they contain
    run           nested-LOSO experiments for one or more sets (resumable, multi-GPU safe)
    status        progress of the runs (and an estimate of the remaining time)
    smoke         a 5-minute end-to-end test with tiny settings in a separate folder
    benchmark     common-methodology latency/memory benchmark
    env-report    hardware and software versions for Appendix A
    analyze       all tables, figures, values and text drafts
    fill          write a copy of revised_manuscript.tex with the TBDs filled
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS (must precede CUDA init)


def _parse_folds(s):
    if s is None:
        return None
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _common(p, data=True):
    from .config import DEFAULT_DATA_ROOT, DEFAULT_RESULTS_DIR, MASTER_SEED
    if data:
        p.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="BUT PPG v1.0.0 folder (default: %(default)s)")
        p.add_argument("--reader", choices=["original", "wfdb"], default="original",
                       help="WFDB reader: verbatim copy of the repository reader (default) or wfdb.rdrecord")
    p.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="output folder (default: %(default)s)")
    p.add_argument("--seed", type=int, default=MASTER_SEED, help="master seed (default: %(default)s)")


def _cfg(a):
    from .config import RunConfig
    return RunConfig(data_root=getattr(a, "data_root", None), results_dir=a.results_dir, seed=a.seed,
                     n_trials=getattr(a, "n_trials", 50), max_epochs=getattr(a, "max_epochs", 5000),
                     device=getattr(a, "device", "cuda"), pretrained=not getattr(a, "no_pretrained", False),
                     es_loss=getattr(a, "es_loss", "original"), folds=_parse_folds(getattr(a, "folds", None)),
                     deterministic=not getattr(a, "nondeterministic", False),
                     reader=getattr(a, "reader", "original"))


def _jobs(a):
    from .config import EXPERIMENT_SETS, BENCHMARK_SETS, Job
    sets = BENCHMARK_SETS if a.cmd == "benchmark" else EXPERIMENT_SETS
    jobs = []
    if getattr(a, "jobs", None):
        jobs = [Job.from_id(j) for j in a.jobs.split(",")]
    for s in (a.set or []):
        if s not in sets:
            raise SystemExit(f"unknown set {s!r}; choose from {list(sets)}")
        jobs += [j for j in sets[s] if j not in jobs]
    if getattr(a, "only", None):
        jobs = [j for j in jobs if a.only in j.job_id]
    if not jobs:
        raise SystemExit("no job selected: use --set and/or --jobs")
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ppgrev", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check-data", help="verify the BUT PPG folder")
    _common(p)

    p = sub.add_parser("list", help="list experiment sets")

    for name in ("run", "smoke"):
        p = sub.add_parser(name, help="run nested-LOSO experiments" if name == "run" else "tiny end-to-end test")
        _common(p)
        if name == "run":
            p.add_argument("--set", action="append", help="experiment set (repeatable): principal, top12, app_lr, "
                                                          "ablation, oversampling, paper, families, all")
            p.add_argument("--jobs", help="comma-separated job ids, e.g. ResNet50__PMix__os")
            p.add_argument("--only", help="keep only jobs whose id contains this text (e.g. a model name)")
            p.add_argument("--folds", help="outer folds to run, e.g. 0-11 or 0,3,5 (default: all)")
            p.add_argument("--n-trials", type=int, default=50, help="Optuna trials per fold (default: 50)")
            p.add_argument("--max-epochs", type=int, default=5000)
            p.add_argument("--dry-run", action="store_true", help="only print what would be run")
            p.add_argument("--stop-on-error", action="store_true")
        p.add_argument("--device", default="cuda", help="cuda, cuda:1, cpu (default: cuda)")
        p.add_argument("--no-pretrained", action="store_true", help="random init (testing only)")
        p.add_argument("--es-loss", choices=["original", "mean"], default="original",
                       help="validation loss used by early stopping (see README; default: original)")
        p.add_argument("--nondeterministic", action="store_true", help="allow non-deterministic cuDNN kernels (faster)")

    p = sub.add_parser("status", help="progress of the runs")
    _common(p, data=False)
    p.add_argument("--set", action="append")

    p = sub.add_parser("benchmark", help="common-methodology runtime benchmark")
    _common(p)
    p.add_argument("--set", action="append", help="resources (Table resources) or top12 (+ the top-12 models)")
    p.add_argument("--jobs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--reps", type=int, default=500)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")

    p = sub.add_parser("_bench_one")
    _common(p)
    p.add_argument("--job", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--reps", type=int, default=500)
    p.add_argument("--no-pretrained", action="store_true")

    p = sub.add_parser("env-report", help="hardware/software versions")
    _common(p, data=False)

    p = sub.add_parser("analyze", help="tables, figures and text drafts")
    _common(p)
    p.add_argument("--out", help="output folder (default: <results-dir>/analysis)")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--no-figures", action="store_true")

    p = sub.add_parser("fill", help="fill revised_manuscript.tex")
    p.add_argument("--tex", required=True, help="path to revised_manuscript.tex")
    p.add_argument("--out", help="output .tex (default: <tex>_filled.tex next to it)")
    p.add_argument("--analysis", default=os.path.join("revision_results", "analysis"),
                   help="analysis folder (default: %(default)s)")
    p.add_argument("--framework-figure", default="framework_nested.pdf",
                   help="file name of the redrawn framework figure ('' to keep framework.png)")
    p.add_argument("--copy-figures", action="store_true", help="copy the generated PDFs next to the output .tex")

    a = ap.parse_args(argv)

    if a.cmd == "check-data":
        from . import data as D
        ds = D.load_butppg(a.data_root, a.reader)
        print(D.describe(ds))
        ok = len(ds.table) == 48 and len(ds.subjects) == 12
        print("\nOK" if ok else "\nWARNING: expected 48 recordings from 12 subjects")
        try:
            import warnings
            warnings.simplefilter("ignore")
            alt = D.load_butppg(a.data_root, "wfdb" if a.reader == "original" else "original")
            diff = float(abs(alt.X - ds.X).max())
            print(f"cross-check of the two WFDB readers over all recordings: max |difference| = {diff:.3g}")
            if diff > 1e-6:
                print("  WARNING: the repository reader and wfdb.rdrecord disagree. The original experiments used the\n"
                      "  repository reader (default here, --reader original). Inspect the signals before deciding;\n"
                      "  see README section 'Things found in the original code'.")
        except Exception as e:
            print(f"(wfdb cross-check skipped: {e})")
        return 0

    if a.cmd == "list":
        from .config import EXPERIMENT_SETS, BENCHMARK_SETS
        for k, v in EXPERIMENT_SETS.items():
            nv = sum(j.is_vision for j in v)
            print(f"{k:13s} {len(v):4d} jobs ({nv} vision, {len(v) - nv} 1D) -> {12 * len(v)} fold units")
        for k, v in BENCHMARK_SETS.items():
            print(f"benchmark/{k:9s} {len(v)} models")
        return 0

    if a.cmd == "run":
        from .runner import run_jobs
        jobs = _jobs(a)
        cfg = _cfg(a)
        print(f"{len(jobs)} jobs x {len(cfg.folds) if cfg.folds else 12} folds; results in {cfg.results_dir}")
        if a.dry_run:
            for j in jobs:
                print("  ", j.job_id)
            return 0
        return 1 if run_jobs(jobs, cfg, stop_on_error=a.stop_on_error) else 0

    if a.cmd == "smoke":
        from .config import Job, TDE, RISEC
        from .runner import run_jobs
        cfg = _cfg(a)
        cfg.results_dir = a.results_dir if a.results_dir != "revision_results" else "revision_results_smoke"
        cfg.n_trials, cfg.max_epochs, cfg.folds = 2, 3, [0, 1]
        jobs = [Job("MNASNet_1_0", "PMix"), Job("MNASNet_1_0", "STACK"), Job("MNASNet_1_0", "AVG"),
                Job("ShuffleNetV2_x0_5", "RP", False), Job(TDE, "RAW")]
        print(f"smoke test in {cfg.results_dir} (2 folds, 2 trials, 3 epochs) - numbers are meaningless")
        return 1 if run_jobs(jobs, cfg, stop_on_error=True) else 0

    if a.cmd == "status":
        import glob
        import json
        from .config import EXPERIMENT_SETS
        sets = a.set or ["paper"]
        done, secs = {}, []
        for path in glob.glob(os.path.join(a.results_dir, "runs", "*", "fold_*.json")):
            jid = path.split(os.sep)[-2]
            done[jid] = done.get(jid, 0) + 1
            try:
                secs.append((jid, json.load(open(path)).get("seconds", 0)))
            except Exception:
                pass
        for s in sets:
            jobs = EXPERIMENT_SETS[s]
            n_units = 12 * len(jobs)
            n_done = sum(min(done.get(j.job_id, 0), 12) for j in jobs)
            print(f"[{s}] {n_done}/{n_units} fold units done")
            for j in jobs:
                print(f"   {done.get(j.job_id, 0):2d}/12  {j.job_id}")
        if secs:
            import numpy as np
            v = [t for _, t in secs if t]
            print(f"\nmean time per finished unit: {np.mean(v) / 60:.1f} min (n={len(v)})")
        errs = glob.glob(os.path.join(a.results_dir, "runs", "*", "*.error.txt"))
        if errs:
            print(f"\n{len(errs)} unit(s) failed; see:\n  " + "\n  ".join(errs[:20]))
        return 0

    if a.cmd == "benchmark":
        from .benchmark import run_benchmarks
        a.set = a.set or (["resources"] if not a.jobs else [])
        run_benchmarks(_jobs(a), _cfg(a), warmup=a.warmup, reps=a.reps, overwrite=a.overwrite)
        return 0

    if a.cmd == "_bench_one":
        from .benchmark import bench_one
        bench_one(a.job, _cfg(a), a.warmup, a.reps)
        return 0

    if a.cmd == "env-report":
        from .env_report import write
        write(a.results_dir)
        return 0

    if a.cmd == "analyze":
        from .analyze import run
        data_root = a.data_root if os.path.isdir(a.data_root) else None
        run(a.results_dir, a.out, data_root=data_root, n_boot=a.n_boot, make_figures=not a.no_figures,
            reader=a.reader)
        return 0

    if a.cmd == "fill":
        from .fill import fill
        out = a.out or os.path.splitext(a.tex)[0] + "_filled.tex"
        fill(a.tex, out, a.analysis, framework_figure=a.framework_figure, copy_figures=a.copy_figures)
        return 0


if __name__ == "__main__":
    sys.exit(main())
