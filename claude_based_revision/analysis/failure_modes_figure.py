"""Draw Figure 'failure_cases' from the out-of-fold predictions (also done by `python -m ppgrev analyze`).

Usage (from the repository root):
    python revision/analysis/failure_modes_figure.py --results-dir revision_results \
        --data-root ignore/datasets/butppg --out revision_results/analysis/figures
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="revision_results")
    ap.add_argument("--data-root", default="ignore/datasets/butppg")
    ap.add_argument("--out", default=None)
    ap.add_argument("--per-type", type=int, default=2, help="cases per error type (default 2)")
    a = ap.parse_args()
    from ppgrev.analyze import Results
    from ppgrev import figures
    out = a.out or os.path.join(a.results_dir, "analysis", "figures")
    os.makedirs(out, exist_ok=True)
    p = figures.failure_cases(Results(a.results_dir, n_boot=10), a.data_root, out, n_each=a.per_type)
    print("written:", p)
