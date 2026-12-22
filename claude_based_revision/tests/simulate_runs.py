"""Write *simulated* fold logs for every job of a set (random predictions), only to test
`analyze` and `fill` end to end in minutes.  Never use the output for the paper.

    python revision/tests/simulate_runs.py --data-root /tmp/fake_butppg --results-dir /tmp/sim --set all
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ppgrev import data as D                       # noqa: E402
from ppgrev.config import EXPERIMENT_SETS          # noqa: E402
from ppgrev.splits import plan_fold                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True)
ap.add_argument("--results-dir", required=True)
ap.add_argument("--set", default="all")
a = ap.parse_args()
ds = D.load_butppg(a.data_root)
rng = np.random.default_rng(1)
for job in EXPERIMENT_SETS[a.set]:
    skill = rng.uniform(0.75, 0.97)
    d = os.path.join(a.results_dir, "runs", job.job_id)
    os.makedirs(d, exist_ok=True)
    for fold in range(12):
        plan = plan_fold(ds.subjects, fold, 2025)
        idx = ds.indices_of([plan.test_subject])
        preds = []
        for i in idx:
            r = ds.table.iloc[i]
            p_true = rng.beta(8 * skill, 8 * (1 - skill) + 0.5)
            p_good = p_true if r.label == 1 else 1 - p_true
            preds.append(dict(record_id=r.record_id, subject=r.subject, condition=r.condition,
                              y_true=int(r.label), y_pred=int(p_good > 0.5), p_good=float(p_good)))
        lr = float(10 ** rng.uniform(-5, -2)) if job.is_vision else None
        rec = dict(job_id=job.job_id, model=job.model, variant=job.variant, oversample=job.oversample,
                   fold=fold, plan=plan.to_dict(), master_seed=2025, n_trials=50, max_epochs=5000,
                   es_loss="original", pretrained=True, versions={}, lr=lr,
                   trials=[dict(number=0, lr=lr, state="COMPLETE", value=0.8, epochs=20)] if lr else [],
                   final_fit=dict(epochs_run=30, best_epoch=12, best_valid_acc=0.83), predictions=preds,
                   seconds=60.0)
        json.dump(rec, open(os.path.join(d, f"fold_{fold:02d}.json"), "w"))
print("simulated logs written to", a.results_dir)
