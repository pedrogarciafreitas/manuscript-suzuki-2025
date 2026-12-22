"""Training of the vision models, faithful to the original ComponentTrainer.

One epoch = TrainEpoch -> TestEpoch (validation loss and accuracy) -> Stopper ->
ModelSelector -> [OptunaPruner], exactly the component order of
pipelines/pytorch/_ChooseComponents.py and _TestComponents.py:

* Adam(lr) with PyTorch defaults, unweighted CrossEntropyLoss, batch size 32;
* training batches follow one oversampled+shuffled index list drawn once per fit;
* early stopping: median absolute deviation (around the median) of the last 10
  validation losses <= 0.1 (src/basic/_EarlyStopper.py + util/metrics/_stopper.py);
* model selection: the epoch with the highest validation accuracy (strictly
  greater than the previous best, i.e. the first best epoch is kept);
* Optuna pruning on the validation accuracy reported every epoch (MedianPruner).
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .config import ES_MAX_DEVIATION, ES_WINDOW, LR_HIGH, LR_LOW
from .models import build_model
from .splits import TAG_TRIAL, derive_seed, training_order


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def es_score(buffer):
    """StopperMetric(EvalMedian, EvalAbsoluteDeviations, EvalMedian)"""
    a = np.asarray(buffer, dtype=np.float64)
    return float(np.median(np.abs(a - np.median(a))))


@dataclass
class FitResult:
    best_state: dict
    best_valid_acc: float
    best_epoch: int
    epochs_run: int
    stopped_early: bool
    seconds: float
    history: list = field(default_factory=list)


def fit(model_key, variant, X, y, train_idx, valid_idx, lr, seed, cfg, oversample=True,
        trial=None, keep_history=False) -> FitResult:
    """Train one model; X is a (N, C, H, W) float32 tensor already on cfg.device."""
    import optuna
    t0 = time.time()
    seed_everything(seed)
    device = torch.device(cfg.device)
    model = build_model(model_key, variant, pretrained=cfg.pretrained).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    y_np = y.cpu().numpy() if torch.is_tensor(y) else np.asarray(y)
    y_t = torch.as_tensor(y_np, device=device)

    order = training_order(np.asarray(train_idx), y_np, oversample, seed)
    bs = cfg.batch_size
    train_batches = [torch.as_tensor(order[i:i + bs], device=device) for i in range(0, len(order), bs)]
    valid_idx = np.asarray(valid_idx)
    valid_batches = [torch.as_tensor(valid_idx[i:i + bs], device=device) for i in range(0, len(valid_idx), bs)]
    n_valid = len(valid_idx)

    buffer = []
    best_acc, best_state, best_epoch = None, None, 0
    epoch, stop = 0, False
    history = []
    while not (stop or epoch > cfg.max_epochs):          # State.max_epochs_reached(): epoch > max_epochs
        epoch += 1
        # ---- TrainEpoch
        model.train()
        for b in train_batches:
            loss = crit(model(X[b]), y_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        # ---- TestEpoch (validation)
        model.eval()
        loss_sum, hits = 0.0, 0
        with torch.no_grad():
            for b in valid_batches:
                out = model(X[b])
                l = crit(out, y_t[b]).item()
                # original LossEpoch weights every batch by len(batch) == 2 (the (X, y) tuple)
                loss_sum += l * (2 if cfg.es_loss == "original" else len(b))
                hits += int((out.argmax(dim=1) == y_t[b]).sum().item())
        v_loss = loss_sum / n_valid
        v_acc = hits / n_valid
        if not math.isfinite(v_loss):
            v_loss = float("inf")
        # ---- Stopper
        buffer.append(v_loss)
        buffer = buffer[-ES_WINDOW:]
        score = es_score(buffer) if len(buffer) == ES_WINDOW else None
        if score is not None and score <= ES_MAX_DEVIATION:
            stop = True
        # ---- ModelSelector (maximize validation accuracy, strict improvement)
        if best_acc is None or v_acc > best_acc:
            best_acc, best_epoch = v_acc, epoch
            sd = model.state_dict()
            best_state = type(sd)((k, v.detach().to("cpu", copy=True)) for k, v in sd.items())
            best_state._metadata = getattr(sd, "_metadata", None)      # needed e.g. by MNASNet's loader
        if keep_history:
            history.append((epoch, v_loss, v_acc, score))
        # ---- OptunaPruner
        if trial is not None:
            trial.report(v_acc, epoch)
            if trial.should_prune():
                trial.set_user_attr("epochs", epoch)
                del model, opt
                raise optuna.TrialPruned()
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return FitResult(best_state, best_acc, best_epoch, epoch, stop, time.time() - t0, history)


@torch.no_grad()
def predict(model_key, variant, state, X, idx, cfg):
    device = torch.device(cfg.device)
    model = build_model(model_key, variant, pretrained=cfg.pretrained)   # weights overwritten below
    model.load_state_dict(state)
    model.to(device).eval()
    idx_t = torch.as_tensor(np.asarray(idx), device=device)
    logits = model(X[idx_t])
    p = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
    pred = logits.argmax(dim=1).cpu().numpy()
    del model
    return pred.astype(int), p.astype(float)


def lr_search(model_key, variant, X, y, plan, idx_train, idx_valid, cfg, master_seed, oversample=True,
              log=print):
    """Optuna search of the learning rate inside one outer fold (9/2 subjects)."""
    import optuna
    from optuna.trial import TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=plan.seed_sampler)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=optuna.pruners.MedianPruner())

    def objective(trial):
        lr = trial.suggest_float("lr", LR_LOW, LR_HIGH, log=True)
        seed = derive_seed(master_seed, plan.fold, TAG_TRIAL, trial.number)
        res = fit(model_key, variant, X, y, idx_train, idx_valid, lr, seed, cfg,
                  oversample=oversample, trial=trial)
        trial.set_user_attr("epochs", res.epochs_run)
        trial.set_user_attr("best_epoch", res.best_epoch)
        return res.best_valid_acc

    counted = (TrialState.COMPLETE, TrialState.PRUNED)
    max_attempts = 2 * cfg.n_trials + 5
    while True:
        n_counted = len(study.get_trials(deepcopy=False, states=counted))
        if n_counted >= cfg.n_trials or len(study.trials) >= max_attempts:
            break
        # one trial at a time keeps TPE deterministic; non-OOM runtime errors are recorded as FAIL
        study.optimize(objective, n_trials=1, catch=(ValueError, FloatingPointError))
        last = study.trials[-1]
        log(f"      trial {last.number:3d} lr={last.params.get('lr', float('nan')):.3e} "
            f"state={last.state.name:8s} value={last.value} epochs={last.user_attrs.get('epochs')}")
    completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    if not completed:
        raise RuntimeError("no completed Optuna trial")
    trials = [dict(number=t.number, lr=t.params.get("lr"), state=t.state.name, value=t.value,
                   epochs=t.user_attrs.get("epochs"), best_epoch=t.user_attrs.get("best_epoch"))
              for t in study.trials]
    return study.best_params["lr"], study.best_value, trials
