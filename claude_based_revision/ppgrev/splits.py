"""Nested leave-one-subject-out assignments and seed derivation.

For outer fold k the held-out subject is the k-th subject (sorted S01..S12).
The 11 remaining subjects form the outer-training pool; from it, two *independent*
seeded draws assign whole subjects to roles:
    learning-rate search : 9 training / 2 validation subjects
    final fit            : 8 training / 3 validation (early stopping, model selection)
The draws depend only on (master seed, fold), never on the model, so every model,
projection and ablation variant sees exactly the same subjects in the same roles.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List

import numpy as np

from .config import (FIT_TRAIN_SUBJECTS, FIT_VALID_SUBJECTS, LR_SEARCH_TRAIN_SUBJECTS,
                     LR_SEARCH_VALID_SUBJECTS)


def derive_seed(*parts: int) -> int:
    """Deterministic 31-bit seed from integers (NumPy SeedSequence)."""
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0] & 0x7FFFFFFF)


# purpose tags used with derive_seed(master, fold, TAG, ...)
TAG_LR_SPLIT, TAG_FIT_SPLIT, TAG_SAMPLER, TAG_TRIAL, TAG_FIT, TAG_AEON, TAG_BOOT = 1, 2, 3, 4, 5, 6, 7


@dataclass
class FoldPlan:
    fold: int
    test_subject: str
    lr_train: List[str]
    lr_valid: List[str]
    fit_train: List[str]
    fit_valid: List[str]
    seed_sampler: int
    seed_fit: int
    seed_aeon: int

    def to_dict(self):
        return asdict(self)


def plan_fold(subjects: List[str], fold: int, master_seed: int) -> FoldPlan:
    subjects = sorted(subjects)
    test = subjects[fold]
    pool = [s for s in subjects if s != test]
    assert len(pool) == LR_SEARCH_TRAIN_SUBJECTS + LR_SEARCH_VALID_SUBJECTS == FIT_TRAIN_SUBJECTS + FIT_VALID_SUBJECTS

    def draw(tag, n_valid):
        rng = np.random.default_rng(derive_seed(master_seed, fold, tag))
        perm = [pool[i] for i in rng.permutation(len(pool))]
        return sorted(perm[n_valid:]), sorted(perm[:n_valid])

    lr_train, lr_valid = draw(TAG_LR_SPLIT, LR_SEARCH_VALID_SUBJECTS)
    fit_train, fit_valid = draw(TAG_FIT_SPLIT, FIT_VALID_SUBJECTS)
    return FoldPlan(fold, test, lr_train, lr_valid, fit_train, fit_valid,
                    seed_sampler=derive_seed(master_seed, fold, TAG_SAMPLER),
                    seed_fit=derive_seed(master_seed, fold, TAG_FIT),
                    seed_aeon=derive_seed(master_seed, fold, TAG_AEON))


def training_order(train_idx: np.ndarray, y: np.ndarray, oversample: bool, seed: int) -> np.ndarray:
    """Index list of one fit, drawn once and reused in every epoch.

    Mirrors src/dataset/_ImblearnSampler.py: imblearn RandomOverSampler on the
    training indices, then one random.shuffle; the same order is iterated in every
    epoch (the sampler resamples only in its constructor)."""
    train_idx = np.asarray(train_idx)
    rng = np.random.default_rng(seed)
    if oversample:
        from imblearn.over_sampling import RandomOverSampler
        X = train_idx.reshape(-1, 1)
        Xr, _ = RandomOverSampler(random_state=seed).fit_resample(X, y[train_idx])
        order = Xr.ravel()
    else:
        order = train_idx.copy()
    return order[rng.permutation(len(order))]
