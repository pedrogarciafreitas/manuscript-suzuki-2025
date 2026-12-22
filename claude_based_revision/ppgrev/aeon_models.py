"""One-dimensional reference classifiers (Aeon, library defaults).

The original AeonPipeline fitted on the oversampled training loader and predicted
the test loader; it never used the validation recordings.  Here each outer fold is
fitted on the 8 final-fit training subjects, with the same oversampled order as the
vision models.  `random_state` is set from the fold seed (when the estimator has
one) so that the re-run is reproducible; all other hyperparameters are defaults.
"""
from __future__ import annotations

import importlib
import inspect
import warnings

import numpy as np

_CANDIDATE_MODULES = [
    "aeon.classification.convolution_based", "aeon.classification.deep_learning",
    "aeon.classification.dictionary_based", "aeon.classification.distance_based",
    "aeon.classification.feature_based", "aeon.classification.hybrid",
    "aeon.classification.interval_based", "aeon.classification.shapelet_based",
    "aeon.classification.sklearn", "aeon.classification.early_classification",
    "aeon.classification.ordinal_classification", "aeon.classification",
]


def get_class(name: str):
    for mod in _CANDIDATE_MODULES:
        try:
            m = importlib.import_module(mod)
        except Exception:
            continue
        if hasattr(m, name):
            return getattr(m, name)
    raise ImportError(f"aeon classifier {name!r} not found in the installed aeon version")


def make(name: str, seed: int | None):
    cls = get_class(name)
    kwargs = {}
    if seed is not None and "random_state" in inspect.signature(cls.__init__).parameters:
        kwargs["random_state"] = int(seed)
    return cls(**kwargs)


def fit_predict(name, X_train, y_train, X_test, seed):
    model = make(name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(np.asarray(X_train, dtype=np.float64), np.asarray(y_train))
        pred = np.asarray(model.predict(np.asarray(X_test, dtype=np.float64))).astype(int)
        p_good = np.full(len(pred), np.nan)
        try:
            proba = model.predict_proba(np.asarray(X_test, dtype=np.float64))
            classes = list(getattr(model, "classes_", [0, 1]))
            if 1 in classes:
                p_good = proba[:, classes.index(1)]
        except Exception:
            pass
    return model, pred, p_good
