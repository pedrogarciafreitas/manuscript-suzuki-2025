"""1D -> 2D projections, identical to src/hyperparams/projection/_projection.py.

* GAF  : pyts GramianAngularField(sample_range=(0, 1)) (summation = GASF), replicated to 3 channels
* MTF  : pyts MarkovTransitionField() (library defaults), replicated to 3 channels
* RP   : pyts RecurrencePlot() (library defaults), replicated to 3 channels
* PMix / STACK / AVG : the 4-channel stack of ProjectionMix_V2, in its order
         [GASF, GADF, RP, MTF]; PMix, STACK and AVG differ only in the input adapter (models.py)

Each recording is projected on its own (as the original Projected_WFDB_RecordLoader
did), cast to float32 (as the original cache did), and resized with
torchvision Resize((h, w), antialias=True) (bilinear), as NetAdapter.transformer().
"""
from __future__ import annotations

import os
import warnings

import numpy as np

FOUR_CHANNEL = ("PMix", "STACK", "AVG")
PMIX_CHANNEL_NAMES = ("GASF", "GADF", "RP", "MTF")


def _transformers(kind):
    import pyts.image as pi
    if kind == "GAF":
        return [pi.GramianAngularField(sample_range=(0, 1))], 3
    if kind == "MTF":
        return [pi.MarkovTransitionField()], 3
    if kind == "RP":
        return [pi.RecurrencePlot()], 3
    if kind in FOUR_CHANNEL:
        return [pi.GramianAngularField(sample_range=(0, 1), method="summation"),
                pi.GramianAngularField(sample_range=(0, 1), method="difference"),
                pi.RecurrencePlot(),
                pi.MarkovTransitionField()], 1
    raise ValueError(kind)


def base_kind(variant):
    return "PMix" if variant in FOUR_CHANNEL else variant


def n_channels(variant):
    return 4 if variant in FOUR_CHANNEL else 3


def project_one(signal: np.ndarray, variant: str) -> np.ndarray:
    """(300,) -> (C, 300, 300) float32"""
    trs, mult = _transformers(base_kind(variant))
    x = np.asarray(signal, dtype=np.float64).reshape(1, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chans = [t.transform(x)[0] for t in trs]
    out = np.stack(chans)
    if mult > 1:
        out = np.repeat(out, mult, axis=0)
    return out.astype(np.float32)


def project_all(X: np.ndarray, variant: str, cache_dir: str | None = None) -> np.ndarray:
    """(N, 300) -> (N, C, 300, 300) float32, cached on disk per projection kind."""
    kind = base_kind(variant)
    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        import hashlib, pyts
        h = hashlib.sha1(np.asarray(X, dtype=np.float64).tobytes())
        h.update(pyts.__version__.encode())
        path = os.path.join(cache_dir, f"proj_{kind}_{len(X)}_{h.hexdigest()[:12]}.npy")
        if os.path.exists(path):
            return np.load(path)
    P = np.stack([project_one(s, kind) for s in X])
    if path:
        np.save(path, P)
    return P


def resize(P: np.ndarray, size: int):
    """numpy (N, C, H, W) -> torch float32 (N, C, size, size), bilinear + antialias."""
    import torch
    from torchvision import transforms
    t = torch.from_numpy(np.ascontiguousarray(P))
    if t.shape[-1] == size and t.shape[-2] == size:
        return t.clone()
    return transforms.Resize((size, size), antialias=True)(t)
