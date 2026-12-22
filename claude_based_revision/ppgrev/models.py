"""Vision backbones with exactly the input/output adaptations of the original
NetAdapter classes (src/hyperparams/models/*), plus the two new input adapters
needed by the fusion ablation (Section 4.6 of the revised manuscript).

Input variants
    GAF / MTF / RP  3 identical channels, backbone unchanged (except RegNet/MaxViT, see below)
    PMix            Conv2d(4, 3, 1, bias=False) in front of the backbone (redo_front)
    AVG             fixed, parameter-free equal-weight average of the 4 projections,
                    replicated to 3 channels, in front of the backbone
    STACK           the first 3-channel convolution is widened to 4 input channels;
                    pretrained kernels kept for channels 1-3 (GASF, GADF, RP), channel 4 (MTF)
                    initialised with their mean

Faithfulness notes (original behaviour kept on purpose):
    * RegNet and MaxViT adapters always replace the stem by a *randomly initialised*
      stem with C input channels, so for these families "PMix" is a 4-channel random
      stem, not the 1x1 fusion layer, and the pretrained stem is discarded for every projection.
    * The new head is nn.Linear(in, 2) with Xavier-uniform weights (redo_linear).
"""
from __future__ import annotations

import copy
from functools import partial

import torch
import torch.nn as nn

from .config import VISION_MODELS, VisionSpec
from .projections import n_channels

N_CLASSES = 2
_PRETRAINED_CACHE: dict = {}


class FixedAverage(nn.Module):
    """Parameter-free (c): mean over the 4 projections, replicated to 3 channels."""

    def forward(self, x):
        return x.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1)


def redo_linear(linear_layer, n_classes, weight_initializer=nn.init.xavier_uniform_, **params):
    layer = nn.Linear(linear_layer.in_features, n_classes, **params)
    weight_initializer(layer.weight)
    return layer


def _load_backbone(spec: VisionSpec, pretrained: bool) -> nn.Module:
    import torchvision.models as tvm
    key = (spec.key, pretrained)
    if key not in _PRETRAINED_CACHE:
        builder = getattr(tvm, spec.builder)
        kwargs = dict(spec.builder_kwargs)
        if pretrained:
            wenum, wtag = spec.weights
            weights = getattr(getattr(tvm, wenum), wtag)
            model = builder(weights=weights, **kwargs)
        else:                               # random init (tests only): fixed seed so runs are repeatable
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                model = builder(weights=None, **kwargs)
        _PRETRAINED_CACHE.clear()          # keep only one backbone in memory (as NetAdapter.cache)
        _PRETRAINED_CACHE[key] = model
    return copy.deepcopy(_PRETRAINED_CACHE[key])


def _wrap(model, attr, module):
    setattr(model, attr, nn.Sequential(module, getattr(model, attr)))


def _widen_first_conv(model: nn.Module):
    """(b) channel stacking: 3-channel first conv -> 4-channel conv."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            if mod.in_channels != 3:
                raise RuntimeError(f"first Conv2d '{name}' has {mod.in_channels} input channels")
            new = nn.Conv2d(4, mod.out_channels, mod.kernel_size, mod.stride, mod.padding,
                            mod.dilation, mod.groups, mod.bias is not None, mod.padding_mode)
            with torch.no_grad():
                new.weight[:, :3] = mod.weight
                new.weight[:, 3:] = mod.weight.mean(dim=1, keepdim=True)
                if mod.bias is not None:
                    new.bias.copy_(mod.bias)
            parent = model
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], new)
            return model
    raise RuntimeError("no Conv2d found")


def _regnet_stem(model, c):
    from torchvision.ops.misc import Conv2dNormActivation
    model.stem = Conv2dNormActivation(c, 32, kernel_size=3, stride=2,
                                      norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU)


def _maxvit_stem(model, c):
    from torchvision.ops.misc import Conv2dNormActivation
    stem_channels = 64
    model.stem = nn.Sequential(
        Conv2dNormActivation(c, stem_channels, 3, stride=2,
                             norm_layer=partial(nn.BatchNorm2d, eps=1e-3, momentum=0.99),
                             activation_layer=nn.GELU, bias=False, inplace=None),
        Conv2dNormActivation(stem_channels, stem_channels, 3, stride=1, norm_layer=None,
                             activation_layer=None, bias=True),
    )


def _modify_front(model, spec: VisionSpec, variant: str):
    c = n_channels(variant)
    kind = spec.front[0]
    if kind in ("regnet_stem", "maxvit_stem"):
        stem = _regnet_stem if kind == "regnet_stem" else _maxvit_stem
        if variant == "AVG":
            stem(model, 3)
            _wrap(model, "stem", FixedAverage())
        else:
            stem(model, c)                 # PMix and STACK: 4-channel random stem (original behaviour)
        return model
    attr = spec.front[1]
    if variant == "PMix":
        _wrap(model, attr, nn.Conv2d(4, 3, 1, bias=False))
    elif variant == "AVG":
        _wrap(model, attr, FixedAverage())
    elif variant == "STACK":
        _widen_first_conv(model)
    return model


def _modify_back(model, spec: VisionSpec):
    b = spec.back
    if b == "fc":
        model.fc = redo_linear(model.fc, N_CLASSES)
    elif b == "classifier[-1]":
        model.classifier[-1] = redo_linear(model.classifier[-1], N_CLASSES)
    elif b == "heads[-1]":
        model.heads[-1] = redo_linear(model.heads[-1], N_CLASSES)
    elif b == "head":
        model.head = redo_linear(model.head, N_CLASSES)
    elif b == "classifier":
        model.classifier = redo_linear(model.classifier, N_CLASSES)
    elif b == "squeezenet":
        model.classifier[-3] = nn.Conv2d(512, N_CLASSES, kernel_size=1)
    elif b == "maxvit":
        model.classifier[-1] = redo_linear(model.classifier[-1], N_CLASSES, bias=False)
    else:
        raise ValueError(b)
    return model


def build_model(model_key: str, variant: str, pretrained: bool = True) -> nn.Module:
    spec = VISION_MODELS[model_key]
    model = _load_backbone(spec, pretrained)
    model = _modify_front(model, spec, variant)     # NetAdapter.modify: front first, then back
    model = _modify_back(model, spec)
    return model


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
