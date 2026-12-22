"""Central configuration for the revision experiments.

Everything that defines *what* is run lives here: the protocol constants of the
nested leave-one-subject-out (LOSO) design described in Sections 3.1-3.4 of the
revised manuscript, the registry of the 71 vision backbones and 35 Aeon
classifiers of the original study (names and display names exactly as in the
manuscript tables), and the experiment sets that feed every TBD table.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------------------------------
# Paths (relative to the repository root, i.e. the folder that contains main.py)
# --------------------------------------------------------------------------
DEFAULT_DATA_ROOT = "ignore/datasets/butppg"          # same as config/basic/datasets/BUTPPG/DatasetMaker.yaml
DEFAULT_RESULTS_DIR = "revision_results"

# --------------------------------------------------------------------------
# Protocol constants (manuscript Sections 3.1, 3.4, 3.5, 3.6 and Appendix A)
# --------------------------------------------------------------------------
MASTER_SEED = 2025
N_OUTER_FOLDS = 12                 # LOSO over the 12 BUT PPG subjects
LR_SEARCH_TRAIN_SUBJECTS = 9       # inner split for the learning-rate search
LR_SEARCH_VALID_SUBJECTS = 2
FIT_TRAIN_SUBJECTS = 8             # final fit of each outer fold
FIT_VALID_SUBJECTS = 3             # early-stopping / model-selection subjects
LR_LOW, LR_HIGH = 1e-5, 1e-1       # Optuna suggest_float(log=True), as in pytorch_hyperparams.yaml
MAX_TRIALS = 50                    # COMPLETE + PRUNED trials, as in config/choose.yaml
MAX_EPOCHS = 5000                  # config/basic/pipelines/pytorch/pytorch_pipeline.yaml
BATCH_SIZE = 32                    # DataloaderConfiguration.yaml
ES_WINDOW = 10                     # components/Stopper.yaml
ES_MAX_DEVIATION = 0.1
N_BOOTSTRAP = 10_000
BENCH_WARMUP = 500
BENCH_REPS = 500
SIGNAL_LENGTH = 300                # 10 s at 30 Hz

PROJECTIONS_SINGLE = ("GAF", "MTF", "RP")
PROJECTIONS_ALL = ("GAF", "MTF", "RP", "PMix")
ABLATION_VARIANTS = ("GAF", "MTF", "RP", "STACK", "AVG", "PMix")
RAW = "RAW"                        # 1-D classifiers (no projection)

# --------------------------------------------------------------------------
# Vision backbones: one entry per class of src/hyperparams/models/*
#   builder     torchvision.models function used by the original adapter
#   weights     (enum name, member) passed as `weights=` by NetAdapter.simple_load
#   size        input resolution (NetAdapter w/h)
#   front       how the original adapter adapts the input:
#                 ("wrap", attr)    -> redo_front(): nn.Sequential(Conv2d(C,3,1,bias=False), model.attr) if C > 3
#                 ("regnet_stem",)  -> RegNet adapter: new randomly initialised stem with C input channels (always)
#                 ("maxvit_stem",)  -> MaxViT adapter: new randomly initialised stem with C input channels (always)
#   back        how the 1000-way head is replaced (see models.py)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class VisionSpec:
    key: str
    display: str
    family: str
    builder: str
    weights: Tuple[str, str]
    size: int = 224
    front: Tuple[str, ...] = ("wrap", "features")
    back: str = "classifier[-1]"
    builder_kwargs: Tuple[Tuple[str, object], ...] = ()


def _v(key, display, family, builder, wenum, wtag="IMAGENET1K_V1", size=224,
       front=("wrap", "features"), back="classifier[-1]", builder_kwargs=()):
    return VisionSpec(key, display, family, builder, (wenum, wtag), size, front, back, builder_kwargs)


VISION_MODELS: Dict[str, VisionSpec] = {s.key: s for s in [
    # ---- Transformers ----
    _v("VisionTransformer_B_16", "ViT: B 16", "VisionTransformer", "vit_b_16", "ViT_B_16_Weights", front=("wrap", "conv_proj"), back="heads[-1]"),
    _v("VisionTransformer_B_32", "ViT: B 32", "VisionTransformer", "vit_b_32", "ViT_B_32_Weights", front=("wrap", "conv_proj"), back="heads[-1]"),
    # NOTE: the original adapter `VisionTransformer_H_14` instantiates vit_l_16 with the SWAG-linear
    # weights (not ViT-H/14).  It is kept as in the original code; those weights require 512x512 input.
    _v("VisionTransformer_H_14", "ViT: H 14", "VisionTransformer", "vit_l_16", "ViT_L_16_Weights", "IMAGENET1K_SWAG_LINEAR_V1",
       size=512, front=("wrap", "conv_proj"), back="heads[-1]", builder_kwargs=(("image_size", 512),)),
    _v("VisionTransformer_L_16", "ViT: L 16", "VisionTransformer", "vit_l_16", "ViT_L_16_Weights", front=("wrap", "conv_proj"), back="heads[-1]"),
    _v("VisionTransformer_L_32", "ViT: L 32", "VisionTransformer", "vit_l_32", "ViT_L_32_Weights", front=("wrap", "conv_proj"), back="heads[-1]"),
    _v("MaxVit_T", "MaxViT", "Maxvit", "maxvit_t", "MaxVit_T_Weights", front=("maxvit_stem",), back="maxvit"),
    _v("SwinTransformer_B", "SwinT: B", "SwinTransformer", "swin_b", "Swin_B_Weights", back="head"),
    _v("SwinTransformer_S", "SwinT: S", "SwinTransformer", "swin_s", "Swin_S_Weights", back="head"),
    _v("SwinTransformer_T", "SwinT: T", "SwinTransformer", "swin_t", "Swin_T_Weights", back="head"),
    # SwinTransformerV2_* inherit from SwinTransformer in the original code -> 224x224 input.
    _v("SwinTransformerV2_B", "SwinTV2: B", "SwinTransformerV2", "swin_v2_b", "Swin_V2_B_Weights", back="head"),
    _v("SwinTransformerV2_S", "SwinTV2: S", "SwinTransformerV2", "swin_v2_s", "Swin_V2_S_Weights", back="head"),
    _v("SwinTransformerV2_T", "SwinTV2: T", "SwinTransformerV2", "swin_v2_t", "Swin_V2_T_Weights", back="head"),
    # ---- Residual nets ----
    _v("ResNet101", "ResNet: 101", "ResNet", "resnet101", "ResNet101_Weights", front=("wrap", "conv1"), back="fc"),
    _v("ResNet152", "ResNet: 152", "ResNet", "resnet152", "ResNet152_Weights", front=("wrap", "conv1"), back="fc"),
    _v("ResNet18", "ResNet: 18", "ResNet", "resnet18", "ResNet18_Weights", front=("wrap", "conv1"), back="fc"),
    _v("ResNet34", "ResNet: 34", "ResNet", "resnet34", "ResNet34_Weights", front=("wrap", "conv1"), back="fc"),
    _v("ResNet50", "ResNet: 50", "ResNet", "resnet50", "ResNet50_Weights", front=("wrap", "conv1"), back="fc"),
    _v("ResNeXt101_32x8d", "ResNeXt: 101; 32x8d", "ResNeXt", "resnext101_32x8d", "ResNeXt101_32X8D_Weights", front=("wrap", "conv1"), back="fc"),
    _v("ResNeXt101_64x4d", "ResNeXt: 101; 64x4d", "ResNeXt", "resnext101_64x4d", "ResNeXt101_64X4D_Weights", front=("wrap", "conv1"), back="fc"),
    _v("ResNeXt50_32x4d", "ResNeXt: 50; 32x4d", "ResNeXt", "resnext50_32x4d", "ResNeXt50_32X4D_Weights", front=("wrap", "conv1"), back="fc"),
    _v("WideResNet101_2", "WiResNet: 101-2", "WideResNet", "wide_resnet101_2", "Wide_ResNet101_2_Weights", front=("wrap", "conv1"), back="fc"),
    _v("WideResNet50_2", "WiResNet: 50-2", "WideResNet", "wide_resnet50_2", "Wide_ResNet50_2_Weights", front=("wrap", "conv1"), back="fc"),
    # ---- Mobile nets ----
    _v("MNASNet_0_5", "MNASNet: 0.5", "MNASNet", "mnasnet0_5", "MNASNet0_5_Weights", front=("wrap", "layers")),
    _v("MNASNet_0_75", "MNASNet: 0.75", "MNASNet", "mnasnet0_75", "MNASNet0_75_Weights", front=("wrap", "layers")),
    _v("MNASNet_1_0", "MNASNet: 1.0", "MNASNet", "mnasnet1_0", "MNASNet1_0_Weights", front=("wrap", "layers")),
    _v("MNASNet_1_3", "MNASNet: 1.3", "MNASNet", "mnasnet1_3", "MNASNet1_3_Weights", front=("wrap", "layers")),
    _v("MobileNet_V2", "MobileNet V2", "MobileNetV2", "mobilenet_v2", "MobileNet_V2_Weights"),
    _v("MobileNet_V3_Large", "MobileNet V3: Large", "MobileNetV3", "mobilenet_v3_large", "MobileNet_V3_Large_Weights"),
    _v("MobileNet_V3_Small", "MobileNet V3: Small", "MobileNetV3", "mobilenet_v3_small", "MobileNet_V3_Small_Weights"),
    # ---- Extreme nets ----
    _v("DenseNet121", "DenseNet: 121", "DenseNet", "densenet121", "DenseNet121_Weights", back="classifier"),
    _v("DenseNet161", "DenseNet: 161", "DenseNet", "densenet161", "DenseNet161_Weights", back="classifier"),
    _v("DenseNet169", "DenseNet: 169", "DenseNet", "densenet169", "DenseNet169_Weights", back="classifier"),
    _v("DenseNet201", "DenseNet: 201", "DenseNet", "densenet201", "DenseNet201_Weights", back="classifier"),
    _v("SqueezeNet_1_0", "SqueezeNet: 1.0", "SqueezeNet", "squeezenet1_0", "SqueezeNet1_0_Weights", back="squeezenet"),
    _v("SqueezeNet_1_1", "SqueezeNet: 1.1", "SqueezeNet", "squeezenet1_1", "SqueezeNet1_1_Weights", back="squeezenet"),
    _v("VGG11", "VGG: 11", "VGG", "vgg11", "VGG11_Weights"),
    _v("VGG11_BN", "VGG: 11 BN", "VGG", "vgg11_bn", "VGG11_BN_Weights"),
    _v("VGG13", "VGG: 13", "VGG", "vgg13", "VGG13_Weights"),
    _v("VGG13_BN", "VGG: 13 BN", "VGG", "vgg13_bn", "VGG13_BN_Weights"),
    _v("VGG16", "VGG: 16", "VGG", "vgg16", "VGG16_Weights"),
    _v("VGG16_BN", "VGG: 16 BN", "VGG", "vgg16_bn", "VGG16_BN_Weights"),
    _v("VGG19", "VGG: 19", "VGG", "vgg19", "VGG19_Weights"),
    _v("VGG19_BN", "VGG: 19 BN", "VGG", "vgg19_bn", "VGG19_BN_Weights"),
    # ---- Efficiency nets ----
    _v("EfficientNet_B0", "EfficientNet: B0", "EfficientNet", "efficientnet_b0", "EfficientNet_B0_Weights", size=224),
    _v("EfficientNet_B1", "EfficientNet: B1", "EfficientNet", "efficientnet_b1", "EfficientNet_B1_Weights", size=240),
    _v("EfficientNet_B2", "EfficientNet: B2", "EfficientNet", "efficientnet_b2", "EfficientNet_B2_Weights", size=288),
    _v("EfficientNet_B3", "EfficientNet: B3", "EfficientNet", "efficientnet_b3", "EfficientNet_B3_Weights", size=300),
    # The manuscript lists a single "EfficientNet V2"; EfficientNetV2_S (384x384) is assumed.  Change here if needed.
    _v("EfficientNetV2_S", "EfficientNet V2", "EfficientNetV2", "efficientnet_v2_s", "EfficientNet_V2_S_Weights", size=384),
    _v("ShuffleNetV2_x0_5", "ShuffleNet V2: x0.5", "ShuffleNetV2", "shufflenet_v2_x0_5", "ShuffleNet_V2_X0_5_Weights", front=("wrap", "conv1"), back="fc"),
    _v("ShuffleNetV2_x1_0", "ShuffleNet V2: x1.0", "ShuffleNetV2", "shufflenet_v2_x1_0", "ShuffleNet_V2_X1_0_Weights", front=("wrap", "conv1"), back="fc"),
    _v("ShuffleNetV2_x1_5", "ShuffleNet V2: x1.5", "ShuffleNetV2", "shufflenet_v2_x1_5", "ShuffleNet_V2_X1_5_Weights", front=("wrap", "conv1"), back="fc"),
    _v("ShuffleNetV2_x2_0", "ShuffleNet V2: x2.0", "ShuffleNetV2", "shufflenet_v2_x2_0", "ShuffleNet_V2_X2_0_Weights", front=("wrap", "conv1"), back="fc"),
    # ---- Diverse ----
    _v("AlexNet", "AlexNet", "AlexNet", "alexnet", "AlexNet_Weights"),
    _v("ConvNeXt_Base", "ConvNeXt: Base", "ConvNeXt", "convnext_base", "ConvNeXt_Base_Weights"),
    _v("ConvNeXt_Large", "ConvNeXt: Large", "ConvNeXt", "convnext_large", "ConvNeXt_Large_Weights"),
    _v("ConvNeXt_Small", "ConvNeXt: Small", "ConvNeXt", "convnext_small", "ConvNeXt_Small_Weights"),
    _v("ConvNeXt_Tiny", "ConvNeXt: Tiny", "ConvNeXt", "convnext_tiny", "ConvNeXt_Tiny_Weights"),
    _v("RegNetX_16FG", "RegNet: X; 16 GF", "RegNet", "regnet_x_16gf", "RegNet_X_16GF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetX_1_6FG", "RegNet: X; 1.6 GF", "RegNet", "regnet_x_1_6gf", "RegNet_X_1_6GF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetX_32FG", "RegNet: X; 32 GF", "RegNet", "regnet_x_32gf", "RegNet_X_32GF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetX_3_2FG", "RegNet: X; 3.2 GF", "RegNet", "regnet_x_3_2gf", "RegNet_X_3_2GF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetX_400MF", "RegNet: X; 400 MF", "RegNet", "regnet_x_400mf", "RegNet_X_400MF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetX_800MF", "RegNet: X; 800 MF", "RegNet", "regnet_x_800mf", "RegNet_X_800MF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetX_8FG", "RegNet: X; 8 GF", "RegNet", "regnet_x_8gf", "RegNet_X_8GF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetY_16FG", "RegNet: Y; 16 GF", "RegNet", "regnet_y_16gf", "RegNet_Y_16GF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetY_1_6FG", "RegNet: Y; 1.6 GF", "RegNet", "regnet_y_1_6gf", "RegNet_Y_1_6GF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetY_32FG", "RegNet: Y; 32 GF", "RegNet", "regnet_y_32gf", "RegNet_Y_32GF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetY_3_2FG", "RegNet: Y; 3.2 GF", "RegNet", "regnet_y_3_2gf", "RegNet_Y_3_2GF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetY_400MF", "RegNet: Y; 400 MF", "RegNet", "regnet_y_400mf", "RegNet_Y_400MF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetY_800MF", "RegNet: Y; 800 MF", "RegNet", "regnet_y_800mf", "RegNet_Y_800MF_Weights", front=("regnet_stem",), back="fc"),
    _v("RegNetY_8FG", "RegNet: Y; 8 GF", "RegNet", "regnet_y_8gf", "RegNet_Y_8GF_Weights", front=("regnet_stem",), back="fc"),
]}
assert len(VISION_MODELS) == 71, len(VISION_MODELS)

# Family tables of Section 4.1: manuscript label suffix -> family name used above
FAMILY_TABLES: List[Tuple[str, str]] = [
    ("VisionTransformer", "VisionTransformer"), ("Maxvit", "Maxvit"),
    ("SwinTransformer", "SwinTransformer"), ("SwinTransformerV2", "SwinTransformerV2"),
    ("ResNet", "ResNet"), ("ResNeXt", "ResNeXt"), ("WideResNet", "WideResNet"),
    ("MNASNet", "MNASNet"), ("MobileNetV2", "MobileNetV2"), ("MobileNetV3", "MobileNetV3"),
    ("DenseNet", "DenseNet"), ("SqueezeNet", "SqueezeNet"), ("VGG", "VGG"),
    ("EfficientNet", "EfficientNet"), ("EfficientNetV2", "EfficientNetV2"),
    ("ShuffleNetV2", "ShuffleNetV2"), ("AlexNet", "AlexNet"), ("ConvNeXt", "ConvNeXt"),
    ("RegNet", "RegNet"),
]

# --------------------------------------------------------------------------
# One-dimensional Aeon classifiers (Table "Non-CV"): class name -> display name
# --------------------------------------------------------------------------
AEON_MODELS: Dict[str, str] = {
    "Arsenal": "Arsenal",
    "BOSSEnsemble": "BOSS Ensemble",
    "CNNClassifier": "Zhao's CNN Classifier",
    "CanonicalIntervalForestClassifier": "Interval Forest Classifier",
    "Catch22Classifier": "Catch 22 Classifier",
    "ContinuousIntervalTree": "Continuous Interval Tree",
    "ContractableBOSS": "Contractable BOSS",
    "DrCIFClassifier": "DrCIF Classifier",
    "ElasticEnsemble": "Elastic Ensemble",
    "FCNClassifier": "Wang's FCN Classifier",
    "InceptionTimeClassifier": "Inception Time Classifier",
    "IndividualBOSS": "Individual BOSS",
    "IndividualInceptionClassifier": "Individual Inception Classifier",
    "IndividualOrdinalTDE": "Individual Ordinal TDE",
    "IndividualTDE": "Individual TDE",
    "KNeighborsTimeSeriesClassifier": "K-Neighbors Time Series Classifier",
    "LITETimeClassifier": "LITE Time Classifier",
    "MLPClassifier": "Wang's MLP Classifier",
    "MUSE": "MUSE",
    "OrdinalTDE": "Ordinal TDE",
    "RDSTClassifier": "RDST Classifier",
    "REDCOMETS": "REDCOMETS",
    "RandomIntervalClassifier": "Random Interval Classifier",
    "RandomIntervalSpectralEnsembleClassifier": "RISEC",
    "RocketClassifier": "Rocket Classifier",
    "RotationForestClassifier": "Rotation Forest Classifier",
    "ShapeDTW": "Shape DTW",
    "ShapeletTransformClassifier": "Shapelet Transform Classifier",
    "SummaryClassifier": "Summary Classifier",
    "SupervisedTimeSeriesForest": "Supervised Time Series Forest",
    "TSFreshClassifier": "TS Fresh Classifier",
    "TemporalDictionaryEnsemble": "TDE",
    "TimeSeriesForestClassifier": "Time Series Forest Classifier",
    "WEASEL": "WEASEL",
    "WEASEL_V2": "WEASEL V2",
}
assert len(AEON_MODELS) == 35
TDE, RISEC = "TemporalDictionaryEnsemble", "RandomIntervalSpectralEnsembleClassifier"


# --------------------------------------------------------------------------
# Jobs and experiment sets
# --------------------------------------------------------------------------
@dataclass(frozen=True, order=True)
class Job:
    model: str                 # VISION_MODELS key or AEON_MODELS key
    variant: str               # GAF | MTF | RP | PMix | STACK | AVG | RAW
    oversample: bool = True

    @property
    def is_vision(self) -> bool:
        return self.model in VISION_MODELS

    @property
    def job_id(self) -> str:
        return f"{self.model}__{self.variant}__{'os' if self.oversample else 'noos'}"

    @staticmethod
    def from_id(job_id: str) -> "Job":
        m, v, o = job_id.split("__")
        return Job(m, v, o == "os")

    def display(self, with_variant: bool = True) -> str:
        if self.is_vision:
            d = VISION_MODELS[self.model].display
            return f"{d} + {self.variant}" if with_variant else d
        return AEON_MODELS[self.model]


def V(model, variant, oversample=True):
    return Job(model, variant, oversample)


def A(model):
    return Job(model, RAW, True)


# Principal comparators (Tables pooled, paired, subject/condition errors)
PRINCIPAL: List[Job] = [
    V("WideResNet101_2", "PMix"), V("WideResNet101_2", "RP"),
    V("ResNet50", "PMix"), V("MNASNet_1_0", "PMix"), A(TDE), A(RISEC),
]
REFERENCE = PRINCIPAL[0]                      # Wide ResNet 101-2 + PMix

# Top-12 table (same configurations as in the manuscript)
TOP12: List[Job] = [
    V("AlexNet", "PMix"), V("MNASNet_1_0", "PMix"), A(RISEC), V("RegNetY_400MF", "RP"),
    V("ResNet50", "PMix"), V("ShuffleNetV2_x0_5", "PMix"), V("SqueezeNet_1_1", "PMix"),
    V("SwinTransformerV2_S", "PMix"), A(TDE), V("VGG16_BN", "PMix"),
    V("VisionTransformer_B_32", "PMix"), V("WideResNet101_2", "PMix"),
]
TOP12_VISION_MODELS = [j.model for j in TOP12 if j.is_vision]
APP_LR: List[Job] = [V(m, p) for m in TOP12_VISION_MODELS for p in ("PMix", "RP")]

ABLATION_BACKBONES = ["ResNet50", "WideResNet101_2", "MNASNet_1_0", "VisionTransformer_B_32", "ShuffleNetV2_x0_5", "AlexNet"]
ABLATION: List[Job] = [V(m, v) for m in ABLATION_BACKBONES for v in ABLATION_VARIANTS]

OVERSAMPLING_MODELS = ["WideResNet101_2", "ResNet50", "MNASNet_1_0"]
OVERSAMPLING: List[Job] = [V(m, "PMix", True) for m in OVERSAMPLING_MODELS] + \
                          [V(m, "PMix", False) for m in OVERSAMPLING_MODELS]

FAMILIES: List[Job] = [V(m, p) for m in sorted(VISION_MODELS) for p in PROJECTIONS_ALL] + \
                      [A(m) for m in sorted(AEON_MODELS)]

# Benchmark (Table resources + new latency figure)
RESOURCES: List[Job] = [
    V("WideResNet101_2", "PMix"), V("ResNet50", "PMix"), V("MNASNet_1_0", "PMix"),
    V("ShuffleNetV2_x0_5", "PMix"), A(TDE), A(RISEC),
]


def _unique(seq):
    out, seen = [], set()
    for j in seq:
        if j not in seen:
            out.append(j)
            seen.add(j)
    return out


EXPERIMENT_SETS: Dict[str, List[Job]] = {
    "principal": PRINCIPAL,
    "top12": TOP12,
    "app_lr": APP_LR,
    "ablation": ABLATION,
    "oversampling": OVERSAMPLING,
    "families": FAMILIES,
}
# Everything needed by the new tables of the revision (Sections 4.4-4.8 and Appendix A)
EXPERIMENT_SETS["paper"] = _unique(PRINCIPAL + TOP12 + APP_LR + ABLATION + OVERSAMPLING)
# Everything, including the regeneration of all family tables of Section 4.1-4.2
EXPERIMENT_SETS["all"] = _unique(EXPERIMENT_SETS["paper"] + FAMILIES)
BENCHMARK_SETS: Dict[str, List[Job]] = {
    "resources": RESOURCES,
    "top12": _unique(RESOURCES + TOP12),
}


@dataclass
class RunConfig:
    data_root: str = DEFAULT_DATA_ROOT
    results_dir: str = DEFAULT_RESULTS_DIR
    seed: int = MASTER_SEED
    n_trials: int = MAX_TRIALS
    max_epochs: int = MAX_EPOCHS
    batch_size: int = BATCH_SIZE
    device: str = "cuda"
    pretrained: bool = True
    deterministic: bool = True
    # 'original' reproduces the validation-loss scaling of the original LossEpoch
    # (every batch weighted by 2 instead of its size, see README); 'mean' uses the
    # plain mean cross-entropy.  It only affects the early-stopping criterion.
    es_loss: str = "original"
    folds: Optional[List[int]] = None
    aeon_seed: bool = True
    reader: str = "original"          # WFDB reader: original repository reader or wfdb.rdrecord

    @property
    def runs_dir(self):
        return os.path.join(self.results_dir, "runs")
