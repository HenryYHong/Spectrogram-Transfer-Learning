"""ConvNeXt model construction."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import ConvNeXt_Base_Weights, convnext_base

VALID_MODES = {"scratch", "frozen", "finetune"}


def replace_final_convnext_linear_layer(model: nn.Module, num_classes: int = 10) -> nn.Module:
    """Replace ConvNeXt's ImageNet classifier with a task-specific head."""
    classifier = model.classifier
    in_features = classifier[-1].in_features
    classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def build_convnext_classifier(
    mode: str = "finetune",
    num_classes: int = 10,
    load_imagenet_weights: bool = True,
) -> nn.Module:
    """Build a ConvNeXt-Base classifier for one training regime."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(VALID_MODES)}.")

    should_load_pretrained = load_imagenet_weights and mode in {"frozen", "finetune"}
    weights = ConvNeXt_Base_Weights.IMAGENET1K_V1 if should_load_pretrained else None
    model = convnext_base(weights=weights)
    model = replace_final_convnext_linear_layer(model, num_classes=num_classes)

    if mode == "frozen":
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith("classifier")
    else:
        for parameter in model.parameters():
            parameter.requires_grad = True

    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return total and trainable parameter counts."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable

