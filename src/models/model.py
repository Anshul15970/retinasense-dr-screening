
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights


NUM_CLASSES = 5


def build_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True
) -> nn.Module:
    """
    Build an EfficientNet-B1 model for DR severity classification.

    Classes:
        0: No DR
        1: Mild
        2: Moderate
        3: Severe
        4: Proliferative DR
    """

    weights = (
        EfficientNet_B1_Weights.DEFAULT
        if pretrained
        else None
    )

    model = efficientnet_b1(weights=weights)

    # Preserve the original dropout layer and replace
    # the final ImageNet classifier (1000 classes).
    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        num_classes
    )

    return model


def count_parameters(model: nn.Module) -> dict:
    """Return total and trainable parameter counts."""

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": total - trainable
    }
