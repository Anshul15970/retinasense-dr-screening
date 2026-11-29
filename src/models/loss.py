
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Class-weighted focal loss with label-smoothed targets.

    Inputs:
        logits: [batch_size, num_classes], raw model outputs
        targets: [batch_size], integer class labels
    """

    def __init__(
        self,
        class_weights: torch.Tensor,
        gamma: float = 2.0,
        label_smoothing: float = 0.05
    ):
        super().__init__()

        if class_weights.ndim != 1:
            raise ValueError("class_weights must be a 1D tensor.")

        if not torch.isfinite(class_weights).all():
            raise ValueError("Class weights must be finite.")

        if (class_weights <= 0).any():
            raise ValueError("Class weights must be positive.")

        if gamma < 0:
            raise ValueError("gamma must be non-negative.")

        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1).")

        self.register_buffer(
            "class_weights",
            class_weights.float()
        )

        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.num_classes = class_weights.numel()

    def forward(self, logits, targets):
        if logits.ndim != 2:
            raise ValueError("logits must have shape [B, C].")

        if logits.shape[1] != self.num_classes:
            raise ValueError("Unexpected number of output classes.")

        if targets.ndim != 1:
            raise ValueError("targets must have shape [B].")

        if logits.shape[0] != targets.shape[0]:
            raise ValueError("Batch size mismatch.")

        # Numerically stable log probabilities.
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()

        # Construct label-smoothed target distributions.
        with torch.no_grad():
            smoothed_targets = torch.full_like(
                probs,
                self.label_smoothing / self.num_classes
            )

            smoothed_targets.scatter_(
                1,
                targets.unsqueeze(1),
                1.0 - self.label_smoothing
                + self.label_smoothing / self.num_classes
            )

        # Focal modulation.
        focal_factor = (1.0 - probs).pow(self.gamma)

        # Apply class weights to each target class.
        weighted_loss = (
            -smoothed_targets
            * self.class_weights.unsqueeze(0)
            * focal_factor
            * log_probs
        )

        return weighted_loss.sum(dim=1).mean()
