
import torch
import torch.nn as nn

from loss import FocalLoss
from training_config import (
    CLASS_WEIGHTS,
    FOCAL_GAMMA,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    WEIGHT_DECAY,
    build_optimizer,
)


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    class_weights = CLASS_WEIGHTS.to(device)

    criterion = FocalLoss(
        class_weights=class_weights,
        gamma=FOCAL_GAMMA,
        label_smoothing=LABEL_SMOOTHING
    ).to(device)

    # Representative five-class logits and labels.
    logits = torch.tensor(
        [
            [2.0, 0.5, 0.2, -0.3, -0.5],
            [0.1, 1.8, 0.7, -0.2, -0.4],
            [0.2, 0.3, 1.7, 0.4, -0.1],
            [-0.2, 0.1, 0.5, 1.6, 0.3],
            [-0.4, 0.0, 0.2, 0.5, 1.9],
        ],
        dtype=torch.float32,
        device=device,
        requires_grad=True
    )

    targets = torch.tensor(
        [0, 1, 2, 3, 4],
        dtype=torch.long,
        device=device
    )

    loss = criterion(logits, targets)

    assert torch.isfinite(loss)
    assert loss.item() > 0

    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum().item() > 0

    # Verify AdamW configuration without loading another model.
    dummy_model = nn.Linear(10, 5).to(device)
    optimizer = build_optimizer(dummy_model)

    group = optimizer.param_groups[0]

    assert group["lr"] == LEARNING_RATE
    assert group["weight_decay"] == WEIGHT_DECAY

    print("\n========== LOSS VERIFICATION ==========")
    print("Device:", device)
    print("Class weights:", class_weights.cpu().tolist())
    print("Focal gamma:", FOCAL_GAMMA)
    print("Label smoothing:", LABEL_SMOOTHING)
    print("Loss value:", loss.item())
    print("Gradient finite:", torch.isfinite(logits.grad).all().item())
    print("Gradient magnitude:", logits.grad.abs().sum().item())

    print("\n========== OPTIMIZER VERIFICATION ==========")
    print("Optimizer:", type(optimizer).__name__)
    print("Learning rate:", group["lr"])
    print("Weight decay:", group["weight_decay"])

    print("\nAll loss and optimizer checks passed.")


if __name__ == "__main__":
    main()
