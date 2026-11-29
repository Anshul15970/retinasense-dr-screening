from pathlib import Path
import torch

checkpoint_path = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "checkpoints"
    / "efficientnet_b1_best.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

state_dict = checkpoint["model_state_dict"]

total_parameters = 0
non_finite_parameters = 0

for name, parameter in state_dict.items():

    if torch.is_floating_point(parameter):
        total_parameters += parameter.numel()

        non_finite_parameters += (
            ~torch.isfinite(parameter)
        ).sum().item()

print("Checkpoint epoch:", checkpoint["epoch"])
print("Best validation QWK:", checkpoint["best_val_qwk"])
print("Total parameters:", total_parameters)
print("Non-finite parameters:", non_finite_parameters)

print(
    "Checkpoint integrity:",
    "PASS" if non_finite_parameters == 0 else "FAIL"
)