
import torch

from model import build_model, count_parameters


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load ImageNet-pretrained EfficientNet-B1.
    model = build_model(
        num_classes=5,
        pretrained=True
    )

    model = model.to(device)
    model.eval()

    # Use batch size 1 for this architecture-only check.
    dummy_input = torch.randn(
        1, 3, 224, 224,
        device=device
    )

    with torch.no_grad():
        output = model(dummy_input)

    # Architecture correctness checks.
    assert output.shape == (1, 5), output.shape
    assert torch.isfinite(output).all()
    assert model.classifier[1].out_features == 5

    parameters = count_parameters(model)

    print("\n========== MODEL VERIFICATION ==========")
    print("Architecture: EfficientNet-B1")
    print("Input shape:", (1, 3, 224, 224))
    print("Output shape:", tuple(output.shape))
    print("Output logits:", output.cpu().numpy())

    print("\nParameter counts:")
    print(f"Total:         {parameters['total']:,}")
    print(f"Trainable:     {parameters['trainable']:,}")
    print(f"Non-trainable: {parameters['non_trainable']:,}")

    print("\nFinal classifier:")
    print(model.classifier)

    if device.type == "cuda":
        print("\nGPU:", torch.cuda.get_device_name(0))
        print(
            "GPU memory allocated:",
            round(torch.cuda.memory_allocated() / 1024**3, 3),
            "GB"
        )

    print("\nAll model verification checks passed.")


if __name__ == "__main__":
    main()
