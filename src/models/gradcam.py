
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

# ------------------------------------------------------------
# PATHS AND IMPORTS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "src" / "data"
MODELS_DIR = PROJECT_ROOT / "src" / "models"

sys.path.insert(0, str(DATA_DIR))
sys.path.insert(0, str(MODELS_DIR))

from preprocessing import preprocess_image
from model import build_model


MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "split_manifest.csv"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "reports" / "gradcam"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

NUM_CLASSES = 5

# Maximum examples selected per true class and outcome.
MAX_CORRECT_PER_CLASS = 2
MAX_INCORRECT_PER_CLASS = 2


# ------------------------------------------------------------
# GRAD-CAM IMPLEMENTATION
# ------------------------------------------------------------

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None
        self.gradients = None

        self.hook = target_layer.register_forward_hook(
            self.forward_hook
        )

    def forward_hook(self, module, inputs, output):

        self.activations = output

        # Capture gradients flowing through the feature maps.
        if output.requires_grad:
            output.register_hook(self.gradient_hook)

    def gradient_hook(self, gradient):

        self.gradients = gradient

    def generate(self, image, target_class):

        self.model.zero_grad(set_to_none=True)

        logits = self.model(image)

        score = logits[:, target_class].sum()

        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture tensors.")

        # Global average pooling of gradients.
        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        # Weighted combination of feature maps.
        cam = (
            weights * self.activations
        ).sum(dim=1, keepdim=True)

        cam = torch.relu(cam)

        cam = torch.nn.functional.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize heatmap.
        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return logits.detach(), cam

    def close(self):
        self.hook.remove()


# ------------------------------------------------------------
# IMAGE DISPLAY UTILITIES
# ------------------------------------------------------------

def tensor_to_rgb(tensor):

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    image = tensor.cpu() * std + mean

    image = image.clamp(0, 1)

    return (
        image.permute(1, 2, 0).numpy()
    )


def create_overlay(image, cam):

    image_uint8 = (
        image * 255
    ).astype(np.uint8)

    heatmap = (
        cam * 255
    ).astype(np.uint8)

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        image_uint8,
        0.55,
        heatmap,
        0.45,
        0
    )

    return overlay


# ------------------------------------------------------------
# SAVE ONE GRAD-CAM RESULT
# ------------------------------------------------------------

def save_gradcam_result(
    image_tensor,
    cam,
    true_label,
    predicted_label,
    confidence,
    image_id,
    outcome
):

    image = tensor_to_rgb(image_tensor)

    overlay = create_overlay(image, cam)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    axes[0].imshow(image)
    axes[0].set_title("Preprocessed Fundus Image")

    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(overlay)
    axes[2].set_title("Grad-CAM Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{image_id} | "
        f"True: {CLASS_NAMES[true_label]} | "
        f"Predicted: {CLASS_NAMES[predicted_label]} | "
        f"Confidence: {confidence:.3f} | "
        f"{outcome}",
        fontsize=11
    )

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR /
        f"{image_id}_{outcome.lower()}.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    return output_path


# ------------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------------

def load_model():

    model = build_model(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(DEVICE)

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Loaded checkpoint from epoch:", checkpoint["epoch"])

    return model


# ------------------------------------------------------------
# SELECT TEST EXAMPLES
# ------------------------------------------------------------

def select_examples(model, test_df):

    selected = []

    for _, row in tqdm(
        test_df.iterrows(),
        total=len(test_df),
        desc="Classifying test images",
        unit="image"
    ):

        image_path = Path(row["image_path"])

        image_tensor = preprocess_image(image_path)

        image_batch = (
            image_tensor.unsqueeze(0).to(DEVICE)
        )

        # Ordinary inference: no gradients needed here.
        with torch.no_grad():

            logits = model(image_batch)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            predicted = probabilities.argmax(
                dim=1
            ).item()

            confidence = probabilities[0, predicted].item()

        true_label = int(row["diagnosis"])

        selected.append({

            "id_code": row["id_code"],

            "image_path": str(image_path),

            "true_label": true_label,

            "predicted_label": predicted,

            "confidence": confidence,

            "correct": predicted == true_label

        })

    results = pd.DataFrame(selected)

    chosen = []

    for class_id in range(NUM_CLASSES):

        class_results = results[
            results["true_label"] == class_id
        ]

        correct = class_results[
            class_results["correct"]
        ].head(MAX_CORRECT_PER_CLASS)

        incorrect = class_results[
            ~class_results["correct"]
        ].head(MAX_INCORRECT_PER_CLASS)

        chosen.extend(
            correct.to_dict("records")
        )

        chosen.extend(
            incorrect.to_dict("records")
        )

    return chosen, results


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== GRAD-CAM ANALYSIS ==========")

    model = load_model()

    # Final convolutional feature block.
    target_layer = model.features[-1]

    gradcam = GradCAM(
        model,
        target_layer
    )

    manifest = pd.read_csv(MANIFEST_PATH)

    test_df = manifest[
        manifest["split"] == "test"
    ].copy()

    print("Test images:", len(test_df))

    print("\nSelecting correctly and incorrectly classified examples...")

    chosen, all_predictions = select_examples(
        model,
        test_df
    )

    print("Selected examples:", len(chosen))

    saved_results = []

    try:

        progress = tqdm(
            chosen,
            desc="Generating Grad-CAM",
            unit="image"
        )

        for item in progress:

            image_tensor = preprocess_image(
                item["image_path"]
            )

            image_batch = (
                image_tensor.unsqueeze(0).to(DEVICE)
            )

            # Explain the predicted class.
            logits, cam = gradcam.generate(
                image_batch,
                item["predicted_label"]
            )

            outcome = (
                "Correct"
                if item["correct"]
                else "Incorrect"
            )

            output_path = save_gradcam_result(
                image_tensor=image_tensor,
                cam=cam,
                true_label=item["true_label"],
                predicted_label=item["predicted_label"],
                confidence=item["confidence"],
                image_id=item["id_code"],
                outcome=outcome
            )

            saved_results.append({

                "id_code": item["id_code"],

                "true_label": item["true_label"],

                "predicted_label": item["predicted_label"],

                "confidence": item["confidence"],

                "correct": item["correct"],

                "gradcam_path": str(output_path)

            })

    finally:
        gradcam.close()

    # Save selected examples.
    pd.DataFrame(saved_results).to_csv(
        OUTPUT_DIR / "gradcam_results.csv",
        index=False
    )

    # Save complete test prediction summary.
    all_predictions.to_csv(
        OUTPUT_DIR / "all_test_predictions.csv",
        index=False
    )

    print("\n========== GRAD-CAM COMPLETED ==========")

    print("Total visualizations:", len(saved_results))

    print("Output directory:", OUTPUT_DIR)

    print(
        "Results CSV:",
        OUTPUT_DIR / "gradcam_results.csv"
    )


if __name__ == "__main__":
    main()
