from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from tqdm import tqdm


# ============================================================
# PATHS AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR / "data"))
sys.path.insert(0, str(SRC_DIR / "models"))

from retina_dataset import RetinaDataset
from model import build_model

from training_config import (
    DEVICE,
    CLASS_WEIGHTS,
    FOCAL_GAMMA,
    LABEL_SMOOTHING,
    NUM_WORKERS,
)

from loss import FocalLoss


MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "split_manifest.csv"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "v2_best_model.pth"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "diagnostics_v2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]

BATCH_SIZE = 16
NUM_CLASSES = 5


# ============================================================
# LOAD V2 MODEL
# ============================================================

def load_model():
    print("\nLoading V2 checkpoint...")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"V2 checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = build_model(
        num_classes=NUM_CLASSES,
        pretrained=False,
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    checkpoint_epoch = int(checkpoint["epoch"])

    print("Checkpoint:", CHECKPOINT_PATH.name)
    print("Best checkpoint epoch:", checkpoint_epoch)
    print("Device:", DEVICE)

    return model, checkpoint_epoch


# ============================================================
# IMAGE IDENTIFIERS FOR VALIDATION PREDICTIONS
# ============================================================

def get_image_ids(dataframe):
    """
    Return a stable identifier for every row in the split manifest.
    Prefer APTOS id_code. If unavailable, use the image filename stem.
    """
    if "id_code" in dataframe.columns:
        return dataframe["id_code"].astype(str).tolist()

    if "image_path" in dataframe.columns:
        return [
            Path(str(path)).stem
            for path in dataframe["image_path"].tolist()
        ]

    return [str(index) for index in dataframe.index.tolist()]


# ============================================================
# EVALUATE A SPLIT IN EVALUATION MODE
# IMPORTANT: augmentation is explicitly DISABLED for both
# training and validation diagnostic measurements.
#
# Validation predictions and class probabilities are exported
# to validation_predictions.csv. The test split is never loaded.
# ============================================================

@torch.no_grad()
def evaluate_split(model, dataframe, split_name, criterion):

    dataframe = dataframe.reset_index(drop=True)

    dataset = RetinaDataset(dataframe)

    # Explicitly disable augmentation if the dataset exposes this flag.
    if hasattr(dataset, "augment"):
        dataset.augment = False

    loader_options = {
        "batch_size": BATCH_SIZE,
        "shuffle": False,
        "num_workers": NUM_WORKERS,
        "pin_memory": (DEVICE.type == "cuda"),
    }

    if NUM_WORKERS > 0:
        loader_options["persistent_workers"] = True

    loader = DataLoader(dataset, **loader_options)

    all_predictions = []
    all_targets = []

    # Used only to export validation predictions.
    all_probabilities = []
    all_image_ids = []
    dataframe_position = 0
    image_ids = get_image_ids(dataframe) if split_name == "validation" else None

    total_loss = 0.0
    total_samples = 0

    progress = tqdm(
        loader,
        desc=f"Evaluating {split_name}",
        unit="batch",
    )

    model.eval()

    for images, labels in progress:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        logits = model(images)

        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                f"Non-finite logits in {split_name}"
            )

        loss = criterion(logits, labels)

        # Softmax probabilities are useful for confidence analysis.
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(probabilities, dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_predictions.extend(predictions.cpu().tolist())
        all_targets.extend(labels.cpu().tolist())

        if split_name == "validation":
            all_probabilities.extend(probabilities.cpu().numpy().tolist())
            all_image_ids.extend(
                image_ids[dataframe_position:dataframe_position + batch_size]
            )

        dataframe_position += batch_size

        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}"
        )

    y_true = np.array(all_targets)
    y_pred = np.array(all_predictions)

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average="weighted",
        zero_division=0,
    )

    precision, recall, class_f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            zero_division=0,
        )
    )

    class_metrics = {}

    for i, name in enumerate(CLASS_NAMES):
        class_metrics[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(class_f1[i]),
            "support": int(support[i]),
        }

    results = {
        "split": split_name,
        "samples": total_samples,
        "loss": total_loss / total_samples,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": class_metrics,
    }

    print(f"\n{split_name.upper()} RESULTS")
    print("-" * 55)
    print(f"Samples:      {total_samples}")
    print(f"Loss:         {results['loss']:.5f}")
    print(f"Accuracy:     {accuracy:.4f}")
    print(f"Macro F1:     {macro_f1:.4f}")
    print(f"Weighted F1:  {weighted_f1:.4f}")

    print("\nPer-class metrics:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            zero_division=0,
            digits=4,
        )
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    matrix_df.to_csv(
        OUTPUT_DIR / f"{split_name}_confusion_matrix.csv"
    )

    # Export validation predictions only. Each row corresponds to
    # the same row order used by the non-shuffled validation DataLoader.
    if split_name == "validation":
        probability_array = np.asarray(all_probabilities)

        if len(all_image_ids) != len(y_true):
            raise RuntimeError(
                "Validation image ID count does not match prediction count."
            )

        prediction_data = {
            "id_code": all_image_ids,
            "true_label": y_true,
            "predicted_label": y_pred,
            "true_class": [CLASS_NAMES[int(label)] for label in y_true],
            "predicted_class": [CLASS_NAMES[int(label)] for label in y_pred],
            "correct": (y_true == y_pred),
        }

        for class_index in range(NUM_CLASSES):
            prediction_data[f"prob_{class_index}"] = probability_array[:, class_index]

        predictions_df = pd.DataFrame(prediction_data)
        predictions_path = OUTPUT_DIR / "validation_predictions.csv"
        predictions_df.to_csv(predictions_path, index=False)

        print("\nValidation predictions saved to:")
        print(predictions_path)
        print("Rows exported:", len(predictions_df))

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("V2 GENERALIZATION GAP DIAGNOSTIC")
    print("EfficientNet-B1 with training augmentation")
    print("=" * 65)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = pd.read_csv(MANIFEST_PATH)

    train_df = manifest[
        manifest["split"] == "train"
    ].reset_index(drop=True)

    val_df = manifest[
        manifest["split"] == "validation"
    ].reset_index(drop=True)

    print("\nDataset sizes:")
    print("Training:", len(train_df))
    print("Validation:", len(val_df))
    print("Test: NOT USED")

    model, checkpoint_epoch = load_model()

    criterion = FocalLoss(
        class_weights=CLASS_WEIGHTS.to(DEVICE),
        gamma=FOCAL_GAMMA,
        label_smoothing=LABEL_SMOOTHING,
    ).to(DEVICE)

    train_results = evaluate_split(
        model,
        train_df,
        "train",
        criterion,
    )

    val_results = evaluate_split(
        model,
        val_df,
        "validation",
        criterion,
    )

    # ========================================================
    # GENERALIZATION GAP
    # ========================================================

    accuracy_gap = (
        train_results["accuracy"] - val_results["accuracy"]
    )

    macro_f1_gap = (
        train_results["macro_f1"] - val_results["macro_f1"]
    )

    loss_gap = val_results["loss"] - train_results["loss"]

    print("\n" + "=" * 65)
    print("V2 GENERALIZATION GAP")
    print("=" * 65)

    print(f"Training accuracy:   {train_results['accuracy']:.4f}")
    print(f"Validation accuracy: {val_results['accuracy']:.4f}")
    print(f"Accuracy gap:        {accuracy_gap * 100:.2f} percentage points")

    print(f"\nTraining Macro F1:   {train_results['macro_f1']:.4f}")
    print(f"Validation Macro F1: {val_results['macro_f1']:.4f}")
    print(f"Macro F1 gap:        {macro_f1_gap * 100:.2f} percentage points")

    print(f"\nTraining loss:       {train_results['loss']:.5f}")
    print(f"Validation loss:     {val_results['loss']:.5f}")
    print(f"Loss gap:            {loss_gap:.5f}")

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    output = {
        "checkpoint": CHECKPOINT_PATH.name,
        "checkpoint_epoch": checkpoint_epoch,
        "training": train_results,
        "validation": val_results,
        "gaps": {
            "accuracy_percentage_points": accuracy_gap * 100,
            "macro_f1_percentage_points": macro_f1_gap * 100,
            "validation_minus_training_loss": loss_gap,
        },
        "evaluation_settings": {
            "model_mode": "eval",
            "training_split_augmentation": False,
            "validation_split_augmentation": False,
            "test_split_used": False,
        },
    }

    output_path = OUTPUT_DIR / "generalization_diagnostic.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    summary_df = pd.DataFrame([
        {
            "split": "training",
            "accuracy": train_results["accuracy"],
            "macro_f1": train_results["macro_f1"],
            "weighted_f1": train_results["weighted_f1"],
            "loss": train_results["loss"],
        },
        {
            "split": "validation",
            "accuracy": val_results["accuracy"],
            "macro_f1": val_results["macro_f1"],
            "weighted_f1": val_results["weighted_f1"],
            "loss": val_results["loss"],
        },
    ])

    summary_df.to_csv(
        OUTPUT_DIR / "generalization_summary.csv",
        index=False,
    )

    print("\nDiagnostic completed.")
    print("Results saved to:", OUTPUT_DIR)
    print("Validation predictions:", OUTPUT_DIR / "validation_predictions.csv")
    print("Test set was not used.")
    print("=" * 65)


if __name__ == "__main__":
    main()
