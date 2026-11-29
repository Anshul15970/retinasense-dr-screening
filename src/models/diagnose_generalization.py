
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
    classification_report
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
    NUM_WORKERS
)

from loss import FocalLoss


MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "split_manifest.csv"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "reports" / "diagnostics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

BATCH_SIZE = 16
NUM_CLASSES = 5


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("\nLoading original baseline checkpoint...")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = build_model(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Device:", DEVICE)

    return model


# ============================================================
# EVALUATE A SPLIT IN EVALUATION MODE
# ============================================================

@torch.no_grad()
def evaluate_split(model, dataframe, split_name, criterion):

    dataset = RetinaDataset(dataframe)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0)
    )

    all_predictions = []
    all_targets = []

    total_loss = 0.0
    total_samples = 0

    progress = tqdm(
        loader,
        desc=f"Evaluating {split_name}",
        unit="batch"
    )

    for images, labels in progress:

        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        logits = model(images)

        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                f"Non-finite logits in {split_name}"
            )

        loss = criterion(logits, labels)

        predictions = torch.argmax(logits, dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_targets.extend(
            labels.cpu().tolist()
        )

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
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average="weighted",
        zero_division=0
    )

    precision, recall, class_f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            zero_division=0
        )
    )

    class_metrics = {}

    for i, name in enumerate(CLASS_NAMES):

        class_metrics[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(class_f1[i]),
            "support": int(support[i])
        }

    results = {
        "split": split_name,
        "samples": total_samples,
        "loss": total_loss / total_samples,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": class_metrics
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
            digits=4
        )
    )

    # Save confusion matrix separately.
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    matrix_df.to_csv(
        OUTPUT_DIR / f"{split_name}_confusion_matrix.csv"
    )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("GENERALIZATION GAP DIAGNOSTIC")
    print("Baseline EfficientNet-B1")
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

    model = load_model()

    criterion = FocalLoss(
        class_weights=CLASS_WEIGHTS.to(DEVICE),
        gamma=FOCAL_GAMMA,
        label_smoothing=LABEL_SMOOTHING
    ).to(DEVICE)

    # Same model and deterministic preprocessing for both splits.
    train_results = evaluate_split(
        model,
        train_df,
        "train",
        criterion
    )

    val_results = evaluate_split(
        model,
        val_df,
        "validation",
        criterion
    )

    # ========================================================
    # GENERALIZATION GAP
    # ========================================================

    accuracy_gap = (
        train_results["accuracy"]
        - val_results["accuracy"]
    )

    macro_f1_gap = (
        train_results["macro_f1"]
        - val_results["macro_f1"]
    )

    loss_gap = (
        val_results["loss"]
        - train_results["loss"]
    )

    print("\n" + "=" * 65)
    print("GENERALIZATION GAP")
    print("=" * 65)

    print(
        f"Training accuracy:   "
        f"{train_results['accuracy']:.4f}"
    )

    print(
        f"Validation accuracy: "
        f"{val_results['accuracy']:.4f}"
    )

    print(
        f"Accuracy gap:        "
        f"{accuracy_gap * 100:.2f} percentage points"
    )

    print(
        f"\nTraining Macro F1:   "
        f"{train_results['macro_f1']:.4f}"
    )

    print(
        f"Validation Macro F1: "
        f"{val_results['macro_f1']:.4f}"
    )

    print(
        f"Macro F1 gap:        "
        f"{macro_f1_gap * 100:.2f} percentage points"
    )

    print(
        f"\nTraining loss:       "
        f"{train_results['loss']:.5f}"
    )

    print(
        f"Validation loss:     "
        f"{val_results['loss']:.5f}"
    )

    print(f"Loss gap:             {loss_gap:.5f}")

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    output = {
        "checkpoint_epoch": 30,
        "training": train_results,
        "validation": val_results,
        "gaps": {
            "accuracy_percentage_points": (
                accuracy_gap * 100
            ),
            "macro_f1_percentage_points": (
                macro_f1_gap * 100
            ),
            "validation_minus_training_loss": loss_gap
        }
    }

    output_path = (
        OUTPUT_DIR / "generalization_diagnostic.json"
    )

    with open(output_path, "w") as file:
        json.dump(output, file, indent=4)

    summary_df = pd.DataFrame([
        {
            "split": "training",
            "accuracy": train_results["accuracy"],
            "macro_f1": train_results["macro_f1"],
            "weighted_f1": train_results["weighted_f1"],
            "loss": train_results["loss"]
        },
        {
            "split": "validation",
            "accuracy": val_results["accuracy"],
            "macro_f1": val_results["macro_f1"],
            "weighted_f1": val_results["weighted_f1"],
            "loss": val_results["loss"]
        }
    ])

    summary_df.to_csv(
        OUTPUT_DIR / "generalization_summary.csv",
        index=False
    )

    print("\nDiagnostic completed.")
    print("Results:", OUTPUT_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()
