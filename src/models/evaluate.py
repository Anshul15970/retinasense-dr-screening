
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm


# ============================================================
# PATHS AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = SRC_DIR / "data"
MODELS_DIR = SRC_DIR / "models"

sys.path.insert(0, str(DATA_DIR))
sys.path.insert(0, str(MODELS_DIR))

from retina_dataset import create_dataloaders
from model import build_model
from training_config import BATCH_SIZE, NUM_WORKERS, DEVICE


MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "split_manifest.csv"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" / "best_model.pth"
)

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

NUM_CLASSES = 5

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint(model):

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nLoaded checkpoint successfully.")
    print("Best training epoch:", checkpoint["epoch"])
    print(
        "Best validation Macro F1:",
        checkpoint["best_val_macro_f1"]
    )

    return checkpoint


# ============================================================
# TEST INFERENCE
# ============================================================

@torch.no_grad()
def run_inference(model, test_loader):

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    progress = tqdm(
        test_loader,
        desc="Final Test Evaluation",
        unit="batch",
        dynamic_ncols=True
    )

    for images, labels in progress:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        logits = model(images)

        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                "Non-finite test logits detected."
            )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        all_labels.extend(
            labels.numpy().tolist()
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy().tolist()
        )

    return (
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_probabilities)
    )


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob
):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )
    )

    qwk = cohen_kappa_score(
        y_true,
        y_pred,
        weights="quadratic"
    )

    # Per-class metrics.
    class_precision, class_recall, class_f1, class_support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            average=None,
            zero_division=0
        )
    )

    per_class = pd.DataFrame({
        "class": CLASS_NAMES,
        "precision": class_precision,
        "recall": class_recall,
        "f1_score": class_f1,
        "support": class_support
    })

    # Multiclass ROC-AUC.
    present_classes = np.unique(y_true)

    if len(present_classes) == NUM_CLASSES:

        y_true_binary = label_binarize(
            y_true,
            classes=list(range(NUM_CLASSES))
        )

        macro_auc = roc_auc_score(
            y_true_binary,
            y_prob,
            average="macro",
            multi_class="ovr"
        )

        weighted_auc = roc_auc_score(
            y_true_binary,
            y_prob,
            average="weighted",
            multi_class="ovr"
        )

    else:
        macro_auc = None
        weighted_auc = None

        print(
            "\nWarning: ROC-AUC not calculated because "
            "the test set does not contain all five classes."
        )

    metrics = {
        "test_accuracy": float(accuracy),
        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(precision_weighted),
        "weighted_recall": float(recall_weighted),
        "weighted_f1": float(f1_weighted),
        "quadratic_weighted_kappa": float(qwk),
        "macro_roc_auc": (
            float(macro_auc)
            if macro_auc is not None else None
        ),
        "weighted_roc_auc": (
            float(weighted_auc)
            if weighted_auc is not None else None
        )
    }

    return metrics, per_class


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted Grade",
        ylabel="True Grade",
        title="Test Set Confusion Matrix"
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=30,
        ha="right"
    )

    threshold = cm.max() / 2.0

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                )
            )

    fig.tight_layout()

    output_path = (
        FIGURE_DIR / "test_confusion_matrix.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Confusion matrix saved:", output_path)

    return cm


# ============================================================
# ROC CURVE
# ============================================================

def save_roc_curve(y_true, y_prob):

    present_classes = np.unique(y_true)

    if len(present_classes) != NUM_CLASSES:
        print("ROC curve skipped: missing test class.")
        return

    from sklearn.metrics import roc_curve, auc

    y_binary = label_binarize(
        y_true,
        classes=list(range(NUM_CLASSES))
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    for i, class_name in enumerate(CLASS_NAMES):

        fpr, tpr, _ = roc_curve(
            y_binary[:, i],
            y_prob[:, i]
        )

        class_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            label=f"{class_name} (AUC = {class_auc:.3f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="Multiclass ROC Curves — Test Set"
    )

    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    output_path = (
        FIGURE_DIR / "test_roc_curves.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("ROC curves saved:", output_path)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    y_true,
    y_pred,
    y_prob,
    test_manifest
):

    test_manifest = test_manifest.reset_index(drop=True)

    predictions = pd.DataFrame({

        "id_code": test_manifest["id_code"],

        "true_label": y_true,

        "predicted_label": y_pred,

        "true_class": [
            CLASS_NAMES[i] for i in y_true
        ],

        "predicted_class": [
            CLASS_NAMES[i] for i in y_pred
        ],

        "correct": y_true == y_pred

    })

    for i, class_name in enumerate(CLASS_NAMES):

        predictions[
            f"probability_{class_name.lower().replace(' ', '_')}"
        ] = y_prob[:, i]

    output_path = REPORT_DIR / "test_predictions.csv"

    predictions.to_csv(
        output_path,
        index=False
    )

    print("Predictions saved:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 65)
    print("FINAL DIABETIC RETINOPATHY MODEL EVALUATION")
    print("=" * 65)

    print("Device:", DEVICE)

    # Load datasets.
    train_loader, val_loader, test_loader = (
        create_dataloaders(
            manifest_path=MANIFEST_PATH,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS
        )
    )

    # Only the test loader is used for final evaluation.
    print("\nTest images:", len(test_loader.dataset))

    manifest = pd.read_csv(MANIFEST_PATH)

    test_manifest = manifest[
        manifest["split"] == "test"
    ].copy()

    assert len(test_manifest) == len(test_loader.dataset)

    # Build model without downloading ImageNet weights again.
    model = build_model(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(DEVICE)

    load_checkpoint(model)

    # One final inference pass.
    y_true, y_pred, y_prob = run_inference(
        model,
        test_loader
    )

    # Calculate metrics.
    metrics, per_class = calculate_metrics(
        y_true,
        y_pred,
        y_prob
    )

    # Save all results.
    with open(
        REPORT_DIR / "test_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    per_class.to_csv(
        REPORT_DIR / "per_class_metrics.csv",
        index=False
    )

    save_predictions(
        y_true,
        y_pred,
        y_prob,
        test_manifest
    )

    save_confusion_matrix(
        y_true,
        y_pred
    )

    save_roc_curve(
        y_true,
        y_prob
    )

    # Print final report.
    print("\n" + "=" * 65)
    print("FINAL TEST METRICS")
    print("=" * 65)

    for name, value in metrics.items():

        if value is not None:
            print(f"{name:30s}: {value:.5f}")
        else:
            print(f"{name:30s}: Not available")

    print("\nPER-CLASS PERFORMANCE")
    print("=" * 65)

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("\nSaved evaluation files in:", REPORT_DIR)

    print("\nTest evaluation completed.")
    print("=" * 65)


if __name__ == "__main__":
    main()
