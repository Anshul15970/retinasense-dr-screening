
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm


# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = SRC_DIR / "data"
MODELS_DIR = SRC_DIR / "models"

sys.path.insert(0, str(DATA_DIR))
sys.path.insert(0, str(MODELS_DIR))

from retina_dataset import create_dataloaders
from model import build_model
from loss import FocalLoss

from training_config import (
    CLASS_WEIGHTS,
    FOCAL_GAMMA,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    WEIGHT_DECAY,
    BATCH_SIZE,
    EPOCHS,
    NUM_WORKERS,
    RANDOM_SEED,
    DEVICE,
    build_optimizer,
)


# ============================================================
# CONFIGURATION
# ============================================================

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "split_manifest.csv"
)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "v2_best_model.pth"
)

HISTORY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "v2_training_history.csv"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# NUMERICAL SAFETY
# ============================================================

def check_finite(tensor, description):

    if not torch.isfinite(tensor).all():
        raise FloatingPointError(
            f"Non-finite values detected in {description}."
        )


# ============================================================
# GPU MEMORY DISPLAY
# ============================================================

def get_gpu_memory():

    if DEVICE.type == "cuda":

        allocated = (
            torch.cuda.memory_allocated() / 1024**3
        )

        reserved = (
            torch.cuda.memory_reserved() / 1024**3
        )

        return f"{allocated:.2f}/{reserved:.2f} GB"

    return "CPU"


# ============================================================
# TRAINING ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    epoch
):

    model.train()

    running_loss = 0.0
    total_samples = 0

    correct_predictions = 0

    progress_bar = tqdm(
        enumerate(loader),
        total=len(loader),
        desc=f"Epoch {epoch:02d}/{EPOCHS} [Train]",
        unit="batch",
        dynamic_ncols=True
    )

    for batch_index, (images, labels) in progress_bar:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        logits = model(images)

        check_finite(
            logits,
            f"training logits, epoch {epoch}"
        )

        # Calculate loss
        loss = criterion(logits, labels)

        check_finite(
            loss,
            f"training loss, epoch {epoch}"
        )

        # Backward pass
        loss.backward()

        # Verify gradients
        for name, parameter in model.named_parameters():

            if parameter.grad is not None:

                check_finite(
                    parameter.grad,
                    f"gradient {name}, epoch {epoch}"
                )

        # Optimizer update
        optimizer.step()

        # Running statistics
        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predictions = torch.argmax(logits, dim=1)

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

        average_loss = running_loss / total_samples

        accuracy = (
            correct_predictions / total_samples
        )

        # Live progress information
        progress_bar.set_postfix({

            "loss": f"{average_loss:.4f}",

            "acc": f"{accuracy:.4f}",

            "lr": f"{optimizer.param_groups[0]['lr']:.2e}",

            "GPU": get_gpu_memory()

        })

    epoch_loss = running_loss / total_samples

    epoch_accuracy = (
        correct_predictions / total_samples
    )

    return epoch_loss, epoch_accuracy


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    epoch
):

    model.eval()

    running_loss = 0.0
    total_samples = 0

    all_predictions = []
    all_targets = []

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch:02d}/{EPOCHS} [Valid]",
        unit="batch",
        dynamic_ncols=True
    )

    for images, labels in progress_bar:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        logits = model(images)

        check_finite(
            logits,
            f"validation logits, epoch {epoch}"
        )

        loss = criterion(logits, labels)

        check_finite(
            loss,
            f"validation loss, epoch {epoch}"
        )

        predictions = torch.argmax(
            logits,
            dim=1
        )

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        total_samples += batch_size

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_targets.extend(
            labels.cpu().tolist()
        )

        progress_bar.set_postfix({

            "loss": f"{running_loss / total_samples:.4f}"

        })

    # Final validation metrics
    average_loss = running_loss / total_samples

    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        labels=[0, 1, 2, 3, 4],
        average="macro",
        zero_division=0
    )

    return average_loss, accuracy, macro_f1


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():

    set_seed(RANDOM_SEED)
    
    if CHECKPOINT_PATH.exists():
        raise FileExistsError(
            f"V2 checkpoint already exists: {CHECKPOINT_PATH}\n"
            "Rename or back up the existing V2 checkpoint before retraining."
        )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 65)
    print("       DIABETIC RETINOPATHY CLASSIFICATION")
    print("       EfficientNet-B1 Training Pipeline")
    print("=" * 65)

    print("\nDevice:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    print("\nLoading datasets...")

    train_loader, val_loader, test_loader = (
        create_dataloaders(
            manifest_path=MANIFEST_PATH,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS
        )
    )

    print("\nDataset information:")

    print(
        "Training images:",
        len(train_loader.dataset)
    )

    print(
        "Validation images:",
        len(val_loader.dataset)
    )

    print(
        "Test images:",
        len(test_loader.dataset),
        "(reserved for final evaluation)"
    )

    # --------------------------------------------------------
    # Initialize model
    # --------------------------------------------------------

    print("\nInitializing EfficientNet-B1...")

    model = build_model(
        num_classes=5,
        pretrained=True
    ).to(DEVICE)

    # --------------------------------------------------------
    # Initialize loss
    # --------------------------------------------------------

    criterion = FocalLoss(
        class_weights=CLASS_WEIGHTS.to(DEVICE),
        gamma=FOCAL_GAMMA,
        label_smoothing=LABEL_SMOOTHING
    ).to(DEVICE)

    # --------------------------------------------------------
    # Initialize optimizer
    # --------------------------------------------------------

    optimizer = build_optimizer(model)

    print("\nTraining configuration:")

    print("Architecture: EfficientNet-B1")
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("Focal gamma:", FOCAL_GAMMA)
    print("Label smoothing:", LABEL_SMOOTHING)

    # --------------------------------------------------------
    # Best checkpoint tracking
    # --------------------------------------------------------

    best_macro_f1 = -1.0
    best_val_loss = float("inf")

    best_epoch = 0

    history = []

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("TRAINING STARTED")
    print("=" * 65 + "\n")

    epoch_progress = tqdm(
        range(1, EPOCHS + 1),
        desc="Overall Training",
        unit="epoch",
        position=0,
        dynamic_ncols=True
    )

    for epoch in epoch_progress:

        # Training
        train_loss, train_accuracy = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            epoch=epoch
        )

        # Validation
        val_loss, val_accuracy, val_macro_f1 = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            epoch=epoch
        )

        # Verify model parameters
        for name, parameter in model.named_parameters():

            check_finite(
                parameter,
                f"model parameter {name}, epoch {epoch}"
            )

        # ----------------------------------------------------
        # Save epoch metrics
        # ----------------------------------------------------

        epoch_results = {

            "epoch": epoch,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "val_loss": val_loss,

            "val_accuracy": val_accuracy,

            "val_macro_f1": val_macro_f1

        }

        history.append(epoch_results)

        # ----------------------------------------------------
        # Checkpoint selection
        # ----------------------------------------------------

        is_better = (

            val_macro_f1 > best_macro_f1

            or (

                val_macro_f1 == best_macro_f1

                and val_loss < best_val_loss

            )

        )

        if is_better:

            best_macro_f1 = val_macro_f1

            best_val_loss = val_loss

            best_epoch = epoch

            torch.save({

                "epoch": epoch,

                "model_state_dict": model.state_dict(),

                "optimizer_state_dict": optimizer.state_dict(),

                "best_val_macro_f1": best_macro_f1,

                "best_val_loss": best_val_loss,

                "config": {

                    "architecture": "EfficientNet-B1",

                    "num_classes": 5,

                    "image_size": 224,

                    "batch_size": BATCH_SIZE,

                    "learning_rate": LEARNING_RATE,

                    "weight_decay": WEIGHT_DECAY,

                    "focal_gamma": FOCAL_GAMMA,

                    "label_smoothing": LABEL_SMOOTHING,

                    "seed": RANDOM_SEED

                }

            }, CHECKPOINT_PATH)

            checkpoint_status = "BEST CHECKPOINT SAVED"

        else:

            checkpoint_status = "No improvement"

        # ----------------------------------------------------
        # Save history after every epoch
        # ----------------------------------------------------

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # ----------------------------------------------------
        # Display epoch summary
        # ----------------------------------------------------

        print("\n" + "-" * 65)

        print(f"EPOCH {epoch}/{EPOCHS} SUMMARY")

        print("-" * 65)

        print(
            f"Train Loss:      {train_loss:.5f}"
        )

        print(
            f"Train Accuracy:  {train_accuracy:.4f}"
        )

        print(
            f"Validation Loss: {val_loss:.5f}"
        )

        print(
            f"Validation Acc:  {val_accuracy:.4f}"
        )

        print(
            f"Validation F1:   {val_macro_f1:.4f}"
        )

        print(
            f"Checkpoint:      {checkpoint_status}"
        )

        print("-" * 65 + "\n")

        epoch_progress.set_postfix({

            "train_loss": f"{train_loss:.4f}",

            "val_f1": f"{val_macro_f1:.4f}",

            "best_f1": f"{best_macro_f1:.4f}"

        })

    # ========================================================
    # TRAINING COMPLETED
    # ========================================================

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print("\nBest epoch:", best_epoch)

    print(
        "Best validation Macro F1:",
        f"{best_macro_f1:.5f}"
    )

    print(
        "Best validation loss:",
        f"{best_val_loss:.5f}"
    )

    print("\nSaved files:")

    print("Checkpoint:", CHECKPOINT_PATH)

    print("Training history:", HISTORY_PATH)

    print("\nTest dataset was not used during training.")

    print("=" * 65)


if __name__ == "__main__":
    main()
