
import torch


# Training split class counts, in label order 0, 1, 2, 3, 4.
TRAIN_CLASS_COUNTS = [1437, 270, 737, 142, 217]

NUM_CLASSES = 5
IMAGE_SIZE = 224
BATCH_SIZE = 16

EPOCHS = 30
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4

FOCAL_GAMMA = 2.0
LABEL_SMOOTHING = 0.05

RANDOM_SEED = 42
NUM_WORKERS = 4

# Inverse-frequency weighting, normalized to mean 1.
class_counts = torch.tensor(
    TRAIN_CLASS_COUNTS,
    dtype=torch.float32
)

CLASS_WEIGHTS = (
    class_counts.sum()
    / (NUM_CLASSES * class_counts)
)

# Training device.
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def build_optimizer(model):
    return torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
