from __future__ import annotations

import base64
from datetime import datetime, timezone
import io
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DATA_DIR = PROJECT_ROOT / "src" / "data"
SRC_MODELS_DIR = PROJECT_ROOT / "src" / "models"

if str(SRC_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DATA_DIR))
if str(SRC_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_MODELS_DIR))

from gradcam import GradCAM, create_overlay, tensor_to_rgb  # noqa: E402
from model import NUM_CLASSES, build_model  # noqa: E402
from preprocessing import IMAGE_SIZE, preprocess_image  # noqa: E402

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative",
]

CLASS_DESCRIPTIONS = {
    0: "No visible signs of diabetic retinopathy",
    1: "Mild non-proliferative diabetic retinopathy",
    2: "Moderate non-proliferative diabetic retinopathy",
    3: "Severe non-proliferative diabetic retinopathy",
    4: "Proliferative diabetic retinopathy",
}

DEFAULT_CHECKPOINT_RELATIVE = Path("checkpoints") / "v2_best_model.pth"
FALLBACK_CHECKPOINT_RELATIVE = Path("checkpoints") / "best_model.pth"


def _encode_png_data_uri(image_array: np.ndarray) -> str:
    """Encode an RGB or RGBA uint8 NumPy array into a PNG base64 data URI."""
    if image_array.ndim == 3 and image_array.shape[2] == 3:
        encoded_source = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    elif image_array.ndim == 3 and image_array.shape[2] == 4:
        encoded_source = cv2.cvtColor(image_array, cv2.COLOR_RGBA2BGRA)
    else:
        raise ValueError("Expected an RGB or RGBA image array.")

    success, buffer = cv2.imencode(".png", encoded_source)
    if not success:
        raise RuntimeError("Failed to encode image to PNG.")

    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_heatmap_images(
    image_tensor: torch.Tensor, cam: np.ndarray
) -> dict[str, str]:
    """Generate preprocessed image, Jet Grad-CAM heatmap, alpha heatmap, and overlay."""
    preprocessed_rgb = tensor_to_rgb(image_tensor)
    preprocessed_uint8 = (preprocessed_rgb * 255).clip(0, 255).astype(np.uint8)

    cam_uint8 = (cam * 255).clip(0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # RGBA heatmap whose transparency scales with Grad-CAM intensity so the
    # frontend can overlay it smoothly over the original high-resolution fundus.
    alpha_channel = np.clip(cam * 220.0, 0, 220).astype(np.uint8)
    alpha_channel[cam < 0.08] = 0
    heatmap_rgba = np.dstack([heatmap_rgb, alpha_channel])

    overlay_rgb = create_overlay(preprocessed_rgb, cam)

    return {
        "preprocessed_image": _encode_png_data_uri(preprocessed_uint8),
        "gradcam_heatmap": _encode_png_data_uri(heatmap_rgb),
        "gradcam_alpha_heatmap": _encode_png_data_uri(heatmap_rgba),
        "gradcam_overlay": _encode_png_data_uri(overlay_rgb),
    }


def discover_checkpoints() -> list[dict[str, Any]]:
    """Locate available trained PyTorch checkpoints without modifying them."""
    candidates = [
        PROJECT_ROOT / "checkpoints" / "v2_best_model.pth",
        PROJECT_ROOT / "checkpoints" / "best_model.pth",
        PROJECT_ROOT / "models" / "checkpoints" / "efficientnet_b1_best.pth",
    ]
    # Also pick up any additional .pth files placed into checkpoints/ later.
    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    if checkpoints_dir.exists():
        for extra in sorted(checkpoints_dir.glob("*.pth")):
            if extra not in candidates:
                candidates.append(extra)

    found: list[dict[str, Any]] = []
    for path in candidates:
        if path.exists() and path.is_file():
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            found.append(
                {
                    "id": path.name,
                    "name": path.name,
                    "relative_path": rel,
                    "size_bytes": path.stat().st_size,
                }
            )
    return found


class RetinaInferenceEngine:
    """Thread-safe inference & Grad-CAM wrapper around the trained EfficientNet-B1 model."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        self._model: torch.nn.Module | None = None
        self._active_checkpoint_path: Path | None = None
        self._checkpoint_meta: dict[str, Any] = {}

    def resolve_checkpoint_path(self, checkpoint_name: str | None = None) -> Path:
        available = discover_checkpoints()
        if not available:
            raise FileNotFoundError(
                "No model checkpoints found in checkpoints/ or models/checkpoints/."
            )

        if checkpoint_name:
            for item in available:
                if (
                    checkpoint_name == item["id"]
                    or checkpoint_name == item["relative_path"]
                ):
                    return PROJECT_ROOT / item["relative_path"]
            raise FileNotFoundError(f"Requested checkpoint '{checkpoint_name}' was not found.")

        env_ckpt = os.getenv("RETINASENSE_CHECKPOINT")
        if env_ckpt:
            env_path = Path(env_ckpt)
            if not env_path.is_absolute():
                env_path = PROJECT_ROOT / env_path
            if env_path.exists():
                return env_path
            raise FileNotFoundError(
                f"RETINASENSE_CHECKPOINT path does not exist: {env_path}"
            )

        default_path = PROJECT_ROOT / DEFAULT_CHECKPOINT_RELATIVE
        if default_path.exists():
            return default_path

        fallback_path = PROJECT_ROOT / FALLBACK_CHECKPOINT_RELATIVE
        if fallback_path.exists():
            return fallback_path

        return PROJECT_ROOT / available[0]["relative_path"]

    def load_checkpoint(self, checkpoint_name: str | None = None) -> dict[str, Any]:
        target_path = self.resolve_checkpoint_path(checkpoint_name)

        with self._lock:
            if (
                self._model is not None
                and self._active_checkpoint_path == target_path
            ):
                return self._checkpoint_meta

            try:
                checkpoint = torch.load(
                    target_path,
                    map_location=self.device,
                    weights_only=True,
                )
            except Exception:
                checkpoint = torch.load(
                    target_path,
                    map_location=self.device,
                    weights_only=False,
                )

            if "model_state_dict" not in checkpoint:
                raise KeyError(
                    f"Checkpoint {target_path.name} does not contain 'model_state_dict'."
                )

            model = build_model(num_classes=NUM_CLASSES, pretrained=False).to(
                self.device
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()

            epoch = checkpoint.get("epoch")
            config = checkpoint.get("config", {})
            version_tag = (
                f"{target_path.name} (Epoch {epoch})"
                if epoch is not None
                else target_path.name
            )

            self._model = model
            self._active_checkpoint_path = target_path
            self._checkpoint_meta = {
                "architecture": config.get("architecture", "EfficientNet-B1"),
                "checkpoint_name": target_path.name,
                "checkpoint_relative_path": target_path.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
                "model_version": version_tag,
                "epoch": int(epoch) if epoch is not None else None,
                "num_classes": NUM_CLASSES,
                "input_dimensions": [IMAGE_SIZE[0], IMAGE_SIZE[1]],
                "preprocessing": "LAB CLAHE (clipLimit=2.0, tileGridSize=8x8) + Resize(224x224, INTER_AREA) + ImageNet normalization",
                "device": str(self.device),
            }
            return self._checkpoint_meta

    def get_status(self) -> dict[str, Any]:
        if self._model is None:
            self.load_checkpoint()

        return {
            "status": "ready",
            **self._checkpoint_meta,
            "gradcam_supported": True,
            "available_checkpoints": discover_checkpoints(),
        }

    def predict(
        self,
        image_bytes: bytes,
        file_extension: str,
        include_gradcam: bool = True,
        checkpoint_name: str | None = None,
    ) -> dict[str, Any]:
        # Validate image integrity and record original dimensions before preprocessing.
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(image_bytes)) as img:
                original_width, original_height = img.size
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("Invalid or corrupted image file.") from exc

        if checkpoint_name:
            self.load_checkpoint(checkpoint_name)
        elif self._model is None:
            self.load_checkpoint()

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                suffix=file_extension, delete=False
            ) as tmp_file:
                tmp_file.write(image_bytes)
                tmp_path = Path(tmp_file.name)

            # Reuse the exact frozen preprocessing pipeline from src/data/preprocessing.py
            image_tensor = preprocess_image(tmp_path)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        image_batch = image_tensor.unsqueeze(0).to(self.device)

        with self._lock:
            assert self._model is not None
            model = self._model
            model.eval()

            start_time = time.perf_counter()

            if include_gradcam:
                target_layer = model.features[-1]
                gradcam = GradCAM(model, target_layer)
                try:
                    # First forward pass without grad to identify the predicted class
                    with torch.no_grad():
                        logits = model(image_batch)
                        if not torch.isfinite(logits).all():
                            raise FloatingPointError(
                                "Non-finite logits produced during inference."
                            )
                        probs_tensor = torch.softmax(logits, dim=1)[0]
                        predicted_class = int(torch.argmax(probs_tensor).item())

                    # Second pass with gradients enabled for the predicted class Grad-CAM
                    with torch.enable_grad():
                        _, cam = gradcam.generate(image_batch, predicted_class)
                finally:
                    gradcam.close()
                    model.zero_grad(set_to_none=True)
            else:
                with torch.no_grad():
                    logits = model(image_batch)
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError(
                            "Non-finite logits produced during inference."
                        )
                    probs_tensor = torch.softmax(logits, dim=1)[0]
                    predicted_class = int(torch.argmax(probs_tensor).item())
                    cam = None

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            inference_time_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

            probabilities_list = [
                float(p) for p in probs_tensor.detach().cpu().numpy().tolist()
            ]
            confidence = float(probabilities_list[predicted_class])

            visuals: dict[str, str | None] = {
                "preprocessed_image": None,
                "gradcam_heatmap": None,
                "gradcam_alpha_heatmap": None,
                "gradcam_overlay": None,
            }
            if include_gradcam and cam is not None:
                visuals = _build_heatmap_images(image_tensor, cam)

            meta = dict(self._checkpoint_meta)

        return {
            "predicted_class": predicted_class,
            "predicted_label": CLASS_NAMES[predicted_class],
            "severity_description": CLASS_DESCRIPTIONS[predicted_class],
            "confidence": confidence,
            "probabilities": [
                {
                    "class_id": idx,
                    "label": CLASS_NAMES[idx],
                    "description": CLASS_DESCRIPTIONS[idx],
                    "probability": prob,
                }
                for idx, prob in enumerate(probabilities_list)
            ],
            "model_architecture": meta["architecture"],
            "model_version": meta["model_version"],
            "checkpoint_name": meta["checkpoint_name"],
            "checkpoint_epoch": meta["epoch"],
            "input_dimensions": meta["input_dimensions"],
            "original_dimensions": [original_width, original_height],
            "preprocessing": meta["preprocessing"],
            "device": meta["device"],
            "inference_time_ms": inference_time_ms,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "gradcam_available": bool(include_gradcam and visuals["gradcam_overlay"]),
            **visuals,
        }


engine = RetinaInferenceEngine()
