from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont
import math

# Run from anywhere inside the project. The expected structure is:
# project/
#   data/processed/split_manifest.csv
#   reports/diagnostics_v2/validation_predictions.csv
#   reports/diagnostics_v2/...
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = (
    PROJECT_ROOT / "reports" / "diagnostics_v2" / "validation_predictions.csv"
)
MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "split_manifest.csv"
)
OUTPUT_DIR = (
    PROJECT_ROOT / "reports" / "diagnostics_v2" / "visual_error_review"
)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]

COLUMNS = 4
ROWS_PER_PAGE = 4
CELL_W = 360
CELL_H = 300
IMAGE_W = 340
IMAGE_H = 220


def resolve_image_path(raw_path):
    """Resolve absolute or project-relative paths from the manifest."""
    path = Path(str(raw_path))

    candidates = [path] if path.is_absolute() else [
        PROJECT_ROOT / path,
        PROJECT_ROOT / "data" / path,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def load_font(size=16):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main():
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Predictions CSV not found: {PREDICTIONS_PATH}\n"
            "Run diagnose_v2.py first."
        )

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Split manifest not found: {MANIFEST_PATH}")

    predictions = pd.read_csv(PREDICTIONS_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)

    required_prediction_cols = {
        "id_code", "true_class", "predicted_class", "correct"
    }
    required_manifest_cols = {"id_code", "image_path", "split"}

    if not required_prediction_cols.issubset(predictions.columns):
        raise ValueError(
            f"Predictions CSV must contain: {required_prediction_cols}"
        )

    if not required_manifest_cols.issubset(manifest.columns):
        raise ValueError(
            f"Manifest CSV must contain: {required_manifest_cols}"
        )

    # Only validation rows are eligible for this review.
    validation_manifest = manifest[
        manifest["split"] == "validation"
    ].copy()

    image_lookup = {
        str(row["id_code"]): row["image_path"]
        for _, row in validation_manifest.iterrows()
    }

    errors = predictions[
        predictions["correct"].astype(str).str.lower().isin(["false", "0"])
    ].copy()

    if "confidence" not in errors.columns:
        probability_columns = [f"prob_{i}" for i in range(5)]
        errors["confidence"] = errors[probability_columns].max(axis=1)

    errors = errors.sort_values("confidence", ascending=False).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    font = load_font(15)
    small_font = load_font(13)

    missing = []
    review_rows = []

    # Create contact sheets in groups of 16, ranked by confidence.
    total_pages = math.ceil(len(errors) / (COLUMNS * ROWS_PER_PAGE))

    for page_index in range(total_pages):
        start = page_index * COLUMNS * ROWS_PER_PAGE
        end = min(start + COLUMNS * ROWS_PER_PAGE, len(errors))
        page_errors = errors.iloc[start:end]

        sheet = Image.new(
            "RGB",
            (COLUMNS * CELL_W, ROWS_PER_PAGE * CELL_H + 60),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (20, 15),
            f"V2 validation errors — confidence-ranked cases "
            f"{start + 1} to {end}",
            fill="black",
            font=load_font(22),
        )

        for local_index, (_, row) in enumerate(page_errors.iterrows()):
            global_index = start + local_index
            image_id = str(row["id_code"])
            raw_path = image_lookup.get(image_id)

            if raw_path is None:
                missing.append({
                    "id_code": image_id,
                    "reason": "ID not found in validation split manifest",
                })
                continue

            image_path = resolve_image_path(raw_path)
            if image_path is None:
                missing.append({
                    "id_code": image_id,
                    "reason": f"Image file not found: {raw_path}",
                })
                continue

            try:
                image = Image.open(image_path).convert("RGB")
                image = ImageOps.fit(
                    image,
                    (IMAGE_W, IMAGE_H),
                    method=Image.Resampling.LANCZOS,
                )
            except Exception as exc:
                missing.append({
                    "id_code": image_id,
                    "reason": f"Could not open image: {exc}",
                })
                continue

            col = local_index % COLUMNS
            row_in_page = local_index // COLUMNS
            x = col * CELL_W + 10
            y = 55 + row_in_page * CELL_H

            sheet.paste(image, (x, y))

            confidence = float(row["confidence"])
            actual = str(row["true_class"])
            predicted = str(row["predicted_class"])

            draw.text(
                (x, y + IMAGE_H + 5),
                f"{global_index + 1}. {image_id}",
                fill="black",
                font=font,
            )
            draw.text(
                (x, y + IMAGE_H + 28),
                f"Actual: {actual}",
                fill="black",
                font=small_font,
            )
            draw.text(
                (x, y + IMAGE_H + 48),
                f"Predicted: {predicted} ({confidence:.1%})",
                fill="black",
                font=small_font,
            )

            review_rows.append({
                "rank": global_index + 1,
                "id_code": image_id,
                "image_path": str(image_path),
                "true_class": actual,
                "predicted_class": predicted,
                "confidence": confidence,
            })

        output_path = OUTPUT_DIR / f"v2_error_contact_sheet_{page_index + 1}.png"
        sheet.save(output_path)
        print("Saved:", output_path)

    if review_rows:
        pd.DataFrame(review_rows).to_csv(
            OUTPUT_DIR / "reviewed_image_paths.csv",
            index=False,
        )

    pd.DataFrame(missing).to_csv(
        OUTPUT_DIR / "missing_images.csv",
        index=False,
    )

    print("\nFinished.")
    print("Misclassified validation samples:", len(errors))
    print("Images found:", len(review_rows))
    print("Images missing/unreadable:", len(missing))
    print("Output directory:", OUTPUT_DIR)
    print("No model training or test-set evaluation was performed.")


if __name__ == "__main__":
    main()
