import json
import logging
from pathlib import Path

import kagglehub
import pandas as pd
from PIL import Image, UnidentifiedImageError

from config import BASE_DIR, DATASET_NAME, METADATA_PATH


PROJECT_ROOT = BASE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP"
}

REQUIRED_COLUMNS = [
    "image", "description", "display name", "category"
]

OUTPUT_COLUMNS = [
    "product_id",
    "product_name",
    "category",
    "image_path",
    "description",
    "color",
    "gender"
]


# Common helper functions

def check_columns(df, required_columns):
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def prepare_output_path(output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


# 1. Load metadata

def load_metadata(csv_path: Path) -> pd.DataFrame:
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Metadata CSV not found: {csv_path}"
        )

    df = pd.read_csv(csv_path, low_memory=False)

    if df.empty:
        raise ValueError("Metadata CSV is empty.")

    if not any(col in df.columns for col in ["id", "product_id", "image"]):
        raise ValueError("No recognized product identifier column found.")

    logger.info("Metadata loaded: %d records", len(df))

    return df


# 2. Inspect dataset

def inspect_dataset(df: pd.DataFrame) -> dict:
    check_columns(df, REQUIRED_COLUMNS)

    report = {
        "total_records": len(df),
        "total_columns": len(df.columns),
        "total_categories": int(df["category"].nunique()),
        "missing_values": df.isnull().sum().to_dict(),
        "category_distribution": df["category"].value_counts().to_dict(),
        "duplicate_images": int(
            df["image"].dropna().duplicated().sum()
        )
    }

    logger.info(
        "Dataset inspection: %d records, %d categories",
        report["total_records"],
        report["total_categories"]
    )

    return report


# 3. Save dataset inspection report

def save_dataset_report(report: dict, output_path: Path) -> None:
    output_path = prepare_output_path(output_path)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            report, file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    logger.info("Dataset report saved: %s", output_path)


# 4. Save image validation report

def save_image_validation_report(
    validation_results: list,
    output_path: Path
) -> None:

    output_path = prepare_output_path(output_path)

    pd.DataFrame(
        validation_results,
        columns=["image", "status", "reason"]
    ).to_csv(output_path, index=False)

    logger.info("Image validation report saved: %s", output_path)


# 5. Validate an individual image

def validate_single_image(filename, image_dir):
    if pd.isna(filename):
        return False, "Missing image filename"

    filename = str(filename)
    image_name = Path(filename)

    if (
        image_name.name != filename
        or image_name.is_absolute()
        or "/" in filename
        or "\\" in filename
    ):
        return False, "Invalid image path or path traversal"

    image_path = image_dir / image_name

    expected_format = SUPPORTED_FORMATS.get(
        image_path.suffix.lower()
    )

    if expected_format is None:
        return False, "Unsupported image format"

    if not image_path.is_file():
        return False, "Image file not found"

    try:
        with Image.open(image_path) as img:
            if img.format != expected_format:
                return False, "Image format does not match extension"

            img.verify()

        # Verify that the image can be fully decoded
        with Image.open(image_path) as img:
            img.load()

        return True, "Image validated successfully"

    except Image.DecompressionBombError:
        return False, "Excessively large image"

    except (UnidentifiedImageError, OSError, ValueError):
        return False, "Invalid or corrupted image"


# 6. Validate all dataset images

def validate_images(
    df: pd.DataFrame,
    image_dir: Path,
    report_path: Path | None = None
) -> tuple[list, list]:

    image_dir = Path(image_dir)

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}"
        )

    if "image" not in df.columns:
        raise ValueError("Image column not found in metadata.")

    valid_images = []
    invalid_images = []
    validation_results = []
    validation_cache = {}

    total_images = len(df)

    for index, filename in enumerate(df["image"], start=1):

        if pd.isna(filename):
            is_valid, reason = False, "Missing image filename"

        else:
            filename = str(filename)

            # Avoid validating duplicate filenames again
            if filename not in validation_cache:
                validation_cache[filename] = validate_single_image(
                    filename, image_dir
                )

            is_valid, reason = validation_cache[filename]

        if is_valid:
            valid_images.append(filename)
            status = "valid"
        else:
            invalid_images.append(filename)
            status = "invalid"

        validation_results.append({
            "image": filename,
            "status": status,
            "reason": reason
        })

        if index % 1000 == 0 or index == total_images:
            logger.info(
                "Processed %d / %d images (%.1f%%)",
                index,
                total_images,
                index / total_images * 100
            )

    if report_path is not None:
        save_image_validation_report(
            validation_results, report_path
        )

    logger.info(
        "Validation completed: %d valid, %d invalid",
        len(valid_images),
        len(invalid_images)
    )

    return valid_images, invalid_images


# 7. Clean product metadata

def clean_metadata(
    df: pd.DataFrame,
    valid_images: list,
    report_path: Path | None = None
) -> pd.DataFrame:

    check_columns(df, ["image", "display name", "category"])

    original_count = len(df)

    # Remove records with invalid images
    cleaned_df = df[
        df["image"].isin(set(valid_images))
    ].copy()

    invalid_images_removed = original_count - len(cleaned_df)

    # Remove missing or blank metadata
    before = len(cleaned_df)

    cleaned_df = cleaned_df.dropna(
        subset=["display name", "category"]
    )

    cleaned_df = cleaned_df[
        cleaned_df["display name"].astype("string").str.strip().ne("")
        & cleaned_df["category"].astype("string").str.strip().ne("")
    ].copy()

    missing_metadata_removed = before - len(cleaned_df)

    # Remove duplicate filenames
    before = len(cleaned_df)

    cleaned_df = cleaned_df.drop_duplicates(
        subset=["image"]
    ).copy()

    duplicate_images_removed = before - len(cleaned_df)

    # Generate unique product IDs
    cleaned_df["product_id"] = cleaned_df["image"].apply(
        lambda filename: Path(str(filename)).stem
    )

    before = len(cleaned_df)

    cleaned_df = cleaned_df.drop_duplicates(
        subset=["product_id"]
    )

    duplicate_product_ids_removed = before - len(cleaned_df)

    final_count = len(cleaned_df)
    total_removed = original_count - final_count

    # Save cleaning report
    if report_path is not None:
        report_path = prepare_output_path(report_path)

        report_text = (
            "DATA CLEANING REPORT\n"
            "--------------------\n"
            f"Original Records: {original_count}\n\n"
            "Records Removed:\n"
            "----------------\n"
            f"Invalid Images: {invalid_images_removed}\n"
            f"Missing/Blank Metadata: {missing_metadata_removed}\n"
            f"Duplicate Images: {duplicate_images_removed}\n"
            f"Duplicate Product IDs: {duplicate_product_ids_removed}\n\n"
            f"Final Records: {final_count}\n"
            f"Total Records Removed: {total_removed}\n\n"
            "Cleaning Summary:\n"
            "-----------------\n"
            f"Original Dataset: {original_count}\n"
            f"Cleaned Dataset: {final_count}\n"
            f"Records Retained: {final_count}\n"
            f"Records Removed: {total_removed}\n"
        )

        report_path.write_text(report_text, encoding="utf-8")

        logger.info("Cleaning report saved: %s", report_path)

    # Rename columns and retain portable image paths
    cleaned_df = cleaned_df.rename(columns={
        "display name": "product_name",
        "image": "image_path"
    })
    if "description" not in cleaned_df.columns:
        cleaned_df["description"] = ""

    cleaned_df["description"] = cleaned_df["description"].fillna("")

    # Extract color from product name
    colors = (
        r"\b(black|white|blue|red|green|yellow|pink|brown|"
        r"grey|gray|orange|purple|beige|maroon|navy|"
        r"teal|silver|gold|cream|olive|multicolor)\b"
    )

    names = cleaned_df["product_name"].str.lower()

    cleaned_df["color"] = (
        names.str.extract(colors, expand=False)
        .replace("gray", "grey")
        .fillna("Unknown")
    )

    # Extract gender from product name
    cleaned_df["gender"] = (
        names.str.extract(
            r"\b(unisex|women|men|girls|boys)\b",
            expand=False
        ).fillna("Unknown")
    )
    logger.info(
        "Cleaning completed: %d retained, %d removed",
        final_count,
        total_removed
    )

    return cleaned_df[OUTPUT_COLUMNS].reset_index(drop=True)


# 8. Save final metadata

def save_metadata(df: pd.DataFrame, output_path: Path) -> None:

    if df.empty:
        raise ValueError("Cannot save empty metadata.")

    check_columns(df, OUTPUT_COLUMNS)

    output_path = prepare_output_path(output_path)

    df.to_csv(output_path, index=False)

    logger.info("Metadata saved: %s", output_path)
    logger.info("Total saved records: %d", len(df))


# 9. Complete dataset preparation pipeline

def prepare_dataset(
    csv_path: Path,
    image_dir: Path,
    output_path: Path
) -> pd.DataFrame:

    reports_dir = PROJECT_ROOT / "reports"

    logger.info("PRODUCT DATASET PREPARATION STARTED")

    df = load_metadata(csv_path)

    report = inspect_dataset(df)

    save_dataset_report(
        report,
        reports_dir / "dataset_report.json"
    )

    valid_images, invalid_images = validate_images(
        df,
        image_dir,
        reports_dir / "image_validation_report.csv"
    )

    cleaned_df = clean_metadata(
        df,
        valid_images,
        reports_dir / "data_cleaning_report.txt"
    )

    save_metadata(cleaned_df, output_path)

    logger.info("PRODUCT DATASET PREPARATION COMPLETED")
    logger.info("Final records: %d", len(cleaned_df))
    logger.info("Invalid images: %d", len(invalid_images))

    return cleaned_df


# Main execution

if __name__ == "__main__":

    root = Path(kagglehub.dataset_download(DATASET_NAME))

    cleaned_df = prepare_dataset(
        csv_path=root / "data.csv",
        image_dir=root / "data",
        output_path=METADATA_PATH
    )

    print("\nFinal Dataset Shape:")
    print(cleaned_df.shape)

    print("\nFinal Dataset Columns:")
    print(cleaned_df.columns.tolist())

    print("\nFirst 5 Cleaned Records:")
    print(cleaned_df.head())