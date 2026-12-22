import json
from pathlib import Path
import logging
import pandas as pd

from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
CSV_PATH = DATA_DIR / "data.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def load_metadata(csv_path: Path) -> pd.DataFrame:

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Metadata CSV not found: {csv_path}"
        )

    logger.info("Loading product metadata...")

    df = pd.read_csv(csv_path, low_memory=False)

    if df.empty:
        raise ValueError("Metadata CSV is empty.")

    id_column = next(
        (
            col for col in ["id", "product_id", "image"]
            if col in df.columns
        ),
        None
    )

    if id_column is None:
        raise ValueError(
            "No recognized product identifier column found."
        )

    logger.info("Metadata loaded successfully.")
    logger.info("Total records: %d", len(df))
    logger.info("Product identifier column: %s", id_column)

    return df


def inspect_dataset(df: pd.DataFrame) -> dict:

    logger.info("Starting dataset inspection...")

    required_columns = [
        "image",
        "description",
        "display name",
        "category"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    total_records = len(df)
    total_columns = len(df.columns)

    missing_values = df.isnull().sum().to_dict()

    total_categories = df["category"].nunique()

    category_distribution = (
        df["category"].value_counts().to_dict()
    )

    duplicate_images = df["image"].dropna().duplicated().sum()

    report = {
        "total_records": total_records,
        "total_columns": total_columns,
        "total_categories": total_categories,
        "missing_values": missing_values,
        "category_distribution": category_distribution,
        "duplicate_images": int(duplicate_images)
    }

    logger.info("Dataset inspection completed.")
    logger.info("Total records: %d", total_records)
    logger.info("Total categories: %d", total_categories)
    logger.info("Duplicate images: %d", duplicate_images)

    return report


def save_dataset_report(report: dict, output_path: Path) -> None:

    logger.info("Saving dataset report...")

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    logger.info("Dataset report saved: %s", output_path)


def save_image_validation_report(validation_results: list, output_path: Path) -> None:

    logger.info("Saving image validation report...")

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_df = pd.DataFrame(
        validation_results,
        columns=["image", "status", "reason"]
    )

    report_df.to_csv(output_path, index=False)

    logger.info("Image validation report saved: %s",output_path)


def validate_images(df: pd.DataFrame, image_dir: Path, report_path: Path | None = None) -> tuple[list, list]:

    logger.info("Starting image validation...")

    validation_results = []

    image_dir = Path(image_dir)

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}"
        )

    if "image" not in df.columns:
        raise ValueError("Image column not found in metadata.")

    valid_images = []
    invalid_images = []

    supported_formats = {
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
        ".png": "PNG",
        ".webp": "WEBP"
    }

    total_images = len(df)

    for index, filename in enumerate(df["image"], start=1):

        reason = "Image validated successfully"
        is_valid = False

        if index % 1000 == 0 or index == total_images:
            logger.info(
                "Processed %d / %d images (%.1f%%)",
                index,
                total_images,
                (index / total_images) * 100
            )

        if pd.isna(filename):
            reason = "Missing image filename"

        else:
            filename = str(filename)
            image_name = Path(filename)

            if image_name.name != filename or image_name.is_absolute():
                reason = "Invalid image path or path traversal"

            else:
                image_path = image_dir / image_name

                expected_format = supported_formats.get(
                    image_path.suffix.lower()
                )

                if expected_format is None:
                    reason = "Unsupported image format"

                elif not image_path.is_file():
                    reason = "Image file not found"

                else:
                    try:
                        with Image.open(image_path) as img:

                            if img.format != expected_format:
                                reason = "Image format does not match extension"

                            else:
                                img.verify()

                        # Fully decode image
                        if reason == "Image validated successfully":
                            with Image.open(image_path) as img:
                                img.load()

                            is_valid = True

                    except (
                        UnidentifiedImageError,
                        OSError,
                        ValueError
                    ):
                        reason = "Invalid or corrupted image"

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

    logger.info("Image validation completed.")
    logger.info("Valid images: %d", len(valid_images))
    logger.info("Invalid images: %d", len(invalid_images))

    if report_path is not None:
        save_image_validation_report(
            validation_results,
            report_path
        )

    return valid_images, invalid_images




def clean_metadata(
    df: pd.DataFrame,
    valid_images: list,
    report_path: Path | None = None
) -> pd.DataFrame:

    logger.info("Starting metadata cleaning...")

    required_columns = [
        "image",
        "display name",
        "category"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    cleaned_df = df.copy()

    original_count = len(cleaned_df)

    valid_image_set = set(valid_images)

    cleaned_df = cleaned_df[
        cleaned_df["image"].isin(valid_image_set)
    ].copy()

    after_image_validation = len(cleaned_df)

    cleaned_df = cleaned_df.dropna(
        subset=["display name", "category"]
    )

    cleaned_df = cleaned_df[
        cleaned_df["display name"].astype("string").str.strip().ne("")
        & cleaned_df["category"].astype("string").str.strip().ne("")
    ].copy()

    after_missing_metadata = len(cleaned_df)

    cleaned_df = cleaned_df.drop_duplicates(
        subset=["image"]
    )

    after_duplicate_images = len(cleaned_df)

    cleaned_df["product_id"] = cleaned_df["image"].apply(
        lambda filename: Path(str(filename)).stem
    )

    before_duplicate_ids = len(cleaned_df)

    cleaned_df = cleaned_df.drop_duplicates(
        subset=["product_id"]
    )

    final_count = len(cleaned_df)

    invalid_images_removed = original_count - after_image_validation

    missing_metadata_removed = (
        after_image_validation - after_missing_metadata
    )

    duplicate_images_removed = (
        after_missing_metadata - after_duplicate_images
    )

    duplicate_product_ids_removed = (
        before_duplicate_ids - final_count
    )

    total_removed = original_count - final_count

    if report_path is not None:

        report_text = f"""
            DATA CLEANING REPORT
            --------------------
            Original Records: {original_count}

            Records Removed:
            ----------------
            Invalid Images: {invalid_images_removed}
            Missing/Blank Metadata: {missing_metadata_removed}
            Duplicate Images: {duplicate_images_removed}
            Duplicate Product IDs: {duplicate_product_ids_removed}

            Final Records: {final_count}
            Total Records Removed: {total_removed}
            
            Cleaning Summary:
            -----------------
            Original Dataset: {original_count}
            Cleaned Dataset: {final_count}
            Records Retained: {final_count}
            Records Removed: {total_removed}
            """

        report_path = Path(report_path)
        report_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        report_path.write_text(
            report_text,
            encoding="utf-8"
        )

        logger.info("Data cleaning report saved: %s", report_path)

    cleaned_df = cleaned_df.rename(
        columns={
            "display name": "product_name",
            "image": "image_path"
        }
    )

    # 9. Select final columns
    cleaned_df = cleaned_df[
        [
            "product_id",
            "product_name",
            "category",
            "image_path"
        ]
    ].reset_index(drop=True)

    logger.info("Metadata cleaning completed.")
    logger.info("Original records: %d", original_count)
    logger.info("Clean records: %d", final_count)
    logger.info("Removed records: %d", total_removed)

    return cleaned_df


def save_metadata(df: pd.DataFrame, output_path: Path) -> None:

    logger.info("Saving cleaned metadata...")

    output_path = Path(output_path)

    if df.empty:
        raise ValueError("Cannot save empty metadata.")

    required_columns = [
        "product_id",
        "product_name",
        "category",
        "image_path"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing output columns: {missing_columns}")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_path, index=False)

    logger.info("Metadata saved successfully: %s", output_path)
    logger.info("Total saved records: %d", len(df))


def prepare_dataset(csv_path: Path, image_dir: Path, output_path: Path) -> pd.DataFrame:

    logger.info("=" * 50)
    logger.info("PRODUCT DATASET PREPARATION STARTED")
    logger.info("=" * 50)

    df = load_metadata(csv_path)

    report = inspect_dataset(df)

    save_dataset_report(
        report,
        PROJECT_ROOT / "reports" / "dataset_report.json"
    )

    valid_images, invalid_images = validate_images(df, image_dir, PROJECT_ROOT / 'reports' / 'image_validation_report.csv')

    cleaned_df = clean_metadata(df, valid_images, PROJECT_ROOT / "reports" / "data_cleaning_report.txt")

    save_metadata(cleaned_df, output_path)

    logger.info("=" * 50)
    logger.info("PRODUCT DATASET PREPARATION COMPLETED")
    logger.info("Final records: %d", len(cleaned_df))
    logger.info("Invalid images: %d", len(invalid_images))
    logger.info("=" * 50)

    return cleaned_df
    
    

if __name__ == "__main__":

    cleaned_df = prepare_dataset(
        csv_path=CSV_PATH,
        image_dir=DATA_DIR / "images",
        output_path=PROJECT_ROOT / "trained" / "metadata.csv"
    )

    print("\nFinal Dataset Shape:")
    print(cleaned_df.shape)

    print("\nFinal Dataset Columns:")
    print(cleaned_df.columns.tolist())

    print("\nFirst 5 Cleaned Records:")
    print(cleaned_df.head())
