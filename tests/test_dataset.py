
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

# Add project root to Python import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import (
    load_metadata,
    inspect_dataset,
    validate_images,
    clean_metadata,
    save_metadata,
    prepare_dataset
)


# load_metadata()
def test_load_metadata_success(tmp_path):
    csv_path = tmp_path / "data.csv"

    df = pd.DataFrame({
        "image": ["101.jpg", "102.jpg"],
        "description": ["Shirt", "Shoes"],
        "display name": ["Blue Shirt", "Black Shoes"],
        "category": ["Clothing", "Footwear"]
    })

    df.to_csv(csv_path, index=False)

    result = load_metadata(csv_path)

    assert len(result) == 2
    assert "image" in result.columns


def test_load_metadata_missing_file(tmp_path):
    csv_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_metadata(csv_path)


def test_load_metadata_empty_file(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text(
        "image,description,display name,category\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_metadata(csv_path)


def test_load_metadata_missing_identifier(tmp_path):
    csv_path = tmp_path / "data.csv"

    pd.DataFrame({
        "description": ["Shirt"],
        "category": ["Clothing"]
    }).to_csv(csv_path, index=False)

    with pytest.raises(ValueError):
        load_metadata(csv_path)


# for inspect_dataset()

def test_inspect_dataset_success():
    df = pd.DataFrame({
        "image": ["101.jpg", "102.jpg", "103.jpg"],
        "description": ["Shirt", "Shoes", "T-shirt"],
        "display name": ["Blue Shirt", "Black Shoes", "Red T-shirt"],
        "category": ["Clothing", "Footwear", "Clothing"]
    })

    report = inspect_dataset(df)

    assert report["total_records"] == 3
    assert report["total_columns"] == 4
    assert report["total_categories"] == 2
    assert report["duplicate_images"] == 0


def test_inspect_dataset_duplicates():
    df = pd.DataFrame({
        "image": ["101.jpg", "102.jpg", "101.jpg"],
        "description": ["A", "B", "C"],
        "display name": ["Shirt", "Shoes", "Shirt"],
        "category": ["Clothing", "Footwear", "Clothing"]
    })

    report = inspect_dataset(df)

    assert report["duplicate_images"] == 1


def test_inspect_dataset_missing_columns():
    df = pd.DataFrame({
        "image": ["101.jpg"],
        "category": ["Clothing"]
    })

    with pytest.raises(ValueError):
        inspect_dataset(df)


# for validate_images()

def test_validate_valid_image(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    image_path = image_dir / "test.jpg"
    Image.new("RGB", (100, 100)).save(image_path)

    df = pd.DataFrame({
        "image": ["test.jpg"]
    })

    valid, invalid = validate_images(df, image_dir)

    assert valid == ["test.jpg"]
    assert invalid == []


def test_validate_missing_image(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    df = pd.DataFrame({
        "image": ["missing.jpg"]
    })

    valid, invalid = validate_images(df, image_dir)

    assert valid == []
    assert invalid == ["missing.jpg"]


def test_validate_corrupted_image(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    image_path = image_dir / "corrupted.jpg"
    image_path.write_text("This is not a real image.")

    df = pd.DataFrame({
        "image": ["corrupted.jpg"]
    })

    valid, invalid = validate_images(df, image_dir)

    assert valid == []
    assert invalid == ["corrupted.jpg"]


def test_validate_unsupported_format(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    image_path = image_dir / "test.gif"
    Image.new("RGB", (100, 100)).save(
        image_path,
        format="GIF"
    )

    df = pd.DataFrame({
        "image": ["test.gif"]
    })

    valid, invalid = validate_images(df, image_dir)

    assert valid == []
    assert invalid == ["test.gif"]


def test_validate_missing_filename(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    df = pd.DataFrame({
        "image": [None]
    })

    valid, invalid = validate_images(df, image_dir)

    assert valid == []
    assert len(invalid) == 1
    assert pd.isna(invalid[0])


def test_validate_format_mismatch(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    # Actual image is PNG, but extension says JPG
    Image.new("RGB", (100, 100)).save(
        image_dir / "test.jpg",
        format="PNG"
    )

    df = pd.DataFrame({
        "image": ["test.jpg"]
    })

    valid, invalid = validate_images(df, image_dir)

    assert valid == []
    assert invalid == ["test.jpg"]


def test_validate_path_traversal(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    df = pd.DataFrame({
        "image": ["../outside.jpg"]
    })

    valid, invalid = validate_images(df, image_dir)

    assert valid == []
    assert invalid == ["../outside.jpg"]


def test_validate_missing_directory(tmp_path):
    image_dir = tmp_path / "missing_images"

    df = pd.DataFrame({
        "image": ["101.jpg"]
    })

    with pytest.raises(FileNotFoundError):
        validate_images(df, image_dir)


# for clean_metadata()

def test_clean_metadata_success():
    df = pd.DataFrame({
        "image": ["101.jpg", "102.jpg", "103.jpg"],
        "description": ["A", "B", "C"],
        "display name": ["Blue Shirt", "Black Shoes", "Red Shirt"],
        "category": ["Clothing", "Footwear", "Clothing"]
    })

    valid_images = ["101.jpg", "102.jpg"]

    result = clean_metadata(df, valid_images)

    assert len(result) == 2

    assert result.columns.tolist() == [
        "product_id",
        "product_name",
        "category",
        "image_path"
    ]


def test_clean_metadata_duplicates():
    df = pd.DataFrame({
        "image": ["101.jpg", "101.jpg", "102.jpg"],
        "display name": ["Shirt", "Duplicate Shirt", "Shoes"],
        "category": ["Clothing", "Clothing", "Footwear"]
    })

    result = clean_metadata(
        df,
        ["101.jpg", "102.jpg"]
    )

    assert len(result) == 2
    assert result["image_path"].is_unique


def test_clean_metadata_missing_names():
    df = pd.DataFrame({
        "image": ["101.jpg", "102.jpg"],
        "display name": ["Blue Shirt", None],
        "category": ["Clothing", "Footwear"]
    })

    result = clean_metadata(
        df,
        ["101.jpg", "102.jpg"]
    )

    assert len(result) == 1
    assert result.iloc[0]["product_name"] == "Blue Shirt"


def test_clean_metadata_missing_category():
    df = pd.DataFrame({
        "image": ["101.jpg", "102.jpg"],
        "display name": ["Blue Shirt", "Black Shoes"],
        "category": ["Clothing", None]
    })

    result = clean_metadata(
        df,
        ["101.jpg", "102.jpg"]
    )

    assert len(result) == 1
    assert result.iloc[0]["category"] == "Clothing"


def test_clean_metadata_duplicate_product_ids():
    df = pd.DataFrame({
        "image": ["101.jpg", "101.png", "102.jpg"],
        "display name": ["Shirt A", "Shirt B", "Shoes"],
        "category": ["Clothing", "Clothing", "Footwear"]
    })

    result = clean_metadata(
        df,
        ["101.jpg", "101.png", "102.jpg"]
    )

    assert result["product_id"].is_unique
    assert len(result) == 2

# for save_metadata()
def test_save_metadata_success(tmp_path):
    df = pd.DataFrame({
        "product_id": ["101", "102"],
        "product_name": ["Blue Shirt", "Black Shoes"],
        "category": ["Clothing", "Footwear"],
        "image_path": ["101.jpg", "102.jpg"]
    })

    output_path = tmp_path / "trained" / "metadata.csv"

    save_metadata(df, output_path)

    assert output_path.is_file()

    saved_df = pd.read_csv(output_path)

    assert len(saved_df) == 2
    assert saved_df.columns.tolist() == df.columns.tolist()


def test_save_metadata_empty(tmp_path):
    df = pd.DataFrame()

    output_path = tmp_path / "metadata.csv"

    with pytest.raises(ValueError):
        save_metadata(df, output_path)


def test_save_metadata_missing_columns(tmp_path):
    df = pd.DataFrame({
        "product_id": ["101"],
        "product_name": ["Blue Shirt"]
    })

    output_path = tmp_path / "metadata.csv"

    with pytest.raises(ValueError):
        save_metadata(df, output_path)



def test_prepare_dataset_success(tmp_path):
    data_dir = tmp_path / "data"
    image_dir = data_dir / "images"

    image_dir.mkdir(parents=True)

    Image.new("RGB", (100, 100)).save(
        image_dir / "101.jpg"
    )

    Image.new("RGB", (100, 100)).save(
        image_dir / "102.png"
    )

    csv_path = data_dir / "data.csv"

    df = pd.DataFrame({
        "image": ["101.jpg", "102.png"],
        "description": ["Shirt", "Shoes"],
        "display name": ["Blue Shirt", "Black Shoes"],
        "category": ["Clothing", "Footwear"]
    })

    df.to_csv(csv_path, index=False)

    output_path = tmp_path / "trained" / "metadata.csv"

    result = prepare_dataset(
        csv_path=csv_path,
        image_dir=image_dir,
        output_path=output_path
    )

    assert len(result) == 2
    assert output_path.is_file()
    assert result["product_id"].is_unique
