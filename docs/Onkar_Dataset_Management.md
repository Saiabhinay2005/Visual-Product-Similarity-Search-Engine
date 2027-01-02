# Dataset Management and Image Input Validation

Project: Visual Product Similarity Search Engine  
Module Owner: Onkar  
Modules: [dataset.py](../backend/preprocessing/dataset.py), [image_input.py](../backend/preprocessing/image_input.py)

## 1. Overview

This document describes the dataset management and image input validation modules developed for the Visual Product Similarity Search Engine.

My responsibilities include:

- Loading and inspecting product metadata.
- Validating dataset images.
- Cleaning product metadata.
- Generating dataset and cleaning reports.
- Validating uploaded images and image URLs.
- Downloading and loading images safely.
- Writing and executing unit tests for both modules.

## 2. Dataset Information

Input metadata: [data/data.csv](../data/data.csv)

Image directory: `data/images/` (local). The application also accepts `data/data/` or a KaggleHub dataset directory.

Original dataset inspection results:

| Metric | Result |
| --- | ---: |
| Total records | 44,441 |
| Total categories | 142 |
| Duplicate images detected | 0 |
| Valid images | 44,441 |
| Invalid images | 0 |

The original duplicate check counted repeated filenames. The later [duplicate-aware evaluation](../benchmark/duplicate_aware/REPORT.md) checked file bytes and found identical photographs under different filenames. The original counts below describe metadata cleaning.

## 3. Dataset Cleaning (dataset.py)

The dataset management module performs the following operations:

1. Loads metadata from a CSV file.
2. Checks required metadata columns.
3. Inspects dataset statistics and missing values.
4. Validates image files against their filenames and actual formats.
5. Removes records with invalid images or missing/blank metadata.
6. Removes duplicate image entries and duplicate product IDs.
7. Generates cleaning reports.
8. Saves the cleaned metadata.

### Cleaning Results

| Cleaning condition | Records removed |
| --- | ---: |
| Invalid images | 0 |
| Missing/blank metadata | 7 |
| Duplicate images | 0 |
| Duplicate product IDs | 0 |
| Total removed | 7 |

Original records: 44,441  
Final records: 44,434  
Records retained: 99.984%

All 44,441 image files passed validation. Seven records were removed because of missing or blank metadata.

## 4. Image Validation

The image validation process checks:

- Supported extensions: JPG, JPEG, PNG and WEBP.
- Whether the image file exists.
- Whether the file is inside the permitted image directory.
- Whether the actual image format matches its extension.
- Whether the image can be verified and fully decoded.
- Whether the image is corrupted or invalid.

The validation results are saved in a CSV report.

## 5. Generated Output Files

| File | Purpose |
| --- | --- |
| [outputs/metadata.csv](../outputs/metadata.csv) | Final cleaned product metadata (originally `trained/metadata.csv`) |
| reports/dataset_report.json | Dataset inspection statistics |
| reports/image_validation_report.csv | Image validation results |
| reports/data_cleaning_report.txt | Metadata cleaning summary |

### Final Metadata Columns

The current metadata contains `product_id`, `product_name`, `category`, `image_path`, `description`, `color` and `gender`. The `image_path` field stores only the filename, such as `3238.jpg`, so downstream modules can resolve it against the local image directory.

## 6. Image Input Validation (image_input.py)

The image input module supports image uploads and image URLs.

### Implemented Functions

validate_image_file(file_obj)

Validates uploaded image files, including file size, format, dimensions and image integrity.

validate_image_url(url)

Checks URL validity, HTTP/HTTPS scheme, credentials, localhost and private IP restrictions.

download_image(url)

Downloads images from URLs with timeout, redirect limits and download-size checks. It validates the downloaded image before returning it.

load_image(source)

Loads an image from the supported input source.

### Security and Validation Rules

- Supported formats: JPEG, PNG and WEBP.
- Maximum file size: 10 MB.
- Maximum image dimensions: 25 million pixels.
- HTTP and HTTPS URLs only.
- Rejects localhost and private/non-public IP addresses.
- Limits redirects and validates redirect destinations.
- Checks actual image content rather than trusting the filename or URL extension.

**Security note:** DNS checks help prevent requests to private addresses, but complete protection against DNS rebinding requires additional connection-level controls or a controlled outbound proxy.

## 7. Unit Testing

The original module tests are listed below under their historical filenames. The integrated suite now includes the dataset and image-input checks in [tests/test_project.py](../tests/test_project.py).

| Test file | Tests passed |
| --- | ---: |
| tests/test_dataset.py | 24 |
| tests/test_image_input.py | 22 |
| Total | 46 |

Original module test result: 46 passed, 0 failed.

## 8. Integration with Other Modules

The [embedding utilities](../backend/feature_extraction/embeddings.py) use `outputs/metadata.csv` to locate product images. The [FastAPI application](../backend/app.py) uses the image input module to validate uploads and public image URLs before further processing.

This module does not perform feature extraction, embeddings generation, FAISS indexing or similarity search.

## 9. Conclusion

The dataset management and image input validation modules have been implemented and tested successfully.

The full dataset run processed 44,441 records, validated all images successfully, and generated a cleaned metadata file containing 44,434 records.

All 46 original module tests passed successfully.
