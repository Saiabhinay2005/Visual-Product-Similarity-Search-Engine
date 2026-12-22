"""
preprocess.py - prepares the Kaggle fashion dataset for our visual search engine.

Dataset: https://www.kaggle.com/datasets/nirmalsankalana/fashion-product-text-images-dataset
  - data.csv      : one row per product (image file name, product name,
                    description, category)
  - data/<id>.jpg : one photo per product

WHY WE PREPROCESS
  Our search engine works like this:
     photo -> ResNet50 -> vector of numbers (embedding) -> FAISS finds similar vectors
  ResNet50 expects clean 224x224 RGB images, and FAISS only stores vectors
  (no names, no prices). So this script:
     1. downloads the dataset
     2. removes bad rows (missing / broken / duplicate images)
     3. turns every photo into a 224x224 square image
     4. cleans the text (names, descriptions, categories)
     5. splits the data into train / val / test
     6. saves metadata.csv, products.json and report.txt

HOW TO RUN
    pip install pandas numpy pillow kagglehub
    python preprocess.py --out prepared --limit 500   # quick test on 500 products
    python preprocess.py --out prepared               # full dataset
    python preprocess.py --root path/to/dataset --out prepared   # already downloaded

OUTPUT (inside the --out folder)
    images/<id>.jpg   224x224 images, ready for ResNet50
    metadata.csv      cleaned table, one row per usable product
    products.json     row i  <->  vector i in the FAISS index (used by FastAPI)
    report.txt        what was removed and why, how many products per category
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------
import argparse          # reads options typed on the command line (--out, --limit ...)
import hashlib           # makes a "fingerprint" (MD5) of a file to spot duplicates
import html              # turns HTML codes like &amp; back into normal characters
import json              # writes products.json
import re                # regular expressions: find patterns in text (HTML tags, spaces)
import unicodedata       # fixes odd unicode characters (fancy quotes, full-width letters)
from pathlib import Path # easy, cross-platform file paths (works on Windows and Linux)

import numpy as np                                   # fast number arrays (used for the split)
import pandas as pd                                  # tables: read/clean/write CSV
from PIL import Image, ImageOps, UnidentifiedImageError  # Pillow: open/resize images


# ===========================================================================
# STEP 1 - DOWNLOAD / LOCATE THE DATASET
# ===========================================================================
KAGGLE_DATASET = "nirmalsankalana/fashion-product-text-images-dataset"


def download_dataset():
    """Download the dataset from Kaggle and return the folder it was saved in.

    kagglehub caches the download, so the ~4 GB file is only downloaded the
    first time. Later runs reuse the saved copy.
    """
    try:
        import kagglehub
    except ImportError:
        raise SystemExit("Run: pip install kagglehub   (or pass --root to a downloaded copy)")
    print(f"Downloading {KAGGLE_DATASET} (about 4 GB, first time only)...")
    return Path(kagglehub.dataset_download(KAGGLE_DATASET))


def locate_files(root):
    """Find data.csv and the images folder anywhere inside `root`.

    Downloads sometimes add extra sub-folders, so instead of assuming an
    exact path we search for them.
    """
    # rglob("*.csv") = search every sub-folder for CSV files.
    # Sort so a file named exactly "data.csv" comes first.
    csvs = sorted(root.rglob("*.csv"), key=lambda p: (p.name != "data.csv", len(p.parts)))
    if not csvs:
        raise SystemExit(f"No CSV found under {root}")
    csv = csvs[0]

    # Images normally sit in a "data" folder next to the CSV.
    img_dir = csv.parent / "data"
    if not img_dir.is_dir():
        # If not, use the folder of the first .jpg we can find.
        jpg = next(root.rglob("*.jpg"), None)
        if jpg is None:
            raise SystemExit(f"No .jpg images found under {root}")
        img_dir = jpg.parent
    return csv, img_dir


def find_col(df, override, keywords):
    """Pick the CSV column whose name contains one of `keywords`.

    We don't hard-code column names, so the script still works if the CSV
    calls a column "image" or "filename" or "image_id".
    `override` lets you force a column with --image-col etc.
    """
    if override:
        return override
    for kw in keywords:
        for c in df.columns:
            if kw in c.lower():
                return c
    return None


# ===========================================================================
# STEP 2 - TEXT CLEANING HELPERS
# ===========================================================================
# Product descriptions were scraped from a website, so they contain HTML
# like "<p>Soft <b>cotton</b>&nbsp;shirt</p>". We want: "Soft cotton shirt".
TAG_RE = re.compile(r"<[^>]+>")   # matches anything between < and >, i.e. an HTML tag
SPACE_RE = re.compile(r"\s+")     # matches one or more spaces/tabs/newlines


def clean_text(s):
    """Remove HTML, fix unicode and squash extra spaces."""
    if not isinstance(s, str):        # empty cells in pandas are NaN (a float), not text
        return ""
    s = html.unescape(s)              # "&amp;" -> "&", "&nbsp;" -> space
    s = TAG_RE.sub(" ", s)            # delete HTML tags
    s = unicodedata.normalize("NFKC", s)  # unify odd characters
    s = SPACE_RE.sub(" ", s).strip()  # "a    b  " -> "a b"
    return s


def clean_category(s):
    """Clean a category and give it one consistent capitalisation.

    Without this, "apparel", "Apparel " and "APPAREL" would count as three
    different categories in our filters.
    """
    s = clean_text(s)
    return s.title() if s else "Unknown"


# ===========================================================================
# STEP 3 - IMAGE HELPERS
# ===========================================================================
def load_and_resize(path, size, pad_color=(255, 255, 255)):
    """Open one photo and turn it into a `size` x `size` RGB image.

    Returns (new_image, (original_width, original_height)).
    """
    with Image.open(path) as im:
        # Phone photos store rotation in hidden EXIF data. Apply it so the
        # image is the right way up.
        im = ImageOps.exif_transpose(im)

        # ResNet50 needs exactly 3 colour channels (RGB).
        # Transparent images (RGBA/P) are placed on a white background first,
        # otherwise transparent areas would turn black.
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, pad_color)
            bg.paste(im, mask=im.split()[-1])   # last channel = transparency
            im = bg
        else:
            im = im.convert("RGB")              # grayscale / CMYK -> RGB

        # Make the image square by adding white borders (padding).
        # We pad instead of cropping so long items (dresses, shoes) are not
        # cut off. White matches the product photos' white background.
        w, h = im.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), pad_color)
        canvas.paste(im, ((side - w) // 2, (side - h) // 2))   # centre it

        # Shrink to 224x224, the input size ResNet50 was trained on.
        return canvas.resize((size, size), Image.Resampling.BICUBIC), (w, h)


def file_md5(path, chunk=1 << 20):
    """Return an MD5 fingerprint of a file.

    Two files with the same fingerprint are byte-for-byte identical, so we
    can drop exact duplicate photos. Reads 1 MB at a time to save memory.
    """
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ===========================================================================
# STEP 5 - TRAIN / VALIDATION / TEST SPLIT (NumPy only, no scikit-learn)
# ===========================================================================
def stratified_split(labels, val=0.1, test=0.1, seed=42):
    """Give every row the label "train", "val" or "test" (80/10/10).

    "Stratified" means we split each category separately, so every split
    has the same mix of categories (e.g. 30% shoes in train AND in test).
    The fixed seed makes the split the same every time you run the script.
    """
    rng = np.random.default_rng(seed)
    split = np.empty(len(labels), dtype=object)
    labels = np.asarray(labels)
    for lab in np.unique(labels):                 # loop over each category
        idx = np.flatnonzero(labels == lab)       # row numbers in this category
        rng.shuffle(idx)                          # random order
        n_test = int(round(len(idx) * test))
        n_val = int(round(len(idx) * val))
        split[idx[:n_test]] = "test"
        split[idx[n_test:n_test + n_val]] = "val"
        split[idx[n_test + n_val:]] = "train"
    return split


# ===========================================================================
# MAIN - runs all the steps in order
# ===========================================================================
def main():
    # ---- Command-line options ---------------------------------------------
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="folder with the dataset; omit to download from Kaggle")
    ap.add_argument("--out", required=True, help="folder to write results into")
    ap.add_argument("--size", type=int, default=224, help="224 for ResNet50")
    ap.add_argument("--min-side", type=int, default=64, help="drop images smaller than this")
    ap.add_argument("--min-per-class", type=int, default=10, help="merge rarer categories into 'Other'")
    ap.add_argument("--image-col"); ap.add_argument("--name-col")
    ap.add_argument("--desc-col"); ap.add_argument("--cat-col")
    ap.add_argument("--limit", type=int, help="process only N rows (quick test)")
    args = ap.parse_args()

    # ---- STEP 1: download (or use local copy) and find the files -----------
    root = Path(args.root) if args.root else download_dataset()
    csv_path, img_dir = locate_files(root)
    out = Path(args.out)
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)     # create output folders
    report = [f"CSV: {csv_path}", f"Images: {img_dir}"]   # lines for report.txt

    # Load the CSV into a pandas DataFrame (a table in memory).
    df = pd.read_csv(csv_path)
    if args.limit:
        df = df.head(args.limit)                   # keep only the first N rows
    report.append(f"Rows in data.csv: {len(df)}")
    report.append(f"Columns: {list(df.columns)}")

    # Work out which column holds what.
    img_col = find_col(df, args.image_col, ["image", "file", "img", "id"])
    name_col = find_col(df, args.name_col, ["display", "name", "title"])
    desc_col = find_col(df, args.desc_col, ["desc"])
    cat_col = find_col(df, args.cat_col, ["category", "categ", "article", "type"])
    report.append(f"Using image={img_col} name={name_col} desc={desc_col} category={cat_col}")
    if img_col is None:
        raise SystemExit("Could not find the image column; pass --image-col")

    # ---- STEP 2a: clean the text columns -----------------------------------
    # .map(f) runs function f on every cell of the column.
    df["name"] = df[name_col].map(clean_text) if name_col else ""
    df["description"] = df[desc_col].map(clean_text) if desc_col else ""
    df["category"] = df[cat_col].map(clean_category) if cat_col else "Unknown"
    # One combined text field, handy for keyword search/filters later.
    df["text"] = (df["name"] + ". " + df["category"] + ". " + df["description"]).str.strip(". ")

    # ---- STEP 2b: connect each row to its image file -----------------------
    def to_path(v):
        v = str(v).strip()
        if not v.lower().endswith((".jpg", ".jpeg", ".png")):
            v += ".jpg"                            # "10000" -> "10000.jpg"
        return img_dir / Path(v).name
    df["src_path"] = df[img_col].map(to_path)
    df["id"] = df["src_path"].map(lambda p: p.stem)   # "10000.jpg" -> "10000"

    # Remove rows that point to the same product id twice.
    n0 = len(df)
    df = df.drop_duplicates(subset="id")
    report.append(f"Dropped duplicate ids: {n0 - len(df)}")

    # Remove rows whose image file does not exist (would crash ResNet later).
    exists = df["src_path"].map(Path.exists)
    report.append(f"Dropped rows with missing image file: {(~exists).sum()}")
    df = df[exists].copy()

    # ---- STEP 3: open, check, resize and save every image -------------------
    # For each row we record: keep it or not, its fingerprint, original size.
    keep, hashes, orig_w, orig_h = [], [], [], []
    bad, small = 0, 0
    for i, row in enumerate(df.itertuples(index=False)):
        try:
            im, (w, h) = load_and_resize(row.src_path, args.size)
        except (UnidentifiedImageError, OSError, ValueError):
            # File exists but is not a valid image (corrupt/half-downloaded).
            bad += 1; keep.append(False); hashes.append(None); orig_w.append(0); orig_h.append(0)
            continue
        if min(w, h) < args.min_side:
            # Tiny thumbnails give poor embeddings, so we skip them.
            small += 1; keep.append(False); hashes.append(None); orig_w.append(w); orig_h.append(h)
            continue
        im.save(img_out / f"{row.id}.jpg", quality=95)   # save the 224x224 version
        keep.append(True); hashes.append(file_md5(row.src_path)); orig_w.append(w); orig_h.append(h)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(df)} images done")    # progress message
    df["orig_w"], df["orig_h"], df["md5"] = orig_w, orig_h, hashes
    report.append(f"Dropped corrupt/unreadable images: {bad}")
    report.append(f"Dropped images smaller than {args.min_side}px: {small}")
    df = df[keep].copy()                          # keep only the good rows

    # Same fingerprint = same photo uploaded twice. Keep only one, otherwise
    # search results would show the same picture twice.
    n0 = len(df)
    df = df.drop_duplicates(subset="md5")
    report.append(f"Dropped byte-identical duplicate images: {n0 - len(df)}")

    # ---- STEP 4: merge very rare categories into "Other" -------------------
    # A category with 2 products is useless as a filter and breaks the split.
    counts = df["category"].value_counts()
    rare = counts[counts < args.min_per_class].index
    df.loc[df["category"].isin(rare), "category"] = "Other"
    report.append(f"Categories merged into 'Other': {len(rare)}")

    # ---- STEP 5: train / val / test split -----------------------------------
    # train = build the index, val/test = check search quality on unseen photos.
    df["split"] = stratified_split(df["category"].values)
    df["image_path"] = df["id"].map(lambda i: f"images/{i}.jpg")

    # ---- STEP 6a: save metadata.csv ----------------------------------------
    # reset_index renumbers rows 0,1,2,... so row number == FAISS vector number.
    cols = ["id", "image_path", "name", "category", "description", "text",
            "orig_w", "orig_h", "split"]
    df = df.reset_index(drop=True)
    df[cols].to_csv(out / "metadata.csv", index=False)

    # ---- STEP 6b: save products.json for FastAPI ---------------------------
    # FAISS returns only numbers like [12, 845, 3]. FastAPI looks those
    # numbers up in this list to get the product name, category and image.
    # IMPORTANT: build the embeddings in this same order.
    products = [
        {"index": i, "id": r.id, "name": r.name, "category": r.category,
         "image_path": r.image_path}
        for i, r in enumerate(df.itertuples(index=False))
    ]
    with open(out / "products.json", "w", encoding="utf-8") as f:
        json.dump(products, f, ensure_ascii=False, indent=1)

    # ---- STEP 6c: save report.txt -----------------------------------------
    report.append(f"\nFinal rows: {len(df)}")
    report.append(f"Split sizes: {df['split'].value_counts().to_dict()}")
    report.append("\nCategory counts:\n" + df["category"].value_counts().to_string())
    report.append("\nDescription length (words):\n"
                  + df["description"].str.split().str.len().describe().to_string())
    (out / "report.txt").write_text("\n".join(report))
    print("\n".join(report[:12]))
    print(f"\nDone. See {out / 'report.txt'}")

    # NOTE: ImageNet colour normalisation (mean/std) is NOT done here.
    # Do it in the ResNet50 embedding script with torchvision transforms.


# Run main() only when this file is executed directly (python preprocess.py),
# not when it is imported from another file.
if __name__ == "__main__":
    main()
