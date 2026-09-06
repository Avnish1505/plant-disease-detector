"""Download the PlantVillage tomato subset from Kaggle into data/plantvillage/.

This replaces the 28-image dataset/ fixture (kept only as a small
smoke-test sample -- see README) with a real training set.

Requires Kaggle API credentials at ~/.kaggle/kaggle.json (or the
KAGGLE_USERNAME / KAGGLE_KEY environment variables). Get a kaggle.json by
creating an API token at https://www.kaggle.com/settings -> API ->
"Create New Token", then either:
  mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
  chmod 600 ~/.kaggle/kaggle.json
or export KAGGLE_USERNAME=... and KAGGLE_KEY=... instead.

This script does not run without those credentials -- it checks for them
up front and exits with a clear error rather than silently doing nothing
or substituting different data.

Usage:
    pip install kaggle
    python scripts/download_data.py
"""
import os
import shutil
import sys
import zipfile

KAGGLE_DATASET = "emmarex/plantdisease"  # Kaggle mirror of the PlantVillage dataset
RAW_DIR = "data/plantvillage_raw"
OUTPUT_DIR = "data/plantvillage"


def check_credentials():
    """Fail loudly and early instead of letting the kaggle package fail
    with a less clear error, or silently doing nothing.
    """
    has_env = os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    has_file = os.path.exists(kaggle_json)

    if not has_env and not has_file:
        sys.exit(
            "ERROR: No Kaggle API credentials found.\n"
            f"Checked for '{kaggle_json}' and the KAGGLE_USERNAME/KAGGLE_KEY "
            "environment variables -- neither is set.\n\n"
            "Create an API token at https://www.kaggle.com/settings "
            "(API -> Create New Token) and either place the downloaded "
            "kaggle.json at ~/.kaggle/kaggle.json (chmod 600), or export "
            "KAGGLE_USERNAME and KAGGLE_KEY. Not proceeding -- this script "
            "will not substitute synthetic or scraped data."
        )


def download_and_extract():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit(
            "ERROR: the 'kaggle' package is not installed.\n"
            "Run: pip install kaggle"
        )

    api = KaggleApi()
    api.authenticate()  # raises if credentials are invalid

    os.makedirs(RAW_DIR, exist_ok=True)
    print(f"Downloading Kaggle dataset '{KAGGLE_DATASET}' into {RAW_DIR} ...")
    api.dataset_download_files(KAGGLE_DATASET, path=RAW_DIR, unzip=False)

    zips = [f for f in os.listdir(RAW_DIR) if f.endswith(".zip")]
    if not zips:
        sys.exit(f"ERROR: no .zip file found in {RAW_DIR} after download.")

    zip_path = os.path.join(RAW_DIR, zips[0])
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW_DIR)


def filter_tomato_classes():
    """Copy only tomato class folders from the raw download into
    data/plantvillage/<class_name>/, preserving whatever the dataset
    actually names them (do not guess/rename to label_map.json's
    Tomato___* convention here -- that mapping is rebuilt from these
    real folder names by prepare_dataset.py / train_model.py, not
    invented in this script).
    """
    class_dirs = []
    for root, dirs, _files in os.walk(RAW_DIR):
        for d in dirs:
            if "tomato" in d.lower():
                class_dirs.append(os.path.join(root, d))

    if not class_dirs:
        sys.exit(
            f"ERROR: no folders containing 'tomato' found under {RAW_DIR}. "
            "The dataset's internal layout may not match what this script "
            "expects -- inspect it manually before proceeding."
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for src in class_dirs:
        class_name = os.path.basename(src.rstrip("/"))
        dst = os.path.join(OUTPUT_DIR, class_name)
        if os.path.exists(dst):
            continue
        print(f"Copying {src} -> {dst}")
        shutil.copytree(src, dst)

    print(f"\nDone. Tomato classes written to {OUTPUT_DIR}:")
    for name in sorted(os.listdir(OUTPUT_DIR)):
        count = len(os.listdir(os.path.join(OUTPUT_DIR, name)))
        print(f"  {name}: {count} images")


if __name__ == "__main__":
    check_credentials()
    download_and_extract()
    filter_tomato_classes()
