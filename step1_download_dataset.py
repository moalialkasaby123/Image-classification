"""
Step 1 -- Download the Intel Image Classification dataset from Kaggle.
Uses kagglehub to fetch and cache the dataset, then copies it to data/.
"""

import os
import shutil
import kagglehub
from config import DATA_DIR, KAGGLE_DATASET, TRAIN_DIR, TEST_DIR


def download_dataset():
    print("=" * 55)
    print("  STEP 1: Downloading Dataset from Kaggle")
    print("=" * 55)

    dataset_path = kagglehub.dataset_download(KAGGLE_DATASET)
    print(f"  Downloaded to: {dataset_path}")

    # Locate nested seg_train / seg_test folders
    src_train = src_test = None
    target_dirs = {"buildings", "forest", "glacier", "mountain", "sea", "street"}
    for root, dirs, _ in os.walk(dataset_path):
        if os.path.basename(root) == "seg_train" and target_dirs & set(dirs):
            src_train = root
        if os.path.basename(root) == "seg_test" and target_dirs & set(dirs):
            src_test = root

    if src_train and not os.path.exists(TRAIN_DIR):
        shutil.copytree(src_train, TRAIN_DIR)
    if src_test and not os.path.exists(TEST_DIR):
        shutil.copytree(src_test, TEST_DIR)

    # Summary
    if os.path.exists(TRAIN_DIR):
        total = 0
        for cls in sorted(os.listdir(TRAIN_DIR)):
            p = os.path.join(TRAIN_DIR, cls)
            if os.path.isdir(p):
                n = len(os.listdir(p))
                total += n
                print(f"    {cls:<15} {n:>5} images")
        print(f"    {'TOTAL':<15} {total:>5} images")

    print("[OK] Dataset ready.\n")


if __name__ == "__main__":
    download_dataset()
