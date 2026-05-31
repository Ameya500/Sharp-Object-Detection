"""
utils/dataset_tools.py
======================
Merges all datasets into one unified set, then splits into train/val/test.

Datasets and class remapping:

  roboflow_knife_v3     →  Knife(0)→0, holding-knife(1)→0, knife(2)→0
  roboflow_cctv         →  gun(0)→1,   knife(1)→0
  kaggle_weapon         →  person(0)→SKIP, knife(1)→0
  negatives             →  no labels (empty files, kept as-is)
  kaggle_knife_v1       →  knife(0)→0  (new dataset)

Folder structures handled:
  Roboflow style:  dataset/train/images/ and dataset/train/labels/
  Flat style:      dataset/images/       and dataset/labels/
"""

import os
import shutil
import random
import hashlib
from pathlib import Path
from tqdm import tqdm


# ─── Class remapping for every dataset ───────────────────────────
#
# Format: { old_class_id: new_class_id }
# Use None to SKIP that class entirely (annotation line is dropped)
#
DATASET_CLASS_MAPS = {
    "roboflow_knife_v3":  {0: 0, 1: 0, 2: 0},  # Knife, holding-knife, knife → knife(0)
    "roboflow_cctv":      {0: 1, 1: 0},          # gun(0)→gun(1), knife(1)→knife(0)
    "kaggle_weapon":      {0: None, 1: 0},        # person→SKIP, knife→knife(0)
    "negatives":          {},                      # empty labels, no remapping needed
    "kaggle_knife_v1":    {0: 0},                  # knife(0)→knife(0)
}


# ─── All source datasets ──────────────────────────────────────────
#
# "splits" = dataset has train/valid/test subfolders (Roboflow style)
# "flat"   = dataset has images/ and labels/ directly
#
DATASETS = [
    {
        "name": "roboflow_knife_v3",
        "path": "datasets/raw/roboflow_knife_v3",
        "structure": "splits",
        "splits_to_use": ["train", "valid", "test"],
    },
    {
        "name": "roboflow_cctv",
        "path": "datasets/raw/roboflow_cctv",
        "structure": "splits",
        "splits_to_use": ["train", "valid", "test"],
    },
    {
        "name": "kaggle_weapon",
        "path": "datasets/raw/kaggle_weapon",
        "structure": "flat",
    },
    {
        "name": "negatives",
        "path": "datasets/raw/negatives",
        "structure": "flat",
    },
    {
        # New dataset — knife only, nc=1, class 0 = knife
        # Folder name has a space in it — Python handles this fine
        "name": "kaggle_knife_v1",
        "path": "datasets/raw/kaggle_weapon/Knife detection.v1i.yolov8",
        "structure": "splits",
        "splits_to_use": ["train", "valid", "test"],
    },
]


OUTPUT_COMBINED = "datasets/combined"
OUTPUT_SPLITS   = "datasets/splits"

TRAIN_RATIO = 0.80
VAL_RATIO   = 0.15
TEST_RATIO  = 0.05
SEED        = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_hash(filepath):
    """
    Compute MD5 hash of a file.
    Used to detect and skip duplicate images across datasets.
    Two images with the same hash are byte-for-byte identical.
    """
    with open(filepath, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def remap_label_file(src_label_path, dst_label_path, class_map):
    """
    Read a YOLO .txt label file, remap class IDs, write to destination.

    YOLO format per line: class_id cx cy w h
    All values normalized to [0, 1].

    Lines where class maps to None are dropped (e.g. person class).
    Lines with unknown class IDs are also dropped for safety.
    If class_map is empty dict (negatives), file is copied as-is.
    If source label doesn't exist, an empty label file is created.
    """
    os.makedirs(os.path.dirname(dst_label_path), exist_ok=True)

    # No label file means this is a background/negative image
    if not os.path.exists(src_label_path):
        open(dst_label_path, "w").close()
        return

    with open(src_label_path, "r") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        parts = line.strip().split()

        # Skip malformed lines (must have exactly 5 values)
        if len(parts) != 5:
            continue

        old_class = int(parts[0])

        # Empty class_map means negatives dataset — keep line as-is
        # (in practice these files are all empty anyway)
        if not class_map:
            new_lines.append(line)
            continue

        # Skip classes not in the mapping (unknown/unwanted classes)
        if old_class not in class_map:
            continue

        new_class = class_map[old_class]

        # None means intentionally skip this class
        if new_class is None:
            continue

        parts[0] = str(new_class)
        new_lines.append(" ".join(parts) + "\n")

    with open(dst_label_path, "w") as f:
        f.writelines(new_lines)


def collect_image_label_pairs(dataset_info):
    """
    Given a dataset config dict, return list of (image_path, label_path) tuples.

    Handles two folder structures:
      splits: dataset/train/images/, dataset/train/labels/
      flat:   dataset/images/,       dataset/labels/
    """
    pairs = []
    base = dataset_info["path"]

    if dataset_info["structure"] == "splits":
        for split in dataset_info.get("splits_to_use", ["train", "valid", "test"]):
            images_dir = os.path.join(base, split, "images")
            labels_dir = os.path.join(base, split, "labels")

            if not os.path.exists(images_dir):
                print(f"  [WARN] Missing: {images_dir} — skipping this split")
                continue

            for img_file in os.listdir(images_dir):
                if Path(img_file).suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                img_path   = os.path.join(images_dir, img_file)
                label_file = Path(img_file).stem + ".txt"
                label_path = os.path.join(labels_dir, label_file)
                pairs.append((img_path, label_path))

    elif dataset_info["structure"] == "flat":
        images_dir = os.path.join(base, "images")
        labels_dir = os.path.join(base, "labels")

        if not os.path.exists(images_dir):
            print(f"  [WARN] Missing: {images_dir} — skipping this dataset")
            return pairs

        for img_file in os.listdir(images_dir):
            if Path(img_file).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img_path   = os.path.join(images_dir, img_file)
            label_file = Path(img_file).stem + ".txt"
            label_path = os.path.join(labels_dir, label_file)
            pairs.append((img_path, label_path))

    return pairs


def merge_all_datasets():
    """
    Merge all datasets listed in DATASETS into datasets/combined/.

    For each image:
      1. Compute MD5 hash — skip if duplicate seen before
      2. Copy image with a unique prefixed filename
      3. Remap class IDs in label file and copy

    Output:
      datasets/combined/images/  — all unique images
      datasets/combined/labels/  — all remapped label files
    """
    out_images = os.path.join(OUTPUT_COMBINED, "images")
    out_labels = os.path.join(OUTPUT_COMBINED, "labels")
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_labels, exist_ok=True)

    seen_hashes    = set()
    total_copied   = 0
    total_dup      = 0
    total_bad      = 0

    for ds in DATASETS:
        name      = ds["name"]
        class_map = DATASET_CLASS_MAPS[name]

        print(f"\n── {name} ──")
        pairs = collect_image_label_pairs(ds)
        print(f"   Found {len(pairs)} images")

        for img_path, label_path in tqdm(pairs, desc=f"   Merging"):

            # Deduplication — skip if we've seen this exact image before
            try:
                h = get_hash(img_path)
            except Exception as e:
                print(f"  [WARN] Could not hash {img_path}: {e}")
                total_bad += 1
                continue

            if h in seen_hashes:
                total_dup += 1
                continue
            seen_hashes.add(h)

            # Build unique output filename using dataset name as prefix
            # This prevents filename collisions across datasets
            original_stem = Path(img_path).stem
            original_ext  = Path(img_path).suffix.lower()
            unique_name   = f"{name}_{original_stem}{original_ext}"

            out_img_path   = os.path.join(out_images, unique_name)
            out_label_path = os.path.join(out_labels, Path(unique_name).stem + ".txt")

            # Copy image
            shutil.copy2(img_path, out_img_path)

            # Remap class IDs and copy label
            remap_label_file(label_path, out_label_path, class_map)

            total_copied += 1

    print(f"\n{'='*50}")
    print(f"Merge complete!")
    print(f"  Total images merged : {total_copied}")
    print(f"  Duplicates skipped  : {total_dup}")
    print(f"  Bad files skipped   : {total_bad}")
    print(f"  Output              : {OUTPUT_COMBINED}")


def split_combined():
    """
    Split datasets/combined/ into train/val/test in datasets/splits/.

    Ratios:
      80% train — model learns from these
      15% val   — monitored during training to detect overfitting
       5% test  — final evaluation only, never seen during training

    Random seed is fixed (42) so the split is identical every time
    you re-run this script — reproducibility matters.
    """
    images_dir = os.path.join(OUTPUT_COMBINED, "images")
    labels_dir = os.path.join(OUTPUT_COMBINED, "labels")

    all_images = [
        f for f in os.listdir(images_dir)
        if Path(f).suffix.lower() in IMAGE_EXTENSIONS
    ]

    random.seed(SEED)
    random.shuffle(all_images)

    n       = len(all_images)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    splits = {
        "train": all_images[:n_train],
        "val":   all_images[n_train : n_train + n_val],
        "test":  all_images[n_train + n_val :],
    }

    print(f"\nSplitting {n} images...")

    for split_name, files in splits.items():
        split_img_dir = os.path.join(OUTPUT_SPLITS, split_name, "images")
        split_lbl_dir = os.path.join(OUTPUT_SPLITS, split_name, "labels")
        os.makedirs(split_img_dir, exist_ok=True)
        os.makedirs(split_lbl_dir, exist_ok=True)

        for img_file in tqdm(files, desc=f"  {split_name}"):
            # Copy image
            shutil.copy2(
                os.path.join(images_dir, img_file),
                os.path.join(split_img_dir, img_file)
            )
            # Copy corresponding label
            label_file = Path(img_file).stem + ".txt"
            src_label  = os.path.join(labels_dir, label_file)
            dst_label  = os.path.join(split_lbl_dir, label_file)
            if os.path.exists(src_label):
                shutil.copy2(src_label, dst_label)
            else:
                # Create empty label file for images with no annotations
                open(dst_label, "w").close()

    print(f"\n  train : {len(splits['train'])} images")
    print(f"  val   : {len(splits['val'])} images")
    print(f"  test  : {len(splits['test'])} images")
    print(f"  Output: {OUTPUT_SPLITS}")


def verify_splits():
    """
    Sanity check after splitting.

    Counts images, annotations, empty labels, and per-class annotation
    counts for each split. Helps catch problems before starting training.

    What to look for:
      - All three splits exist
      - Annotation count > 0
      - Class 0 (knife) and Class 1 (gun) both have annotations
      - Empty labels count matches your expected negative sample count
    """
    print(f"\n{'='*50}")
    print("Verification:")

    total_annotations = 0

    for split_name in ["train", "val", "test"]:
        img_dir = os.path.join(OUTPUT_SPLITS, split_name, "images")
        lbl_dir = os.path.join(OUTPUT_SPLITS, split_name, "labels")

        if not os.path.exists(img_dir):
            print(f"  {split_name}: MISSING — something went wrong")
            continue

        n_images = len([
            f for f in os.listdir(img_dir)
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS
        ])

        n_annotations = 0
        n_empty       = 0
        class_counts  = {}

        for lbl_file in os.listdir(lbl_dir):
            if not lbl_file.endswith(".txt"):
                continue

            with open(os.path.join(lbl_dir, lbl_file)) as f:
                lines = [line.strip() for line in f if line.strip()]

            if not lines:
                n_empty += 1
                continue

            for line in lines:
                parts = line.split()
                if len(parts) == 5:
                    cls = int(parts[0])
                    class_counts[cls] = class_counts.get(cls, 0) + 1
                    n_annotations    += 1
                    total_annotations += 1

        print(f"\n  {split_name.upper()}:")
        print(f"    Images           : {n_images}")
        print(f"    Annotations      : {n_annotations}")
        print(f"    Empty labels     : {n_empty}  (background/negative samples)")

        class_names = {0: "knife", 1: "gun"}
        for cls_id, count in sorted(class_counts.items()):
            label = class_names.get(cls_id, f"class_{cls_id}")
            print(f"    Class {cls_id} ({label:6s}) : {count} annotations")

    print(f"\n  Total annotations across all splits: {total_annotations}")

    if total_annotations == 0:
        print("\n  [ERROR] No annotations found! Check your label files and class maps.")
    elif total_annotations < 500:
        print("\n  [WARN] Very few annotations. Consider adding more data before training.")
    else:
        print("\n  [OK] Dataset looks good. Ready to train.")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    # Always run from project root so all relative paths resolve correctly
    os.chdir(Path(__file__).parent.parent)

    print("STEP 1: Merging all datasets...")
    merge_all_datasets()

    print("\nSTEP 2: Splitting into train / val / test...")
    split_combined()

    print("\nSTEP 3: Verifying splits...")
    verify_splits()

    print("\nDone. Next step: python training/train.py")