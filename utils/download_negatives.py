"""
utils/download_negatives.py
===========================
Purpose: Download 300 random background images from COCO for use as
negative training samples (no weapon annotations).

Why COCO?
- Huge variety of indoor/outdoor scenes
- No knife/scissors/weapon images in the categories we pick
- Free, no signup needed
- Exactly what Ultralytics recommends for negative samples

How to run:
    python utils/download_negatives.py

Output:
    datasets/raw/negatives/images/  <- 300 jpg files
    datasets/raw/negatives/labels/  <- 300 empty .txt files
"""

import os
import urllib.request
import json
import random

OUTPUT_IMAGES = "datasets/raw/negatives/images"
OUTPUT_LABELS = "datasets/raw/negatives/labels"
NUM_IMAGES = 300
RANDOM_SEED = 42

# COCO categories that definitely don't contain knives/weapons
# We pick: person, bicycle, car, dog, cat, bird, chair, couch, bed, toilet
# These are common CCTV-visible objects — good negatives
SAFE_COCO_CATEGORIES = [1, 2, 3, 17, 18, 16, 62, 63, 65, 70]


def download_negatives():
    os.makedirs(OUTPUT_IMAGES, exist_ok=True)
    os.makedirs(OUTPUT_LABELS, exist_ok=True)

    print("Downloading COCO 2017 validation annotations (25MB)...")
    ann_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    ann_path = "datasets/raw/negatives/coco_ann.zip"

    if not os.path.exists("datasets/raw/negatives/instances_val2017.json"):
        urllib.request.urlretrieve(ann_url, ann_path)
        import zipfile
        with zipfile.ZipFile(ann_path, "r") as z:
            z.extract("annotations/instances_val2017.json",
                      "datasets/raw/negatives/")
        os.rename(
            "datasets/raw/negatives/annotations/instances_val2017.json",
            "datasets/raw/negatives/instances_val2017.json"
        )
        os.remove(ann_path)
        print("Annotations downloaded.")

    print("Loading annotations...")
    with open("datasets/raw/negatives/instances_val2017.json") as f:
        coco = json.load(f)

    # Find image IDs that have ONLY safe categories (no knives etc.)
    # COCO knife category IDs: 43 (knife), 76 (scissors)
    WEAPON_CATEGORIES = {43, 76, 86}  # knife, scissors, vase (often misidentified)

    # Get all image IDs that contain any weapon category
    bad_image_ids = set()
    for ann in coco["annotations"]:
        if ann["category_id"] in WEAPON_CATEGORIES:
            bad_image_ids.add(ann["image_id"])

    print(f"Excluding {len(bad_image_ids)} images that contain weapons.")

    # Get remaining safe images
    safe_images = [
        img for img in coco["images"]
        if img["id"] not in bad_image_ids
    ]

    random.seed(RANDOM_SEED)
    selected = random.sample(safe_images, min(NUM_IMAGES, len(safe_images)))

    print(f"Downloading {len(selected)} background images...")

    downloaded = 0
    failed = 0

    for img_info in selected:
        url = img_info["coco_url"]
        filename = img_info["file_name"]
        img_path = os.path.join(OUTPUT_IMAGES, filename)
        label_path = os.path.join(OUTPUT_LABELS, filename.replace(".jpg", ".txt"))

        try:
            if not os.path.exists(img_path):
                urllib.request.urlretrieve(url, img_path)

            # Create empty label file (signals: no objects in this image)
            open(label_path, "w").close()

            downloaded += 1
            if downloaded % 50 == 0:
                print(f"  {downloaded}/{len(selected)} downloaded...")

        except Exception as e:
            failed += 1
            print(f"  Failed: {filename} — {e}")

    print(f"\nDone! Downloaded {downloaded} images, {failed} failed.")
    print(f"Images: {OUTPUT_IMAGES}")
    print(f"Labels: {OUTPUT_LABELS} (all empty = no weapon objects)")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    download_negatives()