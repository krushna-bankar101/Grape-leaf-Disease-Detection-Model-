
import os
import random
import hashlib
import shutil
import csv
import subprocess
import sys

from pathlib import Path
from PIL import Image
from collections import Counter, defaultdict

# -----------------------------------
# 1. CONFIGURATION
# -----------------------------------

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

PLANTVILLAGE = Path("color")
NGLD = Path("Grapes Disease Dataset")

OUTPUT = Path("datasets/processed")

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Original folder name -> final class name
CLASS_MAPPING = {
    "Grape___Black_rot": "Black_Rot",
    "Grape___Esca_(Black_Measles)": "Esca",
    "Grape___healthy": "Healthy",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Leaf_Blight",

    "Bacterial Leaf Spot": "Bacterial_Leaf_Spot",
    "Downy Mildew": "Downy_Mildew",
    "Healthy Leaves": "Healthy",
    "Powdery Mildew": "Powdery_Mildew"
}

SOURCES = {
    "PlantVillage": PLANTVILLAGE,
    "NGLD": NGLD
}

# -----------------------------------
# 2. HELPER FUNCTIONS
# -----------------------------------

def calculate_hash(file_path):
    sha = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha.update(chunk)

    return sha.hexdigest()


def is_valid_image(file_path):
    try:
        with Image.open(file_path) as image:
            image.verify()
        return True
    except Exception:
        return False


# -----------------------------------
# 3. COLLECT IMAGES
# -----------------------------------

images_by_group = defaultdict(list)
seen_hashes = set()

metadata = []

duplicate_count = 0
corrupt_count = 0

print("Scanning original datasets...")

for source_name, source_path in SOURCES.items():

    if not source_path.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {source_path}"
        )

    for original_class in CLASS_MAPPING:

        class_path = source_path / original_class

        if not class_path.is_dir():
            continue

        final_class = CLASS_MAPPING[original_class]

        for image_path in sorted(class_path.iterdir()):

            if image_path.suffix.lower() not in EXTENSIONS:
                continue

            if not is_valid_image(image_path):
                corrupt_count += 1
                print("Skipping corrupt image:", image_path)
                continue

            image_hash = calculate_hash(image_path)

            if image_hash in seen_hashes:
                duplicate_count += 1
                continue

            seen_hashes.add(image_hash)

            # Keep source information in the filename
            prefix = "PV" if source_name == "PlantVillage" else "NGLD"

            output_filename = (
                f"{prefix}_{original_class}_{image_path.name}"
            )

            # Split independently by source and class
            group_key = (source_name, final_class)

            images_by_group[group_key].append({
                "source": source_name,
                "original_class": original_class,
                "final_class": final_class,
                "original_path": image_path,
                "filename": output_filename,
                "hash": image_hash
            })


# -----------------------------------
# 4. CREATE TRAIN / VAL / TEST SPLITS
# -----------------------------------

print("\nPreparing dataset splits...")

split_counts = Counter()

for (source_name, final_class), items in images_by_group.items():

    random.shuffle(items)

    total = len(items)

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    split_items = {
        "train": items[:train_end],
        "validation": items[train_end:val_end],
        "test": items[val_end:]
    }

    for split_name, split_group in split_items.items():

        for item in split_group:

            destination_folder = (
                OUTPUT / split_name / final_class
            )

            destination_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            destination_path = (
                destination_folder / item["filename"]
            )

            shutil.copy2(
                item["original_path"],
                destination_path
            )

            metadata.append({
                "filename": item["filename"],
                "class": final_class,
                "source": source_name,
                "original_label": item["original_class"],
                "original_path": str(item["original_path"]),
                "split": split_name,
                "sha256": item["hash"]
            })

            split_counts[(split_name, final_class)] += 1


# -----------------------------------
# 5. SAVE METADATA CSV
# -----------------------------------

OUTPUT.mkdir(parents=True, exist_ok=True)

csv_path = OUTPUT / "metadata.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "class",
            "source",
            "original_label",
            "original_path",
            "split",
            "sha256"
        ]
    )

    writer.writeheader()
    writer.writerows(metadata)


# -----------------------------------
# 6. DISPLAY RESULTS
# -----------------------------------

print("\n========== DATASET SUMMARY ==========")

print("Valid unique images:", len(metadata))
print("Exact duplicates skipped:", duplicate_count)
print("Corrupt images skipped:", corrupt_count)

for split_name in ["train", "validation", "test"]:

    print(f"\n{split_name.upper()}")

    total = 0

    for class_name in sorted(set(CLASS_MAPPING.values())):

        count = split_counts[(split_name, class_name)]

        print(f"{class_name}: {count}")
        total += count

    print("Total:", total)

print("\nMetadata saved at:", csv_path)
print("Dataset preparation completed!")

print("\nApplying group-aware split correction...")
subprocess.run(
    [sys.executable, str(Path(__file__).resolve().parent / "create_group_aware_split.py")],
    cwd=Path(__file__).resolve().parent,
    check=True,
)
