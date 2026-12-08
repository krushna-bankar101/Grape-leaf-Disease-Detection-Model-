
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent
COLOR_DIR = ROOT / "color"
METADATA_FILE = ROOT / "leaf-map.json"

# Load leaf grouping metadata
with open(METADATA_FILE, "r", encoding="utf-8") as f:
    leaf_map = json.load(f)

print("Metadata entries:", len(leaf_map))
print("Metadata type:", type(leaf_map).__name__)

# Inspect a few keys
print("\nSample metadata keys:")
for key in list(leaf_map.keys())[:5]:
    print(key, "->", leaf_map[key])

# Match every PlantVillage image
total = 0
matched = 0
unmatched = []

group_counts = Counter()

for image_path in COLOR_DIR.rglob("*"):
    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    total += 1

    # Example:
    # UUID___FAM_B.Rot 0376.JPG
    # Lookup key: fam_b.rot 0376
    lookup_key = image_path.stem.split("___", 1)[-1].lower()

    groups = leaf_map.get(lookup_key)

    if groups:
        matched += 1
        for group in groups:
            group_counts[str(group)] += 1
    else:
        unmatched.append(image_path.name)

print("\n========== MAPPING REPORT ==========")
print("Total PlantVillage images:", total)
print("Matched images:", matched)
print("Unmatched images:", len(unmatched))
print("Match percentage:", round(matched / total * 100, 2) if total else 0)

print("\nUnique leaf groups:", len(group_counts))

print("\nFirst 10 unmatched filenames:")
for name in unmatched[:10]:
    print(name)

print("\nFirst 10 group IDs:")
for group, count in group_counts.most_common(10):
    print(group, "->", count, "images")
