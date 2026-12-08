
import json
import csv
from pathlib import Path, PureWindowsPath
from collections import defaultdict, Counter

ROOT = Path(__file__).parent

# Load leaf grouping metadata
with open(ROOT / "leaf-map.json", "r", encoding="utf-8") as f:
    leaf_map = json.load(f)

# Load existing dataset metadata
csv_path = ROOT / "datasets" / "processed" / "metadata.csv"

groups = defaultdict(lambda: {
    "splits": set(),
    "images": []
})

matched = 0
unmatched = 0

with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        if row["source"].lower() != "plantvillage":
            continue

        original_path = row["original_path"]
        filename = PureWindowsPath(original_path).name

        key = Path(filename).stem.split("___", 1)[-1].lower()

        leaf_groups = leaf_map.get(key)

        if not leaf_groups:
            unmatched += 1
            continue

        matched += 1

        for group_id in leaf_groups:
            groups[str(group_id)]["splits"].add(row["split"])
            groups[str(group_id)]["images"].append({
                "filename": filename,
                "split": row["split"],
                "class": row["class"]
            })

# Find groups appearing in multiple splits
leaked_groups = {
    group_id: info
    for group_id, info in groups.items()
    if len(info["splits"]) > 1
}

# Group size distribution
size_distribution = Counter(
    len(info["images"]) for info in groups.values()
)

print("\n========== GROUP LEAKAGE AUDIT ==========")
print("Matched PlantVillage images:", matched)
print("Unmatched PlantVillage images:", unmatched)
print("Unique leaf groups:", len(groups))
print("Groups crossing multiple splits:", len(leaked_groups))

print("\nGROUP SIZE DISTRIBUTION:")
for size, count in sorted(size_distribution.items()):
    print(f"{size} images per group: {count} groups")

if leaked_groups:
    print("\nLEAKED GROUP DETAILS:")

    for group_id, info in list(leaked_groups.items())[:15]:
        print("\nGroup:", group_id)
        print("Splits:", sorted(info["splits"]))

        for image in info["images"]:
            print(" ", image["split"], "-", image["filename"])
else:
    print("\nNo cross-split leakage found among matched groups.")
