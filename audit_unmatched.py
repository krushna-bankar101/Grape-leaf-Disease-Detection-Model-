
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).parent

with open(ROOT / "leaf-map.json", "r", encoding="utf-8") as f:
    leaf_map = json.load(f)

color_dir = ROOT / "color"

stats = defaultdict(lambda: {"total": 0, "matched": 0})
unmatched_keys = defaultdict(list)

for path in color_dir.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    class_name = path.parent.name
    key = path.stem.split("___", 1)[-1].lower()

    stats[class_name]["total"] += 1

    if leaf_map.get(key):
        stats[class_name]["matched"] += 1
    else:
        unmatched_keys[class_name].append(key)

print("\nMAPPING COVERAGE BY CLASS")

for class_name, values in sorted(stats.items()):
    total = values["total"]
    matched = values["matched"]
    missing = total - matched

    print(f"\n{class_name}")
    print(f"Total: {total}")
    print(f"Matched: {matched}")
    print(f"Unmatched: {missing}")
    print(f"Coverage: {matched / total * 100:.2f}%")

    print("Sample unmatched keys:")
    for key in unmatched_keys[class_name][:10]:
        print(" ", key)

print("\nMETADATA KEYS CONTAINING 'mt.n.v_hl':")

for key in leaf_map:
    if "mt.n.v_hl" in key.lower():
        print(key, "->", leaf_map[key])
