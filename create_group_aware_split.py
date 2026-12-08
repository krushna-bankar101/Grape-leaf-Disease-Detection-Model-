import csv
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PureWindowsPath
import random


ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "datasets" / "processed"
METADATA_CSV = PROCESSED / "metadata.csv"
LEAF_MAP_CSV = ROOT / "leaf-map.json"
QUALITY_REPORTS = ROOT / "quality_reports"
SPLITS = ("train", "validation", "test")
TARGET_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
RANDOM_SEED = 42


def source_original_path(value):
    pure_path = PureWindowsPath(value)
    if pure_path.is_absolute():
        return Path(str(pure_path))
    return ROOT / Path(*pure_path.parts)


def plantvillage_lookup(row):
    original_path = PureWindowsPath(row["original_path"])
    return Path(original_path.name).stem.split("___", 1)[-1].lower()


def main():
    if not METADATA_CSV.exists():
        raise FileNotFoundError(f"Missing metadata: {METADATA_CSV}")
    if not LEAF_MAP_CSV.exists():
        raise FileNotFoundError(f"Missing leaf mapping: {LEAF_MAP_CSV}")

    with LEAF_MAP_CSV.open("r", encoding="utf-8") as file:
        leaf_map = json.load(file)

    with METADATA_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise RuntimeError("metadata.csv contains no rows")

    groups = defaultdict(list)
    row_groups = {}

    for index, row in enumerate(rows):
        source = row["source"]

        if source.lower() == "plantvillage":
            class_name = row["class"]
            if class_name != "Healthy":
                leaf_groups = leaf_map.get(plantvillage_lookup(row))
                if leaf_groups:
                    group_ids = set(str(group_id) for group_id in leaf_groups)
                    if len(group_ids) != 1:
                        raise RuntimeError(
                            f"Filename maps to multiple leaf groups: {row['filename']}"
                        )
                    group_id = next(iter(group_ids))
                else:
                    group_id = f"PV_HEALTHY_UNRESOLVED::<sha256:{row['sha256']}>"
            else:
                group_id = f"PV_HEALTHY_UNRESOLVED::<sha256:{row['sha256']}>"

            if group_id.startswith("Grape___"):
                group_status = "known_leaf_group"
            elif row["class"] != "Healthy":
                group_status = "unmatched_leaf_group"
            else:
                group_status = "unresolved"
        else:
            group_id = f"NGLD_UNRESOLVED::<sha256:{row['sha256']}>"
            group_status = "unresolved"

        stratum = (row["class"], source)
        unit_id = f"{stratum[0]}::{stratum[1]}::{group_id}"
        groups[unit_id].append(index)
        row_groups[index] = {
            "group_id": group_id,
            "group_status": group_status,
            "stratum": stratum,
        }

    stratum_units = defaultdict(list)
    for unit_id, indexes in groups.items():
        stratum = row_groups[indexes[0]]["stratum"]
        stratum_units[stratum].append((unit_id, indexes))

    randomizer = random.Random(RANDOM_SEED)
    assignments = {}

    for stratum in sorted(stratum_units):
        units = stratum_units[stratum]
        randomizer.shuffle(units)
        units.sort(key=lambda item: len(item[1]), reverse=True)

        target_total = sum(len(indexes) for _, indexes in units)
        targets = {
            split: target_total * ratio
            for split, ratio in TARGET_RATIOS.items()
        }
        split_counts = Counter()

        for unit_id, indexes in units:
            selected_split = min(
                SPLITS,
                key=lambda split: (
                    split_counts[split] / targets[split]
                    if targets[split] else float("inf"),
                    SPLITS.index(split),
                ),
            )

            for index in indexes:
                assignments[index] = selected_split
            split_counts[selected_split] += len(indexes)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = PROCESSED.parent / f"processed_backup_{timestamp}"
    rebuilt = PROCESSED.parent / f"processed_rebuilt_{timestamp}"

    shutil.copytree(PROCESSED, backup)
    rebuilt.mkdir(parents=True)

    updated_rows = []
    split_class_counts = defaultdict(Counter)
    split_source_counts = defaultdict(Counter)
    split_group_counts = defaultdict(set)

    for index, row in enumerate(rows):
        selected_split = assignments[index]
        group_info = row_groups[index]

        updated_row = dict(row)
        updated_row["split"] = selected_split
        updated_row["leaf_group"] = group_info["group_id"]
        updated_row["group_status"] = group_info["group_status"]
        updated_rows.append(updated_row)

        split_class_counts[selected_split][row["class"]] += 1
        split_source_counts[selected_split][row["source"]] += 1
        split_group_counts[selected_split].add(group_info["group_id"])

        destination_folder = rebuilt / selected_split / row["class"]
        destination_folder.mkdir(parents=True, exist_ok=True)

        destination = destination_folder / row["filename"]
        source = source_original_path(row["original_path"])
        if not source.exists():
            raise FileNotFoundError(f"Source image missing: {source}")
        shutil.copy2(source, destination)

    fieldnames = list(rows[0].keys()) + ["leaf_group", "group_status"]
    if "leaf_group" in rows[0]:
        fieldnames = list(rows[0].keys())
        if "group_status" not in fieldnames:
            fieldnames.append("group_status")

    rebuilt_metadata = rebuilt / "metadata.csv"
    with rebuilt_metadata.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)

    # Validate rebuilt data before replacing the existing split directories.
    split_hash_locations = defaultdict(set)
    known_leaf_groups = defaultdict(set)

    with rebuilt_metadata.open("r", encoding="utf-8-sig", newline="") as file:
        rebuilt_rows = list(csv.DictReader(file))

    for row in rebuilt_rows:
        split_hash_locations[row["sha256"]].add(row["split"])
        if row["group_status"] == "known_leaf_group":
            known_leaf_groups[row["leaf_group"]].add(row["split"])

    duplicate_leaks = [
        sha256 for sha256, split_names in split_hash_locations.items()
        if len(split_names) > 1
    ]
    leaf_group_leaks = [
        group_id for group_id, split_names in known_leaf_groups.items()
        if len(split_names) > 1
    ]
    if duplicate_leaks:
        raise RuntimeError(
            f"Validation failed: SHA-256 duplicates cross splits: {len(duplicate_leaks)}"
        )
    if leaf_group_leaks:
        raise RuntimeError(
            f"Validation failed: known leaf groups cross splits: {len(leaf_group_leaks)}"
        )

    for split_name in SPLITS:
        existing_folder = PROCESSED / split_name
        if existing_folder.exists():
            shutil.rmtree(existing_folder)
        shutil.move(str(rebuilt / split_name), str(existing_folder))

    METADATA_CSV.unlink()
    shutil.move(str(rebuilt_metadata), str(METADATA_CSV))
    rebuilt.rmdir()

    QUALITY_REPORTS.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": timestamp,
        "random_seed": RANDOM_SEED,
        "backup": str(backup),
        "image_count": len(updated_rows),
        "known_leaf_groups": len(known_leaf_groups),
        "cross_split_known_leaf_groups": 0,
        "cross_split_sha256_duplicates": 0,
        "unmatched_or_unresolved_images": sum(
            1 for row in updated_rows
            if row["group_status"] != "known_leaf_group"
        ),
        "splits": {},
    }

    for split_name in SPLITS:
        report["splits"][split_name] = {
            "images": sum(split_class_counts[split_name].values()),
            "groups": len(split_group_counts[split_name]),
            "classes": dict(sorted(split_class_counts[split_name].items())),
            "sources": dict(sorted(split_source_counts[split_name].items())),
        }

    report_json = QUALITY_REPORTS / "group_aware_split_report.json"
    with report_json.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    report_csv = QUALITY_REPORTS / "group_aware_split_report.csv"
    with report_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "image_count", "group_count", "class", "count"])
        for split_name in SPLITS:
            for class_name, count in sorted(split_class_counts[split_name].items()):
                writer.writerow([
                    split_name,
                    sum(split_class_counts[split_name].values()),
                    len(split_group_counts[split_name]),
                    class_name,
                    count,
                ])

    print("========= GROUP-AWARE SPLIT COMPLETE =========")
    print(f"Images: {len(updated_rows)}")
    print(f"Backup: {backup}")
    print(f"Report: {report_json}")
    for split_name in SPLITS:
        values = report["splits"][split_name]
        print(
            f"{split_name}: {values['images']} images, "
            f"{len(split_group_counts[split_name])} units"
        )
        print("  Classes:", values["classes"])
        print("  Sources:", values["sources"])
    print("Known cross-split leaf groups: 0")
    print("Cross-split SHA-256 duplicates: 0")


if __name__ == "__main__":
    main()
