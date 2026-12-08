import csv
import hashlib
import itertools
import json
import textwrap
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "datasets" / "processed"
METADATA_CSV = PROCESSED / "metadata.csv"
OUTPUT_DIR = ROOT / "quality_reports" / "ngld_grayscale_review"
PAGE_COLUMNS = 2
PAGE_ROWS = 4
TILE_WIDTH = 900
TILE_HEIGHT = 250
THUMBNAIL_SIZE = (190, 145)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_ngld_records():
    if not METADATA_CSV.is_file():
        raise FileNotFoundError(f"Missing metadata: {METADATA_CSV}")

    with METADATA_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        records = [
            row for row in csv.DictReader(file)
            if row["source"].lower() == "ngld"
        ]

    if not records:
        raise RuntimeError("No NGLD images found in metadata.csv")

    for record in records:
        record["_image_path"] = (
            PROCESSED
            / record["split"]
            / record["class"]
            / record["filename"]
        )
        if not record["_image_path"].is_file():
            raise FileNotFoundError(
                f"Processed image listed in metadata is missing: "
                f"{record['_image_path']}"
            )

        actual_hash = sha256_file(record["_image_path"])
        if actual_hash != record["sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for {record['filename']}: "
                f"metadata={record['sha256']} actual={actual_hash}"
            )

    return records


def find_grayscale_clusters(records):
    groups = defaultdict(list)

    for record in records:
        image = cv2.imread(str(record["_image_path"]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unable to decode image: {record['_image_path']}")

        key = (image.shape, hashlib.sha256(image.tobytes()).hexdigest())
        groups[key].append(record)

    clusters = [
        members for members in groups.values()
        if len(members) > 1
        and len({member["split"] for member in members}) > 1
    ]
    clusters.sort(
        key=lambda members: (
            members[0]["class"],
            tuple(sorted(member["filename"].casefold() for member in members)),
        )
    )

    for index, members in enumerate(clusters, start=1):
        members.sort(key=lambda member: (member["split"], member["filename"].casefold()))
        for member in members:
            member["_candidate_cluster_id"] = f"NGLD-GRAY-{index:03d}"

    return clusters


def member_row(cluster_id, member):
    return {
        "candidate_cluster_id": cluster_id,
        "filename": member["filename"],
        "split": member["split"],
        "class": member["class"],
        "original_label": member["original_label"],
        "original_path": member["original_path"],
        "sha256": member["sha256"],
    }


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def candidate_pairs(clusters):
    pairs = []
    for members in clusters:
        cluster_id = members[0]["_candidate_cluster_id"]
        for left, right in itertools.combinations(members, 2):
            pairs.append({
                "candidate_cluster_id": cluster_id,
                "same_split": left["split"] == right["split"],
                "left_filename": left["filename"],
                "left_split": left["split"],
                "left_class": left["class"],
                "left_original_label": left["original_label"],
                "left_original_path": left["original_path"],
                "right_filename": right["filename"],
                "right_split": right["split"],
                "right_class": right["class"],
                "right_original_label": right["original_label"],
                "right_original_path": right["original_path"],
            })
    return pairs


def cluster_summary_rows(clusters):
    summary = []
    for members in clusters:
        cluster_id = members[0]["_candidate_cluster_id"]
        splits = sorted({member["split"] for member in members})
        cross_split_pairs = sum(
            left["split"] != right["split"]
            for left, right in itertools.combinations(members, 2)
        )
        summary.append({
            "candidate_cluster_id": cluster_id,
            "class": members[0]["class"],
            "member_count": len(members),
            "splits": "|".join(splits),
            "cross_split_pair_count": cross_split_pairs,
            "filenames": "|".join(member["filename"] for member in members),
        })
    return summary


def draw_cluster(page, draw, x, y, cluster_id, members):
    splits = " / ".join(sorted({member["split"] for member in members}))
    draw.text(
        (x + 10, y + 6),
        f"{cluster_id} | {members[0]['class']} | {splits} | {len(members)} images",
        fill="black",
    )

    available_width = TILE_WIDTH - 20
    item_width = available_width // len(members)
    for index, member in enumerate(members):
        item_x = x + 10 + index * item_width
        with Image.open(member["_image_path"]) as source:
            thumbnail = source.convert("RGB")
            thumbnail.thumbnail(THUMBNAIL_SIZE)
            image_x = item_x + max(0, (item_width - thumbnail.width) // 2)
            page_y = y + 30
            page.paste(thumbnail, (image_x, page_y))

        draw.text(
            (item_x + 3, y + 180),
            f"{member['split']} | {member['original_label']}",
            fill="black",
        )
        lines = textwrap.wrap(member["filename"], width=28)
        if len(lines) > 2:
            lines = [lines[0], lines[1][:-3] + "..."]
        for line_index, line in enumerate(lines):
            draw.text(
                (item_x + 3, y + 196 + line_index * 13),
                line,
                fill="black",
            )


def create_contact_sheets(clusters):
    clusters_per_page = PAGE_COLUMNS * PAGE_ROWS
    page_count = (len(clusters) + clusters_per_page - 1) // clusters_per_page
    page_paths = []

    for page_index in range(page_count):
        page = Image.new(
            "RGB",
            (PAGE_COLUMNS * TILE_WIDTH, PAGE_ROWS * TILE_HEIGHT),
            "white",
        )
        draw = ImageDraw.Draw(page)
        start = page_index * clusters_per_page
        page_clusters = clusters[start:start + clusters_per_page]

        for local_index, members in enumerate(page_clusters):
            column = local_index % PAGE_COLUMNS
            row = local_index // PAGE_COLUMNS
            draw_cluster(
                page,
                draw,
                column * TILE_WIDTH,
                row * TILE_HEIGHT,
                members[0]["_candidate_cluster_id"],
                members,
            )

        output_path = OUTPUT_DIR / f"cross_split_clusters_page_{page_index + 1:02d}.jpg"
        page.save(output_path, quality=92)
        page_paths.append(str(output_path.relative_to(ROOT)))

    return page_paths


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Review output directory already exists; refusing to overwrite: {OUTPUT_DIR}"
        )

    records = read_ngld_records()
    clusters = find_grayscale_clusters(records)
    if not clusters:
        raise RuntimeError("No cross-split grayscale-identical clusters were found")

    OUTPUT_DIR.mkdir(parents=True)

    member_fields = [
        "candidate_cluster_id",
        "filename",
        "split",
        "class",
        "original_label",
        "original_path",
        "sha256",
    ]
    member_rows = [
        member_row(members[0]["_candidate_cluster_id"], member)
        for members in clusters
        for member in members
    ]

    write_csv(
        OUTPUT_DIR / "cross_split_cluster_members.csv",
        member_fields,
        member_rows,
    )
    write_csv(
        OUTPUT_DIR / "cross_split_cluster_summary.csv",
        [
            "candidate_cluster_id",
            "class",
            "member_count",
            "splits",
            "cross_split_pair_count",
            "filenames",
        ],
        cluster_summary_rows(clusters),
    )

    pair_rows = candidate_pairs(clusters)
    write_csv(
        OUTPUT_DIR / "cross_split_cluster_pairs.csv",
        [
            "candidate_cluster_id",
            "same_split",
            "left_filename",
            "left_split",
            "left_class",
            "left_original_label",
            "left_original_path",
            "right_filename",
            "right_split",
            "right_class",
            "right_original_label",
            "right_original_path",
        ],
        pair_rows,
    )

    decision_rows = [
        {
            **row,
            "review_decision": "",
            "verified_group_id": "",
            "reviewer_notes": "",
        }
        for row in member_rows
    ]
    write_csv(
        OUTPUT_DIR / "review_decisions_template.csv",
        member_fields + ["review_decision", "verified_group_id", "reviewer_notes"],
        decision_rows,
    )

    contact_sheets = create_contact_sheets(clusters)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": (
            "Exact SHA-256 of decoded grayscale pixel arrays, grouped with image "
            "dimensions; candidate clusters only, not verified leaf identities."
        ),
        "source_metadata": str(METADATA_CSV.relative_to(ROOT)),
        "ngld_images_sha256_verified": len(records),
        "cross_split_candidate_clusters": len(clusters),
        "images_in_cross_split_candidate_clusters": len(member_rows),
        "pair_rows": len(pair_rows),
        "cross_split_pair_rows": sum(not row["same_split"] for row in pair_rows),
        "classes": sorted({members[0]["class"] for members in clusters}),
        "contact_sheets": contact_sheets,
        "review_files": [
            "cross_split_cluster_members.csv",
            "cross_split_cluster_summary.csv",
            "cross_split_cluster_pairs.csv",
            "review_decisions_template.csv",
        ],
        "data_policy": (
            "This script reads source metadata and processed images only. It does "
            "not alter images, metadata, or split assignments."
        ),
    }
    with (OUTPUT_DIR / "review_package_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("========= NGLD GRAYSCALE REVIEW PACKAGE =========")
    print(f"SHA-256 verified NGLD images: {len(records)}")
    print(f"Cross-split candidate clusters: {len(clusters)}")
    print(f"Images in candidate clusters: {len(member_rows)}")
    print(f"Candidate pairs: {len(pair_rows)}")
    print(f"Cross-split candidate pairs: {summary['cross_split_pair_rows']}")
    print(f"Contact sheets: {len(contact_sheets)}")
    print(f"Output: {OUTPUT_DIR}")
    print("No images, metadata, or split assignments were changed.")


if __name__ == "__main__":
    main()
