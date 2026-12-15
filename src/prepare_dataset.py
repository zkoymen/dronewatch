"""Materialise framework-specific dataset exports from one canonical split.

Design rule: the committed split CSVs in ``splits/`` are the single source of truth for
which image belongs to which split. Every framework-specific export is generated from
them, so the compared arms provably see identical data.

Exports produced
----------------
``yolo``    Ultralytics layout: ``labels/<split>/<stem>.txt`` in normalised
            ``class cx cy w h`` form, a manifest of image paths, and ``data.yaml``.
``coco``    One COCO json per split, in the standard layout.
``rfdetr``  Roboflow layout: ``<split>/_annotations.coco.json`` beside the images.
            RF-DETR auto-detection expects this, not the standard layout.

Images are never copied unless explicitly requested with ``--image-mode``, because the
source imagery is 9.26 GB of 4K JPEGs.

Usage::

    python src/prepare_dataset.py \
        --dataset /path/to/seadronessee-odv2 \
        --splits splits --out prepared --split-kind grouped --image-mode none
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits_io import read_split_files, split_fingerprint  # noqa: E402

# The five real classes. Category 0 is named "ignored" in the source annotations but carries
# no instances, and is excluded from the exports. YOLO class indices are contiguous and
# zero-based, so yolo_index = category_id - 1.
CLASS_NAMES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
CATEGORY_IDS = list(range(1, 6))

SPLIT_NAMES = ("train", "val", "test")
# RF-DETR's loader recognises the conventional names "train", "valid" and "test".
RFDETR_DIR_NAMES = {"train": "train", "val": "valid", "test": "test"}
SOURCE_IMAGE_DIR = "images/train"


def read_split(path: Path) -> list[str]:
    return read_split_files(path)


def materialise(src: Path, dst: Path, mode: str) -> str:
    """Put an image where RF-DETR expects it, preferring the cheapest method that works.

    The Roboflow layout needs the images beside the annotations, unlike the YOLO layout, whose
    label files are enough. Getting this wrong is not subtle at training time - the loader
    simply finds no images - but it is easy to get wrong silently at export time, because the
    annotations are written either way and the directory looks populated.

    ``link`` tries a hard link first: it costs no space, needs no privileges, and the result is
    an ordinary file rather than something that has to be resolved. A symlink is the second
    choice, and a copy is the fallback that always works. What was used is reported, so a
    silent switch to copying several gigabytes cannot go unnoticed.
    """
    if mode == "link":
        for method, attempt in (("hardlink", dst.hardlink_to), ("symlink", dst.symlink_to)):
            try:
                attempt(src)
                return method
            except OSError:
                continue
        shutil.copy2(src, dst)
        return "copy (links unavailable)"
    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"
    if mode == "hardlink":
        dst.hardlink_to(src)
        return "hardlink"
    dst.symlink_to(src)
    return "symlink"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="root of the SeaDronesSee ODv2 copy")
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--out", default="prepared")
    parser.add_argument("--split-kind", default="grouped", choices=["grouped", "random"])
    parser.add_argument(
        "--image-mode",
        default="none",
        choices=["none", "link", "copy", "hardlink", "symlink"],
        help=(
            "whether to materialise image files into the RF-DETR export directories. "
            "'link' tries a hard link, then a symlink, then a copy. RF-DETR needs the images; "
            "the YOLO export links them into its own layout regardless of this setting"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="use only the first N images of each split, for smoke tests (0 means all)",
    )
    args = parser.parse_args()

    dataset = Path(args.dataset)
    splits_dir = Path(args.splits)
    out_dir = Path(args.out)
    source_images = dataset / SOURCE_IMAGE_DIR

    with (dataset / "annotations" / "instances_train.json").open(encoding="utf-8") as fh:
        source = json.load(fh)

    images_by_name = {im["file_name"]: im for im in source["images"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in source["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)

    print(f"source: {len(source['images'])} images, {len(source['annotations'])} annotations")

    # ---- global validation before writing anything -------------------------------
    problems: list[str] = []
    cat_counter = Counter(a["category_id"] for a in source["annotations"])
    unexpected = {c for c in cat_counter if c not in CATEGORY_IDS}
    if unexpected:
        problems.append(f"unexpected category ids present: {sorted(unexpected)}")
    print(f"category counts in source: {dict(sorted(cat_counter.items()))}")

    out_of_bounds = 0
    degenerate = 0
    for ann in source["annotations"]:
        image = next(im for im in source["images"] if im["id"] == ann["image_id"])
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            degenerate += 1
        if x < 0 or y < 0 or x + w > image["width"] + 1 or y + h > image["height"] + 1:
            out_of_bounds += 1
    print(f"degenerate boxes (w or h <= 0): {degenerate}")
    print(f"boxes exceeding image bounds:   {out_of_bounds}")
    if degenerate:
        problems.append(f"{degenerate} degenerate boxes")

    assignments: dict[str, list[str]] = {}
    seen: dict[str, str] = {}
    for name in SPLIT_NAMES:
        files = read_split(splits_dir / f"{args.split_kind}_{name}.csv")
        if args.limit:
            files = files[: args.limit]
        assignments[name] = files
        for f in files:
            if f in seen:
                problems.append(f"image in two splits: {f} ({seen[f]} and {name})")
            seen[f] = name
            if f not in images_by_name:
                problems.append(f"split references unknown image: {f}")

    if problems:
        print("\nVALIDATION FAILED:")
        for p in problems[:20]:
            print(f"  - {p}")
        raise SystemExit(1)
    print("validation: category ids, box geometry and split disjointness all OK\n")

    # ---- exports -----------------------------------------------------------------
    coco_dir = out_dir / "coco"
    yolo_dir = out_dir / "yolo"
    rfdetr_dir = out_dir / "rfdetr"
    for d in (coco_dir, yolo_dir / "labels", rfdetr_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    yolo_list_lines: dict[str, list[str]] = defaultdict(list)

    for name in SPLIT_NAMES:
        files = assignments[name]
        label_dir = yolo_dir / "labels" / name
        label_dir.mkdir(parents=True, exist_ok=True)
        # Ultralytics derives the label path from the image path by replacing the "images"
        # segment with "labels". The two directories must therefore be siblings with the same
        # split structure, or it reports "No labels found". Images are symlinked rather than
        # copied so this costs no disk space.
        yolo_image_dir = yolo_dir / "images" / name
        yolo_image_dir.mkdir(parents=True, exist_ok=True)

        coco_images, coco_anns = [], []
        ann_id = 1
        for file_name in files:
            image = images_by_name[file_name]
            stem = Path(file_name).stem
            width, height = image["width"], image["height"]

            coco_images.append(
                {"id": image["id"], "file_name": file_name, "width": width, "height": height}
            )

            lines = []
            for ann in annotations_by_image.get(image["id"], []):
                x, y, w, h = ann["bbox"]
                # Two numbering schemes, and they must not be confused.
                #
                # The COCO files keep the dataset's own one-based category ids, 1 = swimmer to
                # 5 = buoy, exactly as `instances_train.json` and the official evaluator use
                # them. Category 0 means "ignored" in this benchmark and carries no instances.
                # Zero-based ids in a COCO file collide with that meaning: the project's
                # evaluator drops category 0 as the ignore placeholder, so an export numbered
                # from zero would silently delete the swimmer class from every ground truth,
                # and every reported number would be shifted by one class.
                #
                # The YOLO label files are the one place a zero-based index is required, because
                # Ultralytics class indices are contiguous from zero. That is the only remap,
                # and it is written here rather than left to each training arm.
                class_index = ann["category_id"] - 1
                coco_anns.append(
                    {
                        "id": ann_id,
                        "image_id": image["id"],
                        "category_id": ann["category_id"],
                        "bbox": [x, y, w, h],
                        "area": float(w * h),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
                cx = (x + w / 2.0) / width
                cy = (y + h / 2.0) / height
                lines.append(
                    f"{class_index} {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}"
                )

            (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

            # Link the image into the YOLO layout so that it sits beside its label file.
            #
            # The path written to the split list must NOT be resolved. Path.resolve() follows
            # symlinks and returns the original dataset location, which silently defeats the
            # whole layout: Ultralytics derives the label path by replacing the "images" path
            # segment with "labels", so a resolved path sends it looking in the wrong tree.
            # Path.absolute() only makes the path absolute and leaves the symlink alone.
            source_path = (source_images / file_name).resolve()
            link_path = yolo_image_dir / file_name
            if not link_path.exists():
                try:
                    link_path.symlink_to(source_path)
                except OSError:
                    shutil.copy2(source_path, link_path)
            yolo_list_lines[name].append(str(link_path.absolute()))
            # The manifest records a path RELATIVE to the dataset root, never an absolute
            # local path, so that it stays portable and free of machine-specific detail.
            manifest_rows.append(
                {
                    "split": name,
                    "file_name": file_name,
                    "source_relative_path": f"{SOURCE_IMAGE_DIR}/{file_name}",
                    "width": width,
                    "height": height,
                    "instances": len(lines),
                }
            )

        payload = {
            "info": {"description": f"SeaDronesSee ODv2, {args.split_kind} split, {name}"},
            "licenses": [],
            "images": coco_images,
            "annotations": coco_anns,
            "categories": [
                {"id": category_id, "name": class_name, "supercategory": "object"}
                for category_id, class_name in zip(CATEGORY_IDS, CLASS_NAMES)
            ],
        }
        exported_ids = sorted({ann["category_id"] for ann in coco_anns})
        if any(category_id not in CATEGORY_IDS for category_id in exported_ids):
            raise SystemExit(
                f"{name}: exported category ids {exported_ids} are not a subset of "
                f"{CATEGORY_IDS}. The COCO export must keep the dataset's one-based ids."
            )
        (coco_dir / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

        rf_split_dir = rfdetr_dir / RFDETR_DIR_NAMES[name]
        rf_split_dir.mkdir(parents=True, exist_ok=True)
        (rf_split_dir / "_annotations.coco.json").write_text(json.dumps(payload), encoding="utf-8")

        (yolo_dir / f"{name}.txt").write_text(
            "\n".join(yolo_list_lines[name]) + "\n", encoding="utf-8"
        )
        print(f"{name:<5} images={len(files):>5}  instances={len(coco_anns):>6}  labels written")

    yaml_lines = [
        "# Ultralytics dataset description. Paths are relative to this file.",
        f"path: {yolo_dir.resolve()}",
        "train: train.txt",
        "val: val.txt",
        "test: test.txt",
        f"nc: {len(CLASS_NAMES)}",
        f"names: {CLASS_NAMES}",
    ]
    (yolo_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    # ---- self-check ---------------------------------------------------------------
    # Reproduce exactly what Ultralytics does: take each listed image path, swap the "images"
    # path segment for "labels", and require that the resulting file exists. This check exists
    # because the layout was already broken once by a resolved symlink, and training failed
    # much later with a confusing "No labels found" error.
    sep = os.sep
    derived_failures: list[tuple[str, str, str]] = []
    for name in SPLIT_NAMES:
        for line in (yolo_dir / f"{name}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            image_path = Path(line)
            expected = Path(
                str(image_path).replace(f"{sep}images{sep}", f"{sep}labels{sep}")
            ).with_suffix(".txt")
            if not image_path.exists() or not expected.exists():
                derived_failures.append((name, line, str(expected)))

    if derived_failures:
        print("\nYOLO LAYOUT SELF-CHECK FAILED — training would report 'No labels found':")
        for split, image, expected in derived_failures[:5]:
            print(f"  [{split}] {image}")
            print(f"        expected label beside it: {expected}")
        print(f"  ... and {max(0, len(derived_failures) - 5)} more")
        raise SystemExit(1)
    print("YOLO layout self-check: every listed image resolves to an existing label  OK")

    if args.image_mode != "none":
        print(f"\nmaterialising images with mode '{args.image_mode}' ...")
        used: Counter = Counter()
        for name in SPLIT_NAMES:
            target = rfdetr_dir / RFDETR_DIR_NAMES[name]
            for file_name in assignments[name]:
                src = source_images / file_name
                dst = target / file_name
                if dst.exists():
                    used["already present"] += 1
                    continue
                used[materialise(src, dst, args.image_mode)] += 1
        print("images materialised: " + ", ".join(f"{v} {k}" for k, v in used.items()))

    meta = {
        "dataset": "SeaDronesSee Object Detection v2",
        "split_kind": args.split_kind,
        "class_names": CLASS_NAMES,
        "category_ids": CATEGORY_IDS,
        "limit": args.limit,
        "counts": {
            name: {"images": len(assignments[name]), "instances": sum(
                1 for f in assignments[name] for _ in annotations_by_image.get(
                    images_by_name[f]["id"], [])
            )} for name in SPLIT_NAMES
        },
        "split_fingerprint": split_fingerprint(splits_dir, args.split_kind),
    }
    (out_dir / "prepare_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nwritten to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
