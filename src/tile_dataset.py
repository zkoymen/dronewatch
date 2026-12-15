"""Cut full frames into overlapping tiles so that small objects stay large.

Why this exists
---------------
At a 640-pixel input the median object in this dataset is about 8 pixels across. Tiling
changes the question the network is asked: instead of "find this 8-pixel object inside a
640-pixel view of a 4K frame" it becomes "find this 40-pixel object inside a 640-pixel crop
of that frame". The object is the same; the pixel budget spent on it is not.

The rule that matters, and the reason this module is shared by both directions of the
pipeline: **training and inference must use the same tiling.** A detector trained on
640-pixel crops and then applied to whole 4K frames is shown objects at one scale and asked
to find them at another. ``merge_tiles.py`` inverts exactly the geometry this file writes.

Design choices, each of them measurable rather than assumed
-----------------------------------------------------------
* Tiles are cut at native resolution; nothing is resized here. A tile of a 3840x2160 frame
  therefore shows objects exactly as large as the sensor recorded them.
* A frame smaller than the tile yields a single tile equal to the frame. Nothing is padded:
  zero-padding would inject a black-border distribution that the model never meets in real
  imagery.
* Ground-truth boxes are clipped to the tile. A box survives in a tile only if at least
  ``--min-visible`` of its area remains and its clipped sides are at least ``--min-side``
  pixels. Boxes of 2 pixels or less are dropped everywhere, mirroring the filter Ultralytics
  applies to its own targets, so the exported labels contain nothing the trainer will delete.
* ``--assign center`` places each box in exactly one tile, the one showing the largest part
  of it. ``--assign visible`` places a box in every tile where it is sufficiently visible.
  The first avoids duplicating objects across overlapping tiles; the second avoids showing a
  partial object as unlabelled background. Both are implemented because the right trade is a
  measurement, not an opinion - ``stats`` reports the placement factor for each.
* Only tiles containing at least one object are kept, plus a seeded sample of empty-water
  tiles at ``--background-ratio``. Without that sample the model would train almost
  exclusively on frames that contain something, and would have no reason to stay quiet on
  open water - which is most of what it will see at inference time.

Usage::

    # geometry only, no image decoding: how many tiles would each setting produce?
    python src/tile_dataset.py stats --dataset /path/to/seadronessee-odv2

    # write the tiles, the labels and a manifest that records where each tile came from
    python src/tile_dataset.py build --dataset /path/to/seadronessee-odv2 \
        --out prepared_tiled --tile 640 --stride 512 --assign center --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits_io import read_split_files, split_fingerprint  # noqa: E402

CLASS_NAMES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
SPLIT_NAMES = ("train", "val", "test")
SOURCE_IMAGE_DIR = "images/train"
SOURCE_ANNOTATION = "annotations/instances_train.json"
TILE_SUFFIX = ".jpg"

# Mirrors the filter Ultralytics applies to its own targets: a box with a side of 2 pixels
# or less is deleted before the model ever sees it. Exporting it anyway would only add noise.
DEGENERATE_SIDE = 2.0


# ----------------------------------------------------------------------------- geometry


def axis_positions(length: int, tile: int, stride: int) -> list[int]:
    """Tile offsets along one axis: a fixed stride, plus a final tile flush with the edge.

    The last step is often shorter than ``stride``. That is deliberate: it guarantees the
    far edge of the frame is covered, which a pure ``range(0, length - tile, stride)`` does
    not.
    """
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile + 1, stride))
    if positions[-1] != length - tile:
        positions.append(length - tile)
    return positions


def tile_grid(width: int, height: int, tile: int, stride: int) -> list[tuple[int, int, int, int]]:
    """Every tile of one image as ``(x0, y0, width, height)``, in row-major order."""
    return [
        (x, y, min(tile, width - x), min(tile, height - y))
        for y in axis_positions(height, tile, stride)
        for x in axis_positions(width, tile, stride)
    ]


def plan_image(
    width: int,
    height: int,
    boxes: list[tuple[int, float, float, float, float]],
    tile: int,
    stride: int,
    assign: str,
    min_visible: float,
    min_side: float,
) -> tuple[list[tuple[int, int, int, int, tuple]], list[tuple[int, int, int, int, tuple]], dict]:
    """Place the boxes of one image into tiles.

    Returns ``(positive_tiles, background_tiles, counters)``. A tile is
    ``(x0, y0, width, height, labels)`` with one normalised ``(class, cx, cy, w, h)`` label
    per placed box.

    ``counters`` includes ``partial_appearances_unlabelled``: pairs of (object, tile) where a
    recognisable but truncated part of the object is shown in a tile that does not label it.
    That is inherent to cutting frames apart - an object straddling a border has to be either
    annotated in a truncated form or declared background - and the export reports how often
    it happens rather than hiding it.
    """
    tiles = tile_grid(width, height, tile, stride)
    labels: list[list[tuple]] = [[] for _ in tiles]
    placed = [False] * len(boxes)
    unlabelled_partial = 0
    skipped_degenerate = 0

    for index, (class_index, bx, by, bw, bh) in enumerate(boxes):
        if bw <= DEGENERATE_SIDE or bh <= DEGENERATE_SIDE:
            skipped_degenerate += 1
            continue

        box_area = bw * bh
        centre_x, centre_y = bx + bw / 2.0, by + bh / 2.0
        candidates: list[tuple[int, float, tuple]] = []

        for tile_index, (x0, y0, tw, th) in enumerate(tiles):
            visible_x1, visible_y1 = max(bx, x0), max(by, y0)
            visible_x2, visible_y2 = min(bx + bw, x0 + tw), min(by + bh, y0 + th)
            visible_w, visible_h = visible_x2 - visible_x1, visible_y2 - visible_y1
            if visible_w <= 0 or visible_h <= 0:
                continue
            visible = visible_w * visible_h
            fraction = visible / box_area
            if assign == "center" and not (x0 <= centre_x < x0 + tw and y0 <= centre_y < y0 + th):
                # Not this box's tile. If a recognisable part of the object is showing here
                # anyway, the label file will call it background.
                if 0.05 <= fraction < 0.95:
                    unlabelled_partial += 1
                continue
            if min(visible_w, visible_h) < min_side or fraction < min_visible:
                if fraction >= 0.05:
                    unlabelled_partial += 1
                continue
            candidates.append(
                (
                    tile_index,
                    visible,
                    (
                        class_index,
                        (visible_x1 - x0 + visible_w / 2.0) / tw,
                        (visible_y1 - y0 + visible_h / 2.0) / th,
                        visible_w / tw,
                        visible_h / th,
                    ),
                )
            )

        if assign == "center":
            # Exactly one tile wins: the one that shows the largest part of the object. Every
            # other candidate is a truncated duplicate and is reported above.
            if candidates:
                tile_index, _visible, label = max(candidates, key=lambda item: item[1])
                labels[tile_index].append(label)
                placed[index] = True
                for other_index, _other_visible, _label in candidates:
                    if other_index != tile_index:
                        unlabelled_partial += 1
        else:
            for tile_index, _visible, label in candidates:
                labels[tile_index].append(label)
                placed[index] = True

    positive, background = [], []
    for tile_index, geometry in enumerate(tiles):
        if labels[tile_index]:
            positive.append((*geometry, tuple(labels[tile_index])))
        else:
            background.append((*geometry, ()))

    counters = {
        "instances_never_placed": sum(1 for flag in placed if not flag) + skipped_degenerate,
        "degenerate_boxes_dropped": skipped_degenerate,
        "partial_appearances_unlabelled": unlabelled_partial,
    }
    return positive, background, counters


def _percentiles(values: list[float], points=(50, 90, 99)) -> dict[str, float]:
    if not values:
        return {f"p{p}": 0.0 for p in points}
    ordered = sorted(values)
    out = {}
    for point in points:
        position = min(len(ordered) - 1, int(round(point / 100.0 * (len(ordered) - 1))))
        out[f"p{point}"] = round(ordered[position], 2)
    return out


# ------------------------------------------------------------------------------- input


def load_annotations(dataset: Path) -> dict:
    with (dataset / SOURCE_ANNOTATION).open(encoding="utf-8") as handle:
        return json.load(handle)


def boxes_by_image(annotations: dict) -> dict[int, list[tuple]]:
    grouped: dict[int, list[tuple]] = {}
    for ann in annotations["annotations"]:
        grouped.setdefault(ann["image_id"], []).append(
            (ann["category_id"] - 1, *[float(value) for value in ann["bbox"]])
        )
    return grouped


def plan_split(
    images_by_name: dict,
    ann_by_image: dict,
    file_names: list[str],
    tile: int,
    stride: int,
    assign: str,
    min_visible: float,
    min_side: float,
) -> tuple[dict, dict]:
    """Plan every image of one split. Pure geometry: no image is opened."""
    plans: dict[str, dict] = {}
    totals = {
        "images": 0,
        "positive_tiles": 0,
        "background_candidates": 0,
        "instances": 0,
        "instances_placed": 0,
        "instances_never_placed": 0,
        "degenerate_boxes_dropped": 0,
        "partial_appearances_unlabelled": 0,
    }
    class_counter: Counter = Counter()
    tile_sizes: list[float] = []
    frame_sizes: list[float] = []

    for file_name in file_names:
        image = images_by_name[file_name]
        boxes = ann_by_image.get(image["id"], [])
        positive, background, counters = plan_image(
            image["width"], image["height"], boxes, tile, stride, assign, min_visible, min_side
        )
        plans[file_name] = {
            "width": image["width"],
            "height": image["height"],
            "image_id": image["id"],
            "positive": positive,
            "background": background,
        }

        # The same object measured twice: how large it is inside a native-resolution tile,
        # and how large it would be in a whole frame squeezed to 640 pixels.
        downscale = min(1.0, 640.0 / max(image["width"], image["height"]))
        for tile_entry in positive:
            for class_index, _cx, _cy, box_w, box_h in tile_entry[4]:
                class_counter[class_index] += 1
                tile_sizes.append(max(box_w * tile_entry[2], box_h * tile_entry[3]))
                frame_sizes.append(max(box_w * tile_entry[2], box_h * tile_entry[3]) * downscale)

        totals["images"] += 1
        totals["positive_tiles"] += len(positive)
        totals["background_candidates"] += len(background)
        totals["instances"] += len(boxes)
        for key in ("instances_never_placed", "degenerate_boxes_dropped",
                    "partial_appearances_unlabelled"):
            totals[key] += counters[key]

    totals["instances_placed"] = sum(class_counter.values())
    totals["per_class_placed"] = {
        CLASS_NAMES[index]: class_counter.get(index, 0) for index in range(len(CLASS_NAMES))
    }
    totals["object_side_px_tile_space"] = _percentiles(tile_sizes)
    totals["object_side_px_full_frame_640"] = _percentiles(frame_sizes)
    totals["tiles_per_image"] = round(totals["positive_tiles"] / max(1, totals["images"]), 2)
    totals["placement_factor"] = round(
        totals["instances_placed"] / max(1, totals["instances"]), 3
    )
    return plans, totals


# -------------------------------------------------------------------------- statistics


def run_stats(args) -> None:
    dataset, splits_dir = Path(args.dataset), Path(args.splits)
    annotations = load_annotations(dataset)
    images_by_name = {image["file_name"]: image for image in annotations["images"]}
    ann_by_image = boxes_by_image(annotations)

    combinations = [
        (mode, stride) for mode in args.assign_modes for stride in args.strides
    ]
    print(f"tile size {args.tile}, modes {args.assign_modes}, strides {args.strides}")
    print(f"min_visible {args.min_visible}, min_side {args.min_side} px\n")

    for split in SPLIT_NAMES:
        file_names = read_split_files(splits_dir / f"{args.split_kind}_{split}.csv")
        print(f"=== {split}: {len(file_names)} images ===")
        header = (
            f"{'mode':<8}{'stride':>7}{'tiles/img':>11}{'instances':>11}"
            f"{'placed':>10}{'placed/total':>13}{'never placed':>14}{'partial-unlabelled':>20}"
        )
        print(header)
        print("-" * len(header))
        results = {}
        for mode, stride in combinations:
            _plans, totals = plan_split(
                images_by_name, ann_by_image, file_names, args.tile, stride, mode,
                args.min_visible, args.min_side,
            )
            results[(mode, stride)] = totals
            print(
                f"{mode:<8}{stride:>7}{totals['tiles_per_image']:>11}"
                f"{totals['instances']:>11}{totals['instances_placed']:>10}"
                f"{totals['placement_factor']:>13}{totals['instances_never_placed']:>14}"
                f"{totals['partial_appearances_unlabelled']:>20}"
            )
        print()

        best = results[(args.assign_modes[0], args.strides[0])]
        print("object side in pixels, first combination above:")
        print(f"  inside a native-resolution tile : {best['object_side_px_tile_space']}")
        print(f"  in a whole frame scaled to 640  : {best['object_side_px_full_frame_640']}")
        print(f"  per class, placed instances     : {best['per_class_placed']}")
        print()


# ------------------------------------------------------------------------------- build


def _write_tiles(task: dict) -> dict:
    """Crop and write the tiles of one source image. Runs in a worker process.

    Already-written tiles are left alone, so an interrupted build resumes instead of starting
    again. The label is written before the image and the image is moved into place atomically,
    which makes "the tile file exists" a reliable statement that the pair is complete: a
    half-written JPEG never appears under its real name, and a crash between the two leaves a
    label without an image, which the next run rewrites.
    """
    from PIL import Image

    source = Path(task["source"])
    written = []
    reused = 0
    with Image.open(source) as handle:
        if handle.mode != "RGB":
            handle = handle.convert("RGB")
        for split, x0, y0, tw, th, labels in task["tiles"]:
            tile_name = f"{source.stem}__x{x0}_y{y0}{TILE_SUFFIX}"
            tile_path = Path(task["image_dir"]) / tile_name
            label_path = Path(task["label_dir"]) / f"{Path(tile_name).stem}.txt"

            if tile_path.exists() and label_path.exists():
                reused += 1
            else:
                label_path.write_text(
                    "\n".join(
                        f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in labels
                    )
                    + "\n",
                    encoding="utf-8",
                )
                tile = handle.crop((x0, y0, x0 + tw, y0 + th))
                if tile.size != (tw, th):
                    raise RuntimeError(
                        f"crop of {source.name} at ({x0},{y0}) gave {tile.size}, "
                        f"expected {(tw, th)}"
                    )
                partial = tile_path.with_name(tile_path.name + ".partial")
                tile.save(partial, format="JPEG", quality=task["quality"], subsampling=0)
                os.replace(partial, tile_path)

            written.append(
                {
                    "split": split,
                    "tile": tile_name,
                    "source": source.name,
                    "x0": x0,
                    "y0": y0,
                    "width": tw,
                    "height": th,
                    "frame_width": task["frame_width"],
                    "frame_height": task["frame_height"],
                    "instances": len(labels),
                    "image_id": task["image_id"],
                }
            )
    return {"source": source.name, "tiles": written, "reused": reused}


def run_build(args) -> None:
    dataset, splits_dir, out_dir = Path(args.dataset), Path(args.splits), Path(args.out)
    annotations = load_annotations(dataset)
    images_by_name = {image["file_name"]: image for image in annotations["images"]}
    ann_by_image = boxes_by_image(annotations)
    source_images = dataset / SOURCE_IMAGE_DIR

    splits = args.only_splits
    plans: dict[str, dict] = {}
    totals: dict[str, dict] = {}
    for split in splits:
        file_names = read_split_files(splits_dir / f"{args.split_kind}_{split}.csv")
        if args.limit:
            file_names = file_names[: args.limit]
        plans[split], totals[split] = plan_split(
            images_by_name, ann_by_image, file_names, args.tile, args.stride, args.assign,
            args.min_visible, args.min_side,
        )
        print(
            f"{split:<5} images={totals[split]['images']:>5}  "
            f"positive tiles={totals[split]['positive_tiles']:>7}  "
            f"instances placed={totals[split]['instances_placed']:>7}/"
            f"{totals[split]['instances']:<7} "
            f"never placed={totals[split]['instances_never_placed']}"
        )

    # Empty-water tiles are sampled once, with a recorded seed, so the export is reproducible.
    rng = random.Random(args.seed)
    chosen_background: dict[str, list] = {}
    for split in splits:
        candidates = []
        for file_name, plan in plans[split].items():
            for geometry in plan["background"]:
                candidates.append((file_name, geometry))
        candidates.sort(key=lambda item: (item[0], item[1][1], item[1][0]))
        wanted = int(round(args.background_ratio * totals[split]["positive_tiles"]))
        wanted = min(wanted, len(candidates))
        chosen_background[split] = rng.sample(candidates, wanted) if wanted else []
        print(f"{split:<5} background tiles kept {wanted} of {len(candidates)} candidates "
              f"(tiles this epoch: {totals[split]['positive_tiles'] + wanted})")

    print()
    tasks = []
    for split in splits:
        image_dir = out_dir / "yolo" / "images" / split
        label_dir = out_dir / "yolo" / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        background_by_file: dict[str, list] = {}
        for file_name, geometry in chosen_background[split]:
            background_by_file.setdefault(file_name, []).append(geometry)

        for file_name, plan in plans[split].items():
            tiles = [(split, *entry) for entry in plan["positive"]]
            tiles += [(split, *geometry) for geometry in background_by_file.get(file_name, [])]
            if not tiles:
                continue
            tasks.append(
                {
                    "source": str(source_images / file_name),
                    "image_dir": str(image_dir),
                    "label_dir": str(label_dir),
                    "quality": args.quality,
                    "frame_width": plan["width"],
                    "frame_height": plan["height"],
                    "image_id": plan["image_id"],
                    "tiles": tiles,
                }
            )

    print(f"writing {sum(len(task['tiles']) for task in tasks)} tiles "
          f"from {len(tasks)} source images with {args.workers} workers ...")
    print("tiles already on disk are kept, so an interrupted build can be re-run safely")
    manifest: list[dict] = []
    done = 0
    reused_total = 0
    if args.workers <= 1:
        # Serial path. Kept because a worker pool is not always available - some sandboxes
        # refuse to create the pipes multiprocessing needs, and a build that cannot run at
        # all is worse than a slow one.
        for task in tasks:
            result = _write_tiles(task)
            manifest += result["tiles"]
            reused_total += result["reused"]
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} images ({reused_total} tiles reused)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(_write_tiles, tasks, chunksize=4):
                manifest += result["tiles"]
                reused_total += result["reused"]
                done += 1
                if done % 100 == 0 or done == len(tasks):
                    print(f"  {done}/{len(tasks)} images ({reused_total} tiles reused)", flush=True)

    manifest.sort(key=lambda row: (row["split"], row["tile"]))
    if reused_total:
        print(f"{reused_total} tiles were already on disk and were reused")
    with (out_dir / "tiles.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    # ---- data descriptions and self-checks ---------------------------------------
    yolo_dir = out_dir / "yolo"
    for split in splits:
        rows = [row for row in manifest if row["split"] == split]
        lines = [str((yolo_dir / "images" / split / row["tile"]).absolute()) for row in rows]
        (yolo_dir / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{split:<5} tile files written: {len(rows)}")

    def data_yaml(val_source: str) -> str:
        # No "test:" key on purpose. The tiled export does not materialise the test split -
        # tiled inference cuts those tiles in memory - and a key pointing at the validation
        # files would invite a later run to report a validation score as a test score.
        return "\n".join(
            [
                "# Ultralytics dataset description. Paths are relative to this file.",
                f"path: {yolo_dir.resolve()}",
                "train: train.txt",
                f"val: {val_source}.txt",
                f"nc: {len(CLASS_NAMES)}",
                f"names: {CLASS_NAMES}",
            ]
        ) + "\n"

    (yolo_dir / "data.yaml").write_text(data_yaml("val"), encoding="utf-8")

    # Ultralytics derives the label path from the image path by replacing the "images" segment
    # with "labels". The full-frame export was already broken once by this exact rule, so it is
    # reproduced here and the export refuses to finish if any derived path is missing.
    failures = []
    for split in splits:
        for line in (yolo_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            image_path = Path(line.strip())
            expected = Path(str(image_path).replace("images", "labels")).with_suffix(".txt")
            if not image_path.exists() or not expected.exists():
                failures.append((split, line, str(expected)))
    if failures:
        print("\nTILE LAYOUT SELF-CHECK FAILED - training would report 'No labels found':")
        for split, image, expected in failures[:5]:
            print(f"  [{split}] {image}\n        expected label beside it: {expected}")
        raise SystemExit(1)
    print("layout self-check: every listed tile resolves to an existing label  OK")

    # Every tile on disk must have the size the manifest claims. Reading a JPEG header does
    # not decode the pixels, so this is cheap enough to run over the whole export.
    from PIL import Image

    mismatches = 0
    for row in manifest:
        path = yolo_dir / "images" / row["split"] / row["tile"]
        with Image.open(path) as handle:
            if handle.size != (row["width"], row["height"]):
                mismatches += 1
                if mismatches <= 5:
                    print(f"  size mismatch: {row['tile']} is {handle.size}, "
                          f"manifest says {(row['width'], row['height'])}")
    if mismatches:
        raise SystemExit(f"{mismatches} tiles on disk do not match the manifest")
    print(f"geometry self-check: all {len(manifest)} tiles on disk match the manifest  OK")

    # The strongest available check on the geometry: a tile must be pixel-identical to the
    # region of the source frame it claims to come from. A wrong offset would still produce
    # tiles of the right size and labels of the right shape, and would corrupt every
    # downstream coordinate silently - including the merge back to frame space.
    import numpy as np
    from PIL import Image

    rng_check = random.Random(args.seed + 1)
    sample = manifest if len(manifest) <= args.verify_tiles else rng_check.sample(
        manifest, args.verify_tiles
    )
    pixel_failures = []
    for row in sample:
        with Image.open(source_images / row["source"]) as frame, \
                Image.open(yolo_dir / "images" / row["split"] / row["tile"]) as tile:
            expected = np.asarray(
                frame.convert("RGB").crop(
                    (row["x0"], row["y0"], row["x0"] + row["width"], row["y0"] + row["height"])
                ),
                dtype=np.int16,
            )
            actual = np.asarray(tile.convert("RGB"), dtype=np.int16)
        # JPEG is lossy, so the comparison allows for re-encoding: a tile cut from the wrong
        # place differs by far more than this, while a re-encoded one differs by a few levels.
        if expected.shape != actual.shape:
            pixel_failures.append(f"{row['tile']}: shape {actual.shape} vs {expected.shape}")
        elif float(np.abs(expected - actual).mean()) > 6.0:
            pixel_failures.append(
                f"{row['tile']}: mean absolute difference "
                f"{float(np.abs(expected - actual).mean()):.1f} from the source crop"
            )
    if pixel_failures:
        print("\nPIXEL ROUND-TRIP CHECK FAILED - tile offsets do not match the source frames:")
        for failure in pixel_failures[:5]:
            print(f"  - {failure}")
        raise SystemExit(1)
    print(f"pixel round-trip check: {len(sample)} sampled tiles are the source crops  OK")

    meta = {
        "dataset": "SeaDronesSee Object Detection v2",
        "split_kind": args.split_kind,
        "class_names": CLASS_NAMES,
        "limit": args.limit,
        "tiling": {
            "tile": args.tile,
            "stride": args.stride,
            "assign": args.assign,
            "min_visible": args.min_visible,
            "min_side": args.min_side,
            "background_ratio": args.background_ratio,
            "seed": args.seed,
            "seed_dataset": SOURCE_ANNOTATION,
        },
        "counts": {split: totals[split] for split in splits},
        "tiles_written": {
            split: sum(1 for row in manifest if row["split"] == split) for split in splits
        },
        "split_fingerprint": split_fingerprint(splits_dir, args.split_kind),
    }
    (out_dir / "tile_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nwritten to {out_dir.resolve()}")


# -------------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(target):
        target.add_argument("--dataset", required=True)
        target.add_argument("--splits", default="splits")
        target.add_argument("--split-kind", default="grouped", choices=["grouped", "random"])
        target.add_argument("--tile", type=int, default=640)
        target.add_argument("--stride", type=int, default=512)
        target.add_argument("--assign", default="center", choices=["center", "visible"])
        target.add_argument("--min-visible", type=float, default=0.3)
        target.add_argument("--min-side", type=float, default=4.0)

    stats = sub.add_parser("stats", help="tile geometry statistics, no image decoding")
    common(stats)
    stats.add_argument("--strides", type=int, nargs="+", default=[448, 512, 576])
    stats.add_argument("--assign-modes", nargs="+", default=["center", "visible"])

    build = sub.add_parser("build", help="write tiles, labels and a manifest")
    common(build)
    build.add_argument("--out", default="prepared_tiled")
    build.add_argument("--background-ratio", type=float, default=0.1)
    build.add_argument("--quality", type=int, default=92)
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--workers", type=int, default=4)
    build.add_argument("--verify-tiles", type=int, default=40,
                       help="how many tiles to check pixel-for-pixel against their source")
    build.add_argument("--limit", type=int, default=0, help="first N images per split")
    build.add_argument("--only-splits", nargs="+", default=list(SPLIT_NAMES))

    args = parser.parse_args()
    if args.tile % 32 != 0:
        raise SystemExit(f"tile size {args.tile} must be divisible by 32")
    if args.stride > args.tile:
        raise SystemExit("stride cannot exceed the tile size; that would leave gaps")
    (run_stats if args.command == "stats" else run_build)(args)


if __name__ == "__main__":
    main()
