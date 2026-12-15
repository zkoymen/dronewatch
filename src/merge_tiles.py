"""Invert the tiling: turn per-tile detections back into full-frame detections.

Tiled inference means the detector never sees a whole frame. It sees each 640-pixel crop
separately, so one object can be reported by several tiles at once - as a duplicate when it
sits in the overlap band, or as a truncated box when it straddles a border. This module puts
every tile detection back into frame coordinates using the manifest written by
``tile_dataset.py``, then removes duplicates with class-wise non-maximum suppression.

The output is an ordinary COCO detection file in **full-frame** coordinates, which is what
``coco_eval.py`` scores against the full-frame ground truth. Both the full-frame arm and the
tiled arm therefore produce files of exactly the same shape and are scored by the same code.

A note on what suppression can and cannot fix. The tile geometry is read from the manifest,
so no coordinate is recomputed or guessed. Two detections of the same object from overlapping
tiles land on nearly the same box and are merged. A detection of a *truncated* object is a
smaller box at the same location; whether it merges depends on how much was cut off, so the
merge reports how many detections touch a tile border. That count is a property of the
tiling, not a defect to be tuned away, and it is printed rather than hidden.

Usage::

    python src/merge_tiles.py merge --detections runs/arm_a/dets_tiles.json \
        --manifest prepared_tiled/tiles.csv --out runs/arm_a/dets_test.json

    python src/merge_tiles.py selftest
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# YOLO caps at 300 detections and RF-DETR evaluates at 500. One budget is applied to every
# arm so that a headline difference is never a difference in detection budget.
DEFAULT_MAX_DET = 300

# Applied per (image, class) before suppression. Suppression is quadratic in the number of
# candidates, and a tile detector at a low confidence threshold can emit thousands per frame;
# keeping the strongest candidates first changes nothing that could survive suppression later.
DEFAULT_PRE_NMS_CAP = 1000


def load_manifest(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    manifest = {}
    for row in rows:
        manifest[row["tile"]] = {
            "x0": int(row["x0"]),
            "y0": int(row["y0"]),
            "width": int(row["width"]),
            "height": int(row["height"]),
            "frame_width": int(row["frame_width"]),
            "frame_height": int(row["frame_height"]),
            "image_id": int(row["image_id"]),
            "source": row["source"],
            "split": row["split"],
        }
    return manifest


def to_frame_space(detections: list[dict], manifest: dict[str, dict]) -> tuple[list[dict], dict]:
    """Shift every tile-local box by its tile offset."""
    frame_detections: list[dict] = []
    stats = {"tile_detections": len(detections), "unknown_tiles": 0, "edge_touching": 0}
    for det in detections:
        entry = manifest.get(det["tile"])
        if entry is None:
            stats["unknown_tiles"] += 1
            continue
        x, y, w, h = (float(value) for value in det["bbox"])
        x0, y0 = entry["x0"], entry["y0"]
        # A tile is a native-resolution crop, so the mapping is a translation. If a tile were
        # ever resized on the way in, the scale would have to be applied here as well.
        if abs(entry["width"] - det.get("tile_width", entry["width"])) > 0:
            raise SystemExit(f"tile {det['tile']} was resized; merging would be wrong")
        if x <= 0.5 or y <= 0.5 or x + w >= entry["width"] - 0.5 or y + h >= entry["height"] - 0.5:
            stats["edge_touching"] += 1
        frame_detections.append(
            {
                "image_id": entry["image_id"],
                "category_id": int(det["category_id"]),
                "bbox": [x + x0, y + y0, w, h],
                "score": float(det["score"]),
            }
        )
    return frame_detections, stats


def _iou_matrix(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one ``[x, y, w, h]`` box against a stack of them."""
    if len(boxes) == 0:
        return np.zeros(0)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    overlap = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - overlap
    return np.where(union > 0, overlap / np.maximum(union, 1e-12), 0.0)


def suppress(detections: list[dict], iou_threshold: float, max_det: int,
             pre_nms_cap: int) -> tuple[list[dict], dict]:
    """Class-wise greedy non-maximum suppression, per image, keeping the highest scores."""
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for det in detections:
        grouped[(det["image_id"], det["category_id"])].append(det)

    kept: list[dict] = []
    capped = 0
    for _key, group in grouped.items():
        group.sort(key=lambda det: -det["score"])
        if len(group) > pre_nms_cap:
            capped += len(group) - pre_nms_cap
            group = group[:pre_nms_cap]
        boxes = np.array([det["bbox"] for det in group], dtype=float)
        alive = np.ones(len(group), dtype=bool)
        for index in range(len(group)):
            if not alive[index]:
                continue
            overlapping = _iou_matrix(boxes[index], boxes[index + 1:]) > iou_threshold
            alive[index + 1:][overlapping] = False
        for index in np.flatnonzero(alive)[:max_det]:
            kept.append(group[int(index)])

    return kept, {"capped_before_nms": capped, "suppressed": len(detections) - len(kept)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    merge = sub.add_parser("merge", help="merge per-tile detections into full-frame detections")
    merge.add_argument("--detections", required=True, help="tile-space COCO detections")
    merge.add_argument("--manifest", required=True, help="tiles.csv written by tile_dataset.py")
    merge.add_argument("--out", required=True)
    merge.add_argument("--nms-iou", type=float, default=0.5)
    merge.add_argument("--max-det", type=int, default=DEFAULT_MAX_DET)
    merge.add_argument("--pre-nms-cap", type=int, default=DEFAULT_PRE_NMS_CAP)

    sub.add_parser("selftest", help="check the merge on a synthetic two-tile case")

    args = parser.parse_args()
    if args.command == "selftest":
        selftest()
        return

    manifest = load_manifest(Path(args.manifest))
    detections = json.loads(Path(args.detections).read_text(encoding="utf-8"))
    frame_detections, stats = to_frame_space(detections, manifest)
    kept, merge_stats = suppress(frame_detections, args.nms_iou, args.max_det, args.pre_nms_cap)
    kept.sort(key=lambda det: (det["image_id"], det["category_id"], -det["score"]))

    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(kept), encoding="utf-8")

    images = len({det["image_id"] for det in kept})
    report = {
        "manifest_tiles": len(manifest),
        **stats,
        **merge_stats,
        "frame_detections": len(kept),
        "images_with_detections": images,
        "nms_iou": args.nms_iou,
        "max_det": args.max_det,
    }
    (destination.with_suffix(".merge_summary.json")).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if stats["tile_detections"]:
        print(f"edge-touching share: "
              f"{stats['edge_touching'] / stats['tile_detections']:.3f} of tile detections")
    print(f"wrote {destination} ({len(kept)} full-frame detections)")


def selftest() -> None:
    """Two overlapping tiles, one object fully visible in both, one truncated by a border.

    The expected behaviour is stated up front: the fully visible duplicate merges, and the
    truncated pair does not, because half of an object against a whole one has an IoU of
    exactly 0.5 and suppression is strictly greater-than. Reproducing the outcome here means
    a later change to the merge geometry fails loudly instead of moving every number quietly.
    """
    manifest = {
        "t0.jpg": {"x0": 0, "y0": 0, "width": 640, "height": 500,
                   "frame_width": 1000, "frame_height": 500, "image_id": 7,
                   "source": "a.jpg", "split": "test"},
        "t1.jpg": {"x0": 360, "y0": 0, "width": 640, "height": 500,
                   "frame_width": 1000, "frame_height": 500, "image_id": 7,
                   "source": "a.jpg", "split": "test"},
    }
    detections = [
        # object A at frame (400, 200, 60, 60): fully inside both tiles
        {"tile": "t0.jpg", "category_id": 1, "bbox": [400, 200, 60, 60], "score": 0.9},
        {"tile": "t1.jpg", "category_id": 1, "bbox": [40, 200, 60, 60], "score": 0.8},
        # object B at frame (600, 100, 80, 80): cut in half by the border at x = 640
        {"tile": "t0.jpg", "category_id": 2, "bbox": [600, 100, 40, 80], "score": 0.7},
        {"tile": "t1.jpg", "category_id": 2, "bbox": [240, 100, 80, 80], "score": 0.6},
    ]
    frame_detections, stats = to_frame_space(detections, manifest)
    kept, _merge_stats = suppress(frame_detections, 0.5, 300, 1000)

    problems = []
    class_one = [det for det in kept if det["category_id"] == 1]
    class_two = [det for det in kept if det["category_id"] == 2]
    if len(class_one) != 1:
        problems.append(f"the fully visible duplicate did not merge: {len(class_one)} kept")
    elif class_one[0]["bbox"] != [400.0, 200.0, 60.0, 60.0]:
        problems.append(f"merged box is wrong: {class_one[0]['bbox']}")
    elif abs(class_one[0]["score"] - 0.9) > 1e-9:
        problems.append("merging did not keep the higher-scoring box")
    if len(class_two) != 2:
        problems.append(f"the truncated pair changed behaviour: {len(class_two)} kept")
    # Exactly one of the four tile detections touches its tile border: the 40-pixel-wide
    # remnant of object B in the first tile. The other three sit clear of every edge.
    if stats["edge_touching"] != 1:
        problems.append(f"edge-touching count is {stats['edge_touching']}, expected 1")

    if problems:
        print("MERGE SELFTEST FAILED")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    print("merge selftest  OK")
    print("  fully visible duplicate across two tiles -> merged, higher score kept")
    print("  half-visible object across a border      -> 2 detections survive (IoU is exactly")
    print("     the 0.5 threshold, and suppression is strictly greater-than)")
    print(f"  edge-touching tile detections            -> {stats['edge_touching']} of 4")

if __name__ == "__main__":
    main()
