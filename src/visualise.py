"""Draw what a detector actually produced, next to what it should have produced.

A table says a model scored 0.45. It does not say whether it finds objects and misplaces them,
finds nothing, or calls every swell a swimmer. Those are three different failures with three
different fixes, and one rendered image each settles which one it is.

Ground truth is drawn thin and green, predictions thick and red with their confidence, on the same
frame. Images are downscaled for display so a 4K frame is viewable; the boxes are scaled with it.

Usage::

    python src/visualise.py --gt prepared/coco/test.json \\
        --detections runs/arm_a_yolo26_tiled/eval_tiled/dets_test.json \\
        --images /content/dataset/images/train --out runs/arm_a_yolo26_tiled/figures
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

CLASS_NAMES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
CATEGORY_TO_INDEX = {index + 1: index for index in range(len(CLASS_NAMES))}


def load(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def gt_by_image(gt: dict) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for annotation in gt["annotations"]:
        grouped.setdefault(annotation["image_id"], []).append(annotation)
    return grouped


def det_by_image(detections: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for detection in detections:
        grouped.setdefault(detection["image_id"], []).append(detection)
    return grouped


def draw(image, annotations: list[dict], detections: list[dict], colour_gt, colour_dt,
         min_conf: float, scale: float):
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    for annotation in annotations:
        x, y, w, h = annotation["bbox"]
        index = CATEGORY_TO_INDEX.get(annotation["category_id"], 0)
        draw.rectangle(
            [x * scale, y * scale, (x + w) * scale, (y + h) * scale],
            outline=colour_gt, width=2,
        )
        draw.text((x * scale + 3, y * scale + 2), CLASS_NAMES[index], fill=colour_gt)

    shown = 0
    for detection in detections:
        if detection["score"] < min_conf:
            continue
        x, y, w, h = detection["bbox"]
        index = CATEGORY_TO_INDEX.get(detection["category_id"], 0)
        draw.rectangle(
            [x * scale, y * scale, (x + w) * scale, (y + h) * scale],
            outline=colour_dt, width=3,
        )
        draw.text(
            (x * scale + 3, (y + h) * scale + 1),
            f"{CLASS_NAMES[index]} {detection['score']:.2f}", fill=colour_dt,
        )
        shown += 1
    return shown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gt", required=True, help="ground-truth COCO json for the split")
    parser.add_argument("--detections", required=True, help="COCO detections in frame space")
    parser.add_argument("--images", required=True, help="directory holding the source frames")
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=6, help="how many frames to render")
    parser.add_argument("--min-conf", type=float, default=0.25)
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stratify",
        choices=["busiest", "random"],
        default="busiest",
        help="busiest frames show the most ground truth, and therefore the most to get wrong",
    )
    args = parser.parse_args()

    from PIL import Image

    gt = load(Path(args.gt))
    detections = load(Path(args.detections))
    by_gt = gt_by_image(gt)
    by_det = det_by_image(detections)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = [image for image in gt["images"] if by_gt.get(image["id"])]
    if args.stratify == "busiest":
        candidates.sort(key=lambda image: -len(by_gt[image["id"]]))
        chosen = candidates[: args.count]
    else:
        rng = random.Random(args.seed)
        chosen = rng.sample(candidates, min(args.count, len(candidates)))

    written = 0
    for image in chosen:
        source = Path(args.images) / image["file_name"]
        if not source.exists():
            print(f"  missing {source}; skipped")
            continue
        with Image.open(source) as handle:
            frame = handle.convert("RGB")
        scale = min(1.0, args.max_side / max(frame.size))
        if scale < 1.0:
            frame = frame.resize(
                (round(frame.width * scale), round(frame.height * scale)), Image.LANCZOS
            )
        shown = draw(frame, by_gt.get(image["id"], []), by_det.get(image["id"], []),
                     (0, 200, 0), (255, 40, 40), args.min_conf, scale)
        destination = out_dir / f"{Path(image['file_name']).stem}_prediction.png"
        frame.save(destination)
        written += 1
        print(f"  {destination.name}: {len(by_gt.get(image['id'], []))} ground truth, "
              f"{shown} predicted above {args.min_conf}")

    print(f"\n{written} figures in {out_dir}")
    print("green = ground truth, red = prediction; boxes are drawn on the same frame")


if __name__ == "__main__":
    main()
