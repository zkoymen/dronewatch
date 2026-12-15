"""COCO-style detection evaluation, implemented without third-party dependencies.

Why not pycocotools: it must run identically in the local environment and in Colab, it must
be readable in the report's methodology section, and it must be verifiable against a known
result. This module was validated by reproducing the average precision reported by an earlier
run of this project (see ``--expect``).

The implementation follows the pycocotools convention:

* greedy per-image matching by descending detection score, one ground-truth box per detection
* average precision is the mean over 101 interpolated recall points, for each IoU threshold
* AP is the mean over IoU thresholds 0.50 to 0.95 in steps of 0.05
* size bins are on bounding-box area in pixels: small < 32^2, medium < 96^2, large otherwise

Usage::

    python src/coco_eval.py --gt gt.json --dt dets.json --max-dets 100
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.50, 1.00, 0.05), 2)
RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)
AREA_RANGES = {
    "all": (0.0, 1e10),
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, 1e10),
}


def _bbox_iou_matrix(gt: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """IoU between every ground-truth box and every detection box. Both are x, y, w, h."""
    if gt.size == 0 or dt.size == 0:
        return np.zeros((gt.shape[0], dt.shape[0]))

    gx1, gy1 = gt[:, 0], gt[:, 1]
    gx2, gy2 = gt[:, 0] + gt[:, 2], gt[:, 1] + gt[:, 3]
    dx1, dy1 = dt[:, 0], dt[:, 1]
    dx2, dy2 = dt[:, 0] + dt[:, 2], dt[:, 1] + dt[:, 3]

    ix1 = np.maximum(gx1[:, None], dx1[None, :])
    iy1 = np.maximum(gy1[:, None], dy1[None, :])
    ix2 = np.minimum(gx2[:, None], dx2[None, :])
    iy2 = np.minimum(gy2[:, None], dy2[None, :])

    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    union = (gt[:, 2] * gt[:, 3])[:, None] + (dt[:, 2] * dt[:, 3])[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _match_image(gt: np.ndarray, dt: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Return a boolean array marking which detections are true positives.

    Detection rows are ``x, y, w, h, area, score``, so the score is the LAST column. Sorting
    by the wrong column silently produces a valid-looking but incorrect average precision --
    a bug that was caught here only because AP50 came out below AP75, which is essentially
    impossible.
    """
    matched = np.zeros(dt.shape[0], dtype=bool)
    if gt.size == 0 or dt.size == 0:
        return matched
    ious = _bbox_iou_matrix(gt, dt)
    taken = np.zeros(gt.shape[0], dtype=bool)
    # detections are processed in descending score order
    for det_index in np.argsort(-dt[:, -1], kind="stable"):
        candidates = np.where(~taken & (ious[:, det_index] >= iou_threshold))[0]
        if candidates.size:
            best = candidates[np.argmax(ious[candidates, det_index])]
            taken[best] = True
            matched[det_index] = True
    return matched


def _average_precision(tp: np.ndarray, fp: np.ndarray, n_gt: int) -> float:
    """101-point interpolated average precision, pycocotools style."""
    if n_gt == 0:
        return float("nan")
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, np.spacing(np.float64(1)))

    values = np.zeros(len(RECALL_THRESHOLDS))
    for i, threshold in enumerate(RECALL_THRESHOLDS):
        index = np.searchsorted(recall, threshold, side="left")
        if index == len(precision):
            break
        values[i] = np.max(precision[index:])
    return float(values.mean())


def evaluate_data(
    gt: dict,
    detections: list,
    max_dets: int = 100,
    min_score: float = 0.0,
    categories: list[int] | None = None,
) -> dict:
    """Score detections against ground truth already loaded into memory.

    Working on plain dictionaries rather than file paths is what makes stratified analysis
    possible: a subset of images can be sliced out and scored without touching the disk.
    """
    # Category 0 is the "ignored" placeholder and is never scored.
    available = sorted(c["id"] for c in gt["categories"] if c["id"] != 0)
    categories = available if categories is None else [c for c in categories if c in available]

    image_ids = {image["id"] for image in gt["images"]}
    gt_by_cat: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for ann in gt["annotations"]:
        if ann["category_id"] not in categories:
            continue
        x, y, w, h = ann["bbox"]
        gt_by_cat[ann["category_id"]].append(
            (ann["image_id"], np.array([x, y, w, h, float(w) * float(h)]))
        )

    dt_by_cat: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    dropped_unknown_image = 0
    for det in detections:
        if det["category_id"] not in categories or det["score"] < min_score:
            continue
        if det["image_id"] not in image_ids:
            dropped_unknown_image += 1
            continue
        x, y, w, h = det["bbox"]
        dt_by_cat[det["category_id"]].append(
            (det["image_id"], np.array([x, y, w, h, float(w) * float(h), det["score"]]))
        )

    # Cap detections per image, keeping the highest scores.
    for category in dt_by_cat:
        per_image: dict[int, list[np.ndarray]] = defaultdict(list)
        for image_id, box in dt_by_cat[category]:
            per_image[image_id].append(box)
        capped: list[tuple[int, np.ndarray]] = []
        for image_id, boxes in per_image.items():
            boxes.sort(key=lambda b: -b[5])
            capped.extend((image_id, b) for b in boxes[:max_dets])
        dt_by_cat[category] = capped

    results: dict[str, dict[str, float]] = {}
    per_category: dict[int, float] = {}

    for area_name, (amin, amax) in AREA_RANGES.items():
        aps = []
        for category in categories:
            gts = [(i, b) for i, b in gt_by_cat[category] if amin <= b[4] < amax]
            dts = [(i, b) for i, b in dt_by_cat[category] if amin <= b[4] < amax]
            n_gt = len(gts)

            gt_per_image: dict[int, list[np.ndarray]] = defaultdict(list)
            for image_id, box in gts:
                gt_per_image[image_id].append(box)
            dt_per_image: dict[int, list[np.ndarray]] = defaultdict(list)
            for image_id, box in dts:
                dt_per_image[image_id].append(box)

            category_aps = []
            for threshold in IOU_THRESHOLDS:
                tp_list, fp_list, score_list = [], [], []
                for image_id in set(gt_per_image) | set(dt_per_image):
                    g = np.array(gt_per_image.get(image_id, []))
                    d = np.array(dt_per_image.get(image_id, []))
                    if d.size == 0:
                        continue
                    matched = _match_image(g, d, float(threshold))
                    order = np.argsort(-d[:, 5], kind="stable")
                    tp_list.extend(matched[order].astype(float))
                    fp_list.extend((~matched[order]).astype(float))
                    score_list.extend(d[order, 5])

                if not tp_list:
                    continue
                order = np.argsort(-np.array(score_list), kind="stable")
                ap = _average_precision(
                    np.array(tp_list)[order], np.array(fp_list)[order], n_gt
                )
                if not np.isnan(ap):
                    category_aps.append(ap)

            if category_aps:
                aps.append(float(np.mean(category_aps)))
                if area_name == "all":
                    per_category[category] = float(np.mean(category_aps))

        results[area_name] = {"AP": float(np.mean(aps)) if aps else float("nan")}

        # AP50 and AP75 use the single corresponding IoU threshold.
        for label, target in (("AP50", 0.50), ("AP75", 0.75)):
            aps_t = []
            for category in categories:
                gts = [(i, b) for i, b in gt_by_cat[category] if amin <= b[4] < amax]
                dts = [(i, b) for i, b in dt_by_cat[category] if amin <= b[4] < amax]
                n_gt = len(gts)
                gt_per_image: dict[int, list[np.ndarray]] = defaultdict(list)
                for image_id, box in gts:
                    gt_per_image[image_id].append(box)
                dt_per_image: dict[int, list[np.ndarray]] = defaultdict(list)
                for image_id, box in dts:
                    dt_per_image[image_id].append(box)
                tp_list, fp_list, score_list = [], [], []
                for image_id in set(gt_per_image) | set(dt_per_image):
                    g = np.array(gt_per_image.get(image_id, []))
                    d = np.array(dt_per_image.get(image_id, []))
                    if d.size == 0:
                        continue
                    matched = _match_image(g, d, target)
                    order = np.argsort(-d[:, 5], kind="stable")
                    tp_list.extend(matched[order].astype(float))
                    fp_list.extend((~matched[order]).astype(float))
                    score_list.extend(d[order, 5])
                if not tp_list:
                    continue
                order = np.argsort(-np.array(score_list), kind="stable")
                ap = _average_precision(
                    np.array(tp_list)[order], np.array(fp_list)[order], n_gt
                )
                if not np.isnan(ap):
                    aps_t.append(ap)
            if aps_t:
                results[area_name][label] = float(np.mean(aps_t))

    return {
        "AP": results["all"]["AP"],
        "AP50": results["all"].get("AP50", float("nan")),
        "AP75": results["all"].get("AP75", float("nan")),
        "AP_small": results["small"]["AP"],
        "AP_medium": results["medium"]["AP"],
        "AP_large": results["large"]["AP"],
        "per_category_AP": per_category,
        "n_categories": len(categories),
        "n_gt_boxes": sum(len(v) for v in gt_by_cat.values()),
        "n_detections": sum(len(v) for v in dt_by_cat.values()),
        "max_dets": max_dets,
        "dropped_unknown_image": dropped_unknown_image,
    }


def evaluate(
    gt_path: Path,
    dt_path: Path,
    max_dets: int = 100,
    min_score: float = 0.0,
    categories: list[int] | None = None,
) -> dict:
    """Convenience wrapper that loads both files from disk."""
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    detections = json.loads(Path(dt_path).read_text(encoding="utf-8"))
    return evaluate_data(gt, detections, max_dets, min_score, categories)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--dt", required=True)
    parser.add_argument("--max-dets", type=int, default=100)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--expect", type=float, default=None,
                        help="known AP value to compare against, for validation")
    args = parser.parse_args()

    import time

    start = time.time()
    summary = evaluate(Path(args.gt), Path(args.dt), args.max_dets, args.min_score)
    elapsed = time.time() - start

    names = {1: "swimmer", 2: "boat", 3: "jetski", 4: "life_saving_appliances", 5: "buoy"}
    print(f"evaluated in {elapsed:.1f}s   max_dets={summary['max_dets']}   "
          f"GT boxes={summary['n_gt_boxes']}   detections={summary['n_detections']}")
    if summary["dropped_unknown_image"]:
        print(f"  dropped detections on images absent from GT: {summary['dropped_unknown_image']}")
    print()
    for key in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"):
        print(f"  {key:<12} {summary[key]:.4f}")
    print()
    print("  per-class AP:")
    for category, value in sorted(summary["per_category_AP"].items()):
        print(f"    {names.get(category, category):<24} {value:.4f}")

    if args.expect is not None:
        delta = abs(summary["AP"] - args.expect)
        verdict = "MATCH" if delta < 0.005 else "MISMATCH"
        print(f"\n  validation: computed AP {summary['AP']:.4f} vs expected "
              f"{args.expect:.4f}  delta={delta:.4f}  -> {verdict}")


if __name__ == "__main__":
    main()
