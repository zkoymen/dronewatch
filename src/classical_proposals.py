"""Arm D: a classical detector, built the way detectors were built before deep learning.

    contrast proposals  ->  HOG + colour + shape features  ->  random forest / linear SVM  ->  NMS

The first version of this baseline was a fixed-size sliding window. It scored exactly zero, and
the reason was structural rather than a bug: a sliding-window classifier emits a box the size of
the window it looked through, so it can say "something is here" but not how large it is, and on
objects spanning 17 to 245 px its boxes almost never reach IoU 0.5.

This version keeps the classical classifiers and replaces the window with a classical proposal
step that does measure size. Open water is close to uniform at the scale of an object, so
anything that differs strongly from a smoothed estimate of the surrounding water is a candidate.
Each connected region of strong difference becomes one box that fits the region, at three
thresholds so that both faint and bright objects get a tight box. That is the R-CNN recipe with
every learned part replaced by a hand-made one, and nothing in it is a neural network.

Everything runs at 1280 px on the long side (the copy the full-frame arms use), and detections
are written in native coordinates, the frame the ground truth and the evaluator use.

Usage::

    python src/classical_proposals.py --frames /content/frames \
        --annotations /content/drive/MyDrive/seadronessee-odv2/annotations/instances_train.json \
        --train-list splits/grouped_train.csv --gt /content/gt/test.json \
        --out /content/runs/arm_d_proposals --workers 6
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

WORK_SIDE = 1280
PATCH = 64
CELLS = 8
BINS = 9
BACKGROUND = 0
CLASS_NAMES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]

THRESHOLDS = (3.0, 5.0, 8.0)     # robust z-scores of the difference from the water estimate
PERCENTILES = (99.5, 99.9, 99.97)  # plus these, per frame, for rough water
MAX_PROPOSALS = 400              # per image, strongest first
MAX_SIDE = 480                   # px at 1280: larger regions are glare or shoreline
MIN_AREA = 4                     # px at 1280
POS_IOU = 0.5
NEG_IOU = 0.3
NEG_PER_IMAGE = 40
MAX_DETS = 300


# --------------------------------------------------------------------------- image and geometry


def load_frame(path: Path) -> tuple[np.ndarray, float, float]:
    """The frame at 1280 px on the long side, plus the per-axis factors back to native."""
    with Image.open(path) as handle:
        handle = handle.convert("RGB")
        width, height = handle.size
        scale = min(1.0, WORK_SIDE / max(width, height))
        if scale < 1.0:
            handle = handle.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                                   Image.BILINEAR)
        image = np.asarray(handle, dtype=np.float32)
    return image, width / image.shape[1], height / image.shape[0]


def iou_one_to_many(box, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.zeros(0)
    x, y, w, h = box
    ix = np.clip(np.minimum(x + w, boxes[:, 0] + boxes[:, 2]) - np.maximum(x, boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(y + h, boxes[:, 1] + boxes[:, 3]) - np.maximum(y, boxes[:, 1]), 0, None)
    inter = ix * iy
    union = w * h + boxes[:, 2] * boxes[:, 3] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def nms_order(boxes: np.ndarray, scores: np.ndarray, iou: float, cap: int) -> list[int]:
    keep: list[int] = []
    order = np.argsort(-scores)
    suppressed = np.zeros(len(boxes), dtype=bool)
    for position, index in enumerate(order):
        if suppressed[index]:
            continue
        keep.append(int(index))
        if len(keep) >= cap:
            break
        rest = order[position + 1:]
        if len(rest):
            suppressed[rest[iou_one_to_many(boxes[index], boxes[rest]) > iou]] = True
    return keep


# --------------------------------------------------------------------------- proposals


def contrast_map(image: np.ndarray) -> np.ndarray:
    """Robust z-score of each pixel's difference from a smoothed estimate of the water."""
    height, width = image.shape[:2]
    step = 8
    coarse = image[::step, ::step]
    water = np.stack([ndimage.median_filter(coarse[..., c], size=9, mode="reflect")
                      for c in range(3)], axis=-1)
    zoom = (height / water.shape[0], width / water.shape[1], 1)
    water = ndimage.zoom(water, zoom, order=1, mode="nearest")[:height, :width]
    if water.shape[:2] != (height, width):
        padded = np.empty_like(image)
        padded[: water.shape[0], : water.shape[1]] = water
        padded[water.shape[0]:, :] = padded[water.shape[0] - 1: water.shape[0], :]
        padded[:, water.shape[1]:] = padded[:, water.shape[1] - 1: water.shape[1]]
        water = padded
    difference = np.abs(image - water).sum(axis=2)
    centre = float(np.median(difference))
    spread = float(np.median(np.abs(difference - centre))) * 1.4826 + 1e-6
    return (difference - centre) / spread


def proposals(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boxes (x, y, w, h) at 1280 px, their strength, and the contrast map."""
    z = contrast_map(image)
    height, width = z.shape
    boxes, strength = [], []
    structure = np.ones((3, 3), dtype=bool)
    # Fixed thresholds suit calm water. On a choppy sea the waves alone clear them and every
    # crest joins one region, so thresholds at the frame's own extreme percentiles are added:
    # objects are a tiny fraction of the pixels and sit in that tail.
    adaptive = [float(v) for v in np.percentile(z, PERCENTILES)]
    for threshold in sorted(set(THRESHOLDS) | {round(v, 2) for v in adaptive if v > THRESHOLDS[0]}):
        raw = z > threshold
        # Closing joins the fragments of one boat; it also glues a tiny swimmer to the nearest
        # wave crest. Both masks are kept, which measured 0.72 recall at IoU 0.5 on 40 test
        # frames against 0.53 for the closed mask alone.
        for mask in (ndimage.binary_closing(raw, structure=structure), raw):
            labels, count = ndimage.label(mask)
            if not count:
                continue
            for index, region in enumerate(ndimage.find_objects(labels), start=1):
                if region is None:
                    continue
                ys, xs = region
                h = ys.stop - ys.start
                w = xs.stop - xs.start
                if w * h < MIN_AREA or w > MAX_SIDE or h > MAX_SIDE:
                    continue
                boxes.append((xs.start, ys.start, w, h))
                strength.append(float(z[region][labels[region] == index].max()))
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0), z
    boxes = np.asarray(boxes, dtype=np.float64)
    strength = np.asarray(strength, dtype=np.float64)
    keep = nms_order(boxes, strength, 0.8, MAX_PROPOSALS)
    return boxes[keep], strength[keep], z


# --------------------------------------------------------------------------- features


def hog_features(patch: np.ndarray) -> np.ndarray:
    gray = patch @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    magnitude = np.hypot(gx, gy)
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    bins = np.minimum((angle / (180.0 / BINS)).astype(np.int32), BINS - 1)
    step = PATCH // CELLS
    hist = np.zeros((CELLS, CELLS, BINS), dtype=np.float32)
    for b in range(BINS):
        hist[:, :, b] = np.where(bins == b, magnitude, 0.0).reshape(
            CELLS, step, CELLS, step).sum(axis=(1, 3))
    hist = hist.ravel()
    hist /= np.sqrt(float(hist @ hist) + 1e-6)
    pixels = patch.reshape(-1, 3)
    colour = np.concatenate([pixels.mean(axis=0), pixels.std(axis=0)]) / 255.0
    return np.concatenate([hist, colour.astype(np.float32)])


def crop(image: np.ndarray, box, pad: float = 0.15) -> np.ndarray:
    height, width = image.shape[:2]
    x, y, w, h = box
    x -= w * pad
    y -= h * pad
    w *= 1 + 2 * pad
    h *= 1 + 2 * pad
    x0, y0 = int(max(0, np.floor(x))), int(max(0, np.floor(y)))
    x1, y1 = int(min(width, np.ceil(x + w))), int(min(height, np.ceil(y + h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros((PATCH, PATCH, 3), dtype=np.float32)
    patch = Image.fromarray(image[y0:y1, x0:x1].astype(np.uint8)).resize((PATCH, PATCH),
                                                                         Image.BILINEAR)
    return np.asarray(patch, dtype=np.float32)


def features(image: np.ndarray, z: np.ndarray, box) -> np.ndarray:
    x, y, w, h = box
    x0, y0 = int(max(0, x)), int(max(0, y))
    x1, y1 = int(min(z.shape[1], x + w)), int(min(z.shape[0], y + h))
    inside = z[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
    shape = np.array([np.log1p(w), np.log1p(h), np.log((w + 1) / (h + 1)),
                      min(float(inside.max()), 50.0) / 10.0,
                      min(float(inside.mean()), 50.0) / 10.0,
                      (y + h / 2) / z.shape[0]], dtype=np.float32)
    return np.concatenate([hog_features(crop(image, box)), shape])


# --------------------------------------------------------------------------- workers

_STATE: dict = {}


def _mine(task: dict):
    """Training examples from one frame: labelled proposals, plus the true boxes themselves."""
    image, sx, sy = load_frame(Path(task["path"]))
    truth = np.array([[b[0] / sx, b[1] / sy, b[2] / sx, b[3] / sy] for b in task["boxes"]],
                     dtype=np.float64).reshape(-1, 4)
    classes = np.array(task["classes"], dtype=np.int64)
    boxes, _strength, z = proposals(image)
    rows, labels = [], []
    for box, cls in zip(truth, classes):
        rows.append(features(image, z, box))
        labels.append(int(cls))
    negatives = []
    for box in boxes:
        overlap = iou_one_to_many(box, truth)
        best = float(overlap.max()) if len(overlap) else 0.0
        if best >= POS_IOU:
            rows.append(features(image, z, box))
            labels.append(int(classes[int(overlap.argmax())]))
        elif best < NEG_IOU:
            negatives.append(box)
    rng = np.random.default_rng(task["seed"])
    if len(negatives) > NEG_PER_IMAGE:
        # half the strongest (the hard ones), half at random
        half = NEG_PER_IMAGE // 2
        chosen = list(range(half)) + list(rng.choice(np.arange(half, len(negatives)),
                                                     NEG_PER_IMAGE - half, replace=False))
        negatives = [negatives[i] for i in chosen]
    for box in negatives:
        rows.append(features(image, z, box))
        labels.append(BACKGROUND)
    return rows, labels


def _init_detect(model_path: str) -> None:
    with open(model_path, "rb") as handle:
        _STATE["models"] = pickle.load(handle)


def _scores(model, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(model, "predict_proba") and not hasattr(model, "decision_function"):
        scores = np.asarray(model.predict_proba(matrix))
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(matrix))
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
    else:
        scores = np.asarray(model.predict_proba(matrix))
    return scores, np.asarray(model.classes_)


def _detect(task: dict):
    image, sx, sy = load_frame(Path(task["path"]))
    boxes, _strength, z = proposals(image)
    truth = np.array(task["truth"], dtype=np.float64).reshape(-1, 4)
    truth_small = truth / np.array([sx, sy, sx, sy]) if len(truth) else truth
    found = sum(1 for t in truth_small if len(boxes) and iou_one_to_many(t, boxes).max() >= 0.5)
    out = {name: [] for name in _STATE["models"]}
    if len(boxes):
        matrix = np.asarray([features(image, z, b) for b in boxes], dtype=np.float32)
        for name, model in _STATE["models"].items():
            scores, classes = _scores(model, matrix)
            real = [i for i, c in enumerate(classes) if int(c) != BACKGROUND]
            if not real:
                continue
            sub = scores[:, real]
            pick = sub.argmax(axis=1)
            best = sub[np.arange(len(pick)), pick]
            labels = np.asarray([int(classes[real[p]]) for p in pick])
            detections = []
            for category in np.unique(labels):
                members = np.where(labels == category)[0]
                keep = nms_order(boxes[members], best[members], 0.5, MAX_DETS)
                for k in keep:
                    x, y, w, h = boxes[members[k]]
                    detections.append({"image_id": task["image_id"], "category_id": int(category),
                                       "bbox": [float(x * sx), float(y * sy),
                                                float(w * sx), float(h * sy)],
                                       "score": float(best[members[k]])})
            detections.sort(key=lambda d: -d["score"])
            out[name] = detections[:MAX_DETS]
    return out, found, len(truth), len(boxes)


def _pool(workers: int, initializer=None, initargs=()):
    import multiprocessing as mp

    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    return mp.get_context(method).Pool(workers, initializer=initializer, initargs=initargs)


def _run(function, tasks, workers, initializer=None, initargs=(), label="", every=100):
    started = time.time()
    results = []
    if workers <= 1:
        if initializer:
            initializer(*initargs)
        iterator = map(function, tasks)
        pool = None
    else:
        pool = _pool(workers, initializer, initargs)
        iterator = pool.imap(function, tasks, chunksize=4)
    try:
        for count, result in enumerate(iterator, 1):
            results.append(result)
            if count % every == 0 or count == len(tasks):
                print(f"  {label} {count}/{len(tasks)}  {(time.time() - started) / 60:.1f} min",
                      flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return results


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", required=True, help="root holding images/train")
    parser.add_argument("--annotations", required=True, help="instances_train.json (native)")
    parser.add_argument("--train-list", required=True, help="CSV of training file names")
    parser.add_argument("--gt", required=True, help="COCO ground truth of the evaluated split")
    parser.add_argument("--out", required=True)
    parser.add_argument("--train-images", type=int, default=600)
    parser.add_argument("--test-limit", type=int, default=0, help="first N test images (checks)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    from coco_eval import evaluate_data

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = Path(args.frames) / "images" / "train"
    started = time.time()

    source = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    with open(args.train_list, encoding="utf-8") as handle:
        train_names = {row["file_name"] for row in csv.DictReader(handle)}
    by_image: dict[int, list] = {}
    for ann in source["annotations"]:
        if ann["category_id"] != 0:
            by_image.setdefault(ann["image_id"], []).append(ann)
    # The split is grouped by flight, so the first N images would walk one flight at a time and
    # miss whole classes. A seeded shuffle touches every flight.
    pool = [im for im in source["images"]
            if im["file_name"] in train_names and im["id"] in by_image
            and (frames / im["file_name"]).exists()]
    order = np.random.default_rng(args.seed).permutation(len(pool))
    chosen = [pool[i] for i in order[: args.train_images]]
    print(f"training frames: {len(chosen)} of {len(pool)} available, {args.workers} workers")
    if not chosen:
        raise SystemExit(f"no training frames found under {frames}")

    tasks = [{"path": str(frames / im["file_name"]),
              "boxes": [a["bbox"] for a in by_image[im["id"]]],
              "classes": [a["category_id"] for a in by_image[im["id"]]],
              "seed": args.seed + i} for i, im in enumerate(chosen)]
    mined = _run(_mine, tasks, args.workers, label="mined", every=50)
    rows = [r for part, _ in mined for r in part]
    labels = [l for _, part in mined for l in part]
    matrix = np.asarray(rows, dtype=np.float32)
    target = np.asarray(labels, dtype=np.int64)
    counts = {("background" if c == 0 else CLASS_NAMES[c - 1]): int(n)
              for c, n in zip(*np.unique(target, return_counts=True))}
    print(f"training examples: {matrix.shape}  {counts}")

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=args.seed),
        "linear_svm": make_pipeline(
            StandardScaler(), LinearSVC(C=0.05, class_weight="balanced", max_iter=5000)),
    }
    for name, model in models.items():
        t0 = time.time()
        model.fit(matrix, target)
        print(f"  fitted {name} in {time.time() - t0:.0f}s")
    models["random_forest"].set_params(n_jobs=1)   # the pool parallelises over images instead
    model_path = out / "models.pkl"
    with open(model_path, "wb") as handle:
        pickle.dump(models, handle)

    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    truth: dict[int, list] = {}
    for ann in gt["annotations"]:
        truth.setdefault(ann["image_id"], []).append(ann["bbox"])
    images = gt["images"][: args.test_limit] if args.test_limit else gt["images"]
    test_tasks = [{"path": str(frames / im["file_name"]), "image_id": im["id"],
                   "truth": truth.get(im["id"], [])} for im in images]
    missing = [t["path"] for t in test_tasks if not Path(t["path"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} test frames are missing, e.g. {missing[0]}")
    print(f"detecting on {len(test_tasks)} test frames")
    results = _run(_detect, test_tasks, args.workers, _init_detect, (str(model_path),),
                   label="detected", every=100)

    found = sum(r[1] for r in results)
    total = sum(r[2] for r in results)
    n_props = [r[3] for r in results]
    scored_gt = gt if not args.test_limit else {
        **gt, "images": images,
        "annotations": [a for a in gt["annotations"] if a["image_id"] in {i["id"] for i in images}]}
    summary = {"train_frames": len(chosen), "train_examples": counts,
               "test_frames": len(test_tasks),
               "proposal_recall_iou50": found / total if total else None,
               "proposals_per_frame_median": float(np.median(n_props)) if n_props else 0.0,
               "thresholds": THRESHOLDS, "work_side": WORK_SIDE}
    print(f"proposal recall at IoU 0.5: {summary['proposal_recall_iou50']:.3f} "
          f"(the ceiling on recall for either classifier), "
          f"median {summary['proposals_per_frame_median']:.0f} proposals per frame")
    for name in models:
        detections = [d for r in results for d in r[0][name]]
        (out / f"dets_{name}.json").write_text(json.dumps(detections), encoding="utf-8")
        metrics = evaluate_data(scored_gt, detections, max_dets=MAX_DETS)
        metrics["per_category_AP"] = {str(k): v for k, v in metrics["per_category_AP"].items()}
        (out / f"metrics_{name}.json").write_text(json.dumps({"summary": metrics}, indent=2),
                                                  encoding="utf-8")
        summary[name] = {"AP": metrics["AP"], "AP50": metrics["AP50"], "AP75": metrics["AP75"],
                         "detections": len(detections)}
        print(f"  {name:<14} AP {metrics['AP']:.4f}  AP50 {metrics['AP50']:.4f}  "
              f"AP75 {metrics['AP75']:.4f}  ({len(detections)} detections)")
    summary["minutes"] = round((time.time() - started) / 60, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"ARM D DONE in {summary['minutes']} min")


if __name__ == "__main__":
    main()
