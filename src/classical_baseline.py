"""Conventional machine learning baseline for the detector comparison.

A classical model evaluated against the neural arms, under the same split and evaluator. This
implements the textbook pre-deep-learning pipeline so the baseline is a genuine floor rather
than a decoration:

    hand-crafted features  ->  sliding-window classifier  ->  non-maximum suppression

Two classical classifiers are trained on identical features so the comparison isolates the
classifier rather than the representation:

* a linear support vector machine
* a random forest

This is a **historical reference point**. It is
not tuned to compete, and on objects of 20-40 pixels it is expected to score near zero. A
near-zero result is still a result -- it quantifies what the classical pipeline can and cannot
do on modern small-object imagery -- and it is far more defensible than a baseline scored under
different rules from the neural arms.

Features: HOG-style cell histograms (8x8 cells, 9 unsigned orientation bins) computed on a
64x64 patch, plus per-channel colour statistics, with global L2 normalisation. Block-overlap
normalisation is deliberately omitted for speed; this is documented as a limitation.

Usage::

    python src/classical_baseline.py \\
        --dataset /path/to/seadronessee-odv2 --splits splits --split-kind grouped \\
        --max-test-images 40 --out runs/classical
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
# Line-buffered output, set from inside so the fix travels with the script rather than depending on
# how it was launched. A child process writing to a pipe otherwise shows nothing until the buffer
# fills, which makes twenty minutes of feature mining look like a hang.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

PATCH = 64
CELLS = 8
BINS = 9
CLASS_NAMES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
BACKGROUND = 0  # class index for "not an object"; real classes are 1..5


# --------------------------------------------------------------------------- features


def hog_features(patch: np.ndarray) -> np.ndarray:
    """HOG-style descriptor for one RGB patch of shape (PATCH, PATCH, 3)."""
    gray = patch @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]

    magnitude = np.hypot(gx, gy)
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    bin_index = np.minimum((angle / (180.0 / BINS)).astype(np.int32), BINS - 1)

    step = PATCH // CELLS
    trimmed = magnitude[: CELLS * step, : CELLS * step]
    trimmed_bins = bin_index[: CELLS * step, : CELLS * step]

    hist = np.zeros((CELLS, CELLS, BINS), dtype=np.float32)
    for b in range(BINS):
        contribution = np.where(trimmed_bins == b, trimmed, 0.0)
        hist[:, :, b] = contribution.reshape(CELLS, step, CELLS, step).sum(axis=(1, 3))

    hist = hist.ravel()
    norm = np.sqrt(float(hist @ hist) + 1e-6)
    hist = hist / norm

    colour = np.concatenate(
        [patch.reshape(-1, 3).mean(axis=0), patch.reshape(-1, 3).std(axis=0)]
    ).astype(np.float32)
    return np.concatenate([hist, colour / 255.0])


def crop_and_resize(image: np.ndarray, box: list[float], pad: float = 0.0) -> np.ndarray:
    """Crop a box (x, y, w, h) with optional padding and resize to PATCH x PATCH."""
    height, width = image.shape[:2]
    x, y, w, h = box
    if pad:
        x -= w * pad
        y -= h * pad
        w *= 1 + 2 * pad
        h *= 1 + 2 * pad
    x0 = int(max(0, np.floor(x)))
    y0 = int(max(0, np.floor(y)))
    x1 = int(min(width, np.ceil(x + w)))
    y1 = int(min(height, np.ceil(y + h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros((PATCH, PATCH, 3), dtype=np.float32)
    patch = image[y0:y1, x0:x1]
    # Pillow cannot build an image from a float array, so cast before resizing.
    resized = Image.fromarray(patch.astype(np.uint8)).resize((PATCH, PATCH), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


# --------------------------------------------------------------------------- geometry


def iou_matrix(boxes_a: np.ndarray, box_b: np.ndarray) -> np.ndarray:
    ax1, ay1 = boxes_a[:, 0], boxes_a[:, 1]
    ax2, ay2 = boxes_a[:, 0] + boxes_a[:, 2], boxes_a[:, 1] + boxes_a[:, 3]
    bx1, by1 = box_b[0], box_b[1]
    bx2, by2 = box_b[0] + box_b[2], box_b[1] + box_b[3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    union = boxes_a[:, 2] * boxes_a[:, 3] + box_b[2] * box_b[3] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(detections: list[dict], iou_threshold: float = 0.45) -> list[dict]:
    """Greedy per-class non-maximum suppression."""
    kept: list[dict] = []
    for category in sorted({d["category_id"] for d in detections}):
        group = sorted(
            (d for d in detections if d["category_id"] == category),
            key=lambda d: -d["score"],
        )
        boxes = np.array([d["bbox"] for d in group], dtype=np.float64)
        suppressed = np.zeros(len(group), dtype=bool)
        for i in range(len(group)):
            if suppressed[i]:
                continue
            kept.append(group[i])
            if i + 1 < len(group):
                overlaps = iou_matrix(boxes[i + 1 :], boxes[i])
                suppressed[i + 1 :] |= overlaps > iou_threshold
    return kept


# --------------------------------------------------------------------------- pipeline


def build_training_set(gt: dict, images_dir: Path, max_images: int, negatives: int,
                       rng: np.random.Generator, shuffle_seed: int = 0,
                       balance: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Collect HOG patches, one per annotated object plus random background windows.

    Two ordering decisions matter more than they look. The split is grouped by source flight, so
    taking the first N images walks through the dataset one flight at a time: the first 400 images
    contain three flights and **no** `life_saving_appliances`, and the first 200 have no `jetski`
    either. A five-class classifier trained on that subset cannot predict three of its classes, and
    a baseline like that is not comparable to a detector. So the images are shuffled with a recorded
    seed before N are taken, which costs nothing and touches every flight.

    **When the original order matters** - for reproducing an earlier run exactly - pass
    `shuffle_seed=None`.
    """
    by_image: dict[int, list] = {}
    for ann in gt["annotations"]:
        if ann["category_id"] != 0:
            by_image.setdefault(ann["image_id"], []).append(ann)

    # by_image is keyed by integer image id, so the membership test must use the id, not the
    # file name. Getting this wrong yields an empty training set rather than an error.
    records = [im for im in gt["images"] if im["id"] in by_image]
    if shuffle_seed is not None:
        order = np.random.default_rng(shuffle_seed).permutation(len(records))
        records = [records[i] for i in order]
    records = records[:max_images]

    if balance:
        # `life_saving_appliances` has 923 instances in the whole training split against a swimmer's
        # 37,096. Without balancing, a classifier that never predicts it loses almost nothing, and
        # its AP becomes a statement about the class balance rather than about the features.
        counts = {ann["category_id"]: 0 for ann in gt["annotations"]}
        for ann in gt["annotations"]:
            if ann["category_id"] != 0:
                counts[ann["category_id"]] = counts.get(ann["category_id"], 0) + 1
        cap = min(counts.values()) if counts else 0
        print(f"  class caps for balance: {cap} instances per class")

    features, labels = [], []
    per_class: dict[int, int] = {}

    for position, record in enumerate(records, 1):
        path = images_dir / record["file_name"]
        if not path.exists():
            continue
        image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)

        # A progress line every fifty images. Mining two thousand frames takes twenty minutes and
        # produced no output whatsoever until it finished, which is indistinguishable from a hang.
        if position % 50 == 0:
            print(f"  mined {position}/{len(records)} images, "
                  f"{len(features)} patches so far", flush=True)
        height, width = image.shape[:2]
        boxes = np.array([a["bbox"] for a in by_image[record["id"]]], dtype=np.float64)

        for ann in by_image[record["id"]]:
            if ann["category_id"] == BACKGROUND:
                continue
            if balance and per_class.get(ann["category_id"], 0) >= cap:
                continue
            features.append(hog_features(crop_and_resize(image, ann["bbox"], pad=0.15)))
            labels.append(ann["category_id"])
            per_class[ann["category_id"]] = per_class.get(ann["category_id"], 0) + 1

        # random background windows that overlap no object
        made = 0
        attempts = 0
        while made < negatives and attempts < negatives * 20:
            attempts += 1
            w = float(rng.uniform(24, 220))
            h = float(rng.uniform(24, 220))
            if w >= width or h >= height:
                continue
            box = [float(rng.uniform(0, width - w)), float(rng.uniform(0, height - h)), w, h]
            if iou_matrix(boxes, np.array(box)).max(initial=0.0) > 0.25:
                continue
            features.append(hog_features(crop_and_resize(image, box)))
            labels.append(BACKGROUND)
            made += 1

    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def _score_matrix(model, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-class scores and the class labels they correspond to.

    Three traps are handled here. A random forest has no ``decision_function``, only
    ``predict_proba``. Both estimators return columns ordered by ``classes_``, which is not
    necessarily the same order as the integer class indices -- taking ``argmax`` without going
    through ``classes_`` silently mislabels every detection. And when only two classes are
    present, a support vector machine returns a one-dimensional array rather than one column per
    class, which must be expanded before ``argmax`` can be taken.
    """
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(matrix))
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
    else:
        scores = np.asarray(model.predict_proba(matrix))
    return scores, np.asarray(model.classes_)


def detect(image: np.ndarray, model, window_sizes: list[int], stride: int,
           threshold: float) -> list[dict]:
    """Multi-scale sliding-window detection on one image, in original image coordinates."""
    height, width = image.shape[:2]
    scale = min(1.0, 1280.0 / max(height, width))
    if scale < 1.0:
        small = np.asarray(
            Image.fromarray(image.astype(np.uint8)).resize(
                (int(width * scale), int(height * scale)), Image.BILINEAR
            ),
            dtype=np.float32,
        )
    else:
        small = image
    sh, sw = small.shape[:2]

    patches, locations = [], []
    for window in window_sizes:
        for y in range(0, max(1, sh - window), stride):
            for x in range(0, max(1, sw - window), stride):
                patches.append(
                    hog_features(crop_and_resize(small, [x, y, window, window]))
                )
                locations.append((x, y, window))

    if not patches:
        return []

    matrix = np.asarray(patches, dtype=np.float32)
    scores, classes = _score_matrix(model, matrix)
    best = scores.argmax(axis=1)
    label = classes[best]
    confidence = scores[np.arange(len(best)), best]

    detections = []
    for (x, y, window), cls, conf in zip(locations, label, confidence):
        if int(cls) == BACKGROUND or conf < threshold:
            continue
        detections.append(
            {
                "category_id": int(cls),
                "score": float(conf),
                "bbox": [
                    float(x / scale),
                    float(y / scale),
                    float(window / scale),
                    float(window / scale),
                ],
            }
        )
    return nms(detections)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--split-kind", default="grouped", choices=["grouped", "random", "leakage"])
    parser.add_argument("--out", default="runs/classical")
    parser.add_argument("--train-images", type=int, default=60)
    parser.add_argument("--negatives-per-image", type=int, default=25)
    parser.add_argument("--max-test-images", type=int, default=40)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=-0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="parallel jobs for the random forest; 1 avoids joblib multiprocessing entirely",
    )
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="take the first N annotated images in split order instead of shuffling; reproduces "
             "the original behaviour, which walks one flight at a time and misses classes",
    )
    parser.add_argument(
        "--no-balance",
        action="store_true",
        help="do not cap every class at the rarest class's instance count",
    )
    # The ladder is in the coordinates of the frame the reader resizes to (1280 long side), not
    # native pixels: `detect` scales the frame down first, so a window of 12 px here is 36 px on
    # a 3840-wide frame - which is where this dataset's objects actually live.
    parser.add_argument(
        "--window-sizes",
        type=int,
        nargs="+",
        default=[48, 64, 96, 128],
        help="sliding-window sizes, in the resized frame the reader works in "
             "(default 48 64 96 128, which is too large for this dataset; try 16 24 32 48)",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="score each model against the exported subset immediately",
    )
    args = parser.parse_args()

    # scikit-learn raises "n_jobs == 0 in Parallel has no meaning", and it does so inside the fit,
    # long after the feature mining. Failing at the boundary names the problem and the fix.
    if args.n_jobs == 0:
        parser.error("--n-jobs 0 is meaningless to scikit-learn; use -1 for all cores or 1 for one")

    rng = np.random.default_rng(args.seed)
    dataset = Path(args.dataset)
    images_dir = dataset / "images" / "train"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (dataset / "annotations" / "instances_train.json").open(encoding="utf-8") as fh:
        source = json.load(fh)
    by_id = {im["id"]: im for im in source["images"]}

    def read_split(name: str) -> list[str]:
        with (Path(args.splits) / f"{args.split_kind}_{name}.csv").open(encoding="utf-8") as fh:
            return [row["file_name"] for row in csv.DictReader(fh)]

    train_files = set(read_split("train"))
    test_files = read_split("test")[: args.max_test_images]

    train_ids = {im["id"] for im in source["images"] if im["file_name"] in train_files}
    train_gt = {
        "images": [im for im in source["images"] if im["id"] in train_ids],
        "annotations": [a for a in source["annotations"] if a["image_id"] in train_ids],
    }

    print(f"training images: {min(args.train_images, len(train_gt['images']))}")
    start = time.time()
    features, labels = build_training_set(
        train_gt, images_dir, args.train_images, args.negatives_per_image, rng,
        shuffle_seed=None if args.no_shuffle else args.seed,
        balance=not args.no_balance,
    )
    present = {int(c): int(n) for c, n in zip(*np.unique(labels, return_counts=True))}
    named = {("background" if c == BACKGROUND else CLASS_NAMES[c - 1]): n for c, n in present.items()}
    print(f"  features {features.shape}  ({time.time() - start:.0f}s)")
    print(f"  classes present: {named}")
    missing = [n for i, n in enumerate(CLASS_NAMES, start=1) if i not in present]
    if missing:
        print(f"  WARNING: no training examples for {missing}; the baseline cannot predict them.")
        print("           Increase --train-images so every class is represented.")
        print("           The split is grouped by flight, so a small N may touch only one or two")
        print("           flights. Shuffling is on by default for exactly this reason.")

    models = {
        "linear_svm": LinearSVC(C=0.01, max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight="balanced",
            n_jobs=args.n_jobs, random_state=args.seed,
        ),
    }
    for name, model in models.items():
        model.fit(features, labels)
        print(f"  fitted {name}")

    # The window ladder has to reach down to the objects it is looking for. The median object in
    # this dataset has a long side of 59 px in native coordinates; a ladder that starts at 48 px
    # on a 1280 copy is starting at 144 px native, larger than 90% of what it is searching for,
    # and a window that big cannot overlap a small object enough to count. `--window-sizes`
    # exists so the ladder can be corrected without re-editing the source.
    window_sizes = [int(v) for v in args.window_sizes]
    # The two estimators produce scores on different scales: a support vector machine returns an
    # unbounded margin, a random forest returns a probability in [0, 1]. One shared threshold
    # would therefore be meaningless.
    thresholds = {"linear_svm": 0.0, "random_forest": 0.20}

    for name, model in models.items():
        print(f"\ndetecting with {name} on {len(test_files)} images ...")
        start = time.time()
        results = []
        for index, file_name in enumerate(test_files, 1):
            record = next(im for im in source["images"] if im["file_name"] == file_name)
            path = images_dir / file_name
            if not path.exists():
                continue
            image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
            for det in detect(
                image, model, window_sizes, args.stride, thresholds.get(name, args.threshold)
            ):
                det["image_id"] = record["id"]
                results.append(det)
            if index % 10 == 0:
                print(f"    {index}/{len(test_files)}  detections so far {len(results)}")

        destination = out_dir / f"dets_{name}.json"
        destination.write_text(json.dumps(results), encoding="utf-8")
        print(f"  wrote {destination}  ({len(results)} detections, {time.time() - start:.0f}s)")

    # ground truth for the evaluated split, in the same shape the evaluator expects
    test_ids = {im["id"] for im in source["images"] if im["file_name"] in set(test_files)}
    gt_out = {
        "info": {"description": f"classical baseline evaluation subset ({args.split_kind})"},
        "licenses": [],
        "categories": source["categories"],
        "images": [im for im in source["images"] if im["id"] in test_ids],
        "annotations": [a for a in source["annotations"] if a["image_id"] in test_ids],
    }
    (out_dir / "gt_subset.json").write_text(json.dumps(gt_out), encoding="utf-8")
    print(f"\nwrote {out_dir / 'gt_subset.json'}  "
          f"({len(gt_out['images'])} images, {len(gt_out['annotations'])} boxes)")

    if args.evaluate:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from coco_eval import evaluate_data

        # Category ids keep the dataset's one-based numbering in both the ground truth and the
        # detections, so nothing is remapped here - unlike the YOLO exports, whose class indices
        # are zero-based.
        print()
        for estimator in models:
            dets = json.loads((out_dir / f"dets_{estimator}.json").read_text(encoding="utf-8"))
            summary = evaluate_data(gt_out, dets, max_dets=300)
            support: dict[int, int] = {}
            for ann in gt_out["annotations"]:
                support[ann["category_id"]] = support.get(ann["category_id"], 0) + 1
            cells = []
            for category in sorted(CLASS_NAMES, key=CLASS_NAMES.index):
                index = CLASS_NAMES.index(category) + 1
                value = summary["per_category_AP"].get(index)
                shown = "undefined" if value is None or value != value else f"{value:.4f}"
                cells.append(f"{category}={shown} (n={support.get(index, 0)})")
            print(f"  {estimator:<14} AP {summary['AP']:.4f}  AP50 {summary['AP50']:.4f}  "
                  f"AP75 {summary['AP75']:.4f}")
            print(f"  {'':<14} " + ", ".join(cells))
            # Printed numbers do not survive the runtime; a metrics file does, and it is what the
            # comparison table and the results archive read.
            (out_dir / f"metrics_{estimator}.json").write_text(
                json.dumps({"summary": summary,
                            "support": {str(k): v for k, v in sorted(support.items())}},
                           indent=2),
                encoding="utf-8",
            )
            print(f"  {'':<14} wrote {out_dir / f'metrics_{estimator}.json'}")


if __name__ == "__main__":
    main()
