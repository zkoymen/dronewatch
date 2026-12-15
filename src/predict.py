"""Run a trained checkpoint over one split and write COCO detections.

Inference is deliberately separated from training. The comparison needs the *same* checkpoint
scored two ways - Arm B trained on whole frames is also evaluated with tiled inference, which
measures the train/test scale mismatch without a second training run - and that is only
possible if scoring a checkpoint does not mean retraining it.

Two inference modes, and they must agree with how the checkpoint was trained:

``full``    the frame is letterboxed to ``--imgsz`` and predicted in one pass.
``tiled``   the frame is cut into the tiles recorded in ``tile_meta.json``, the same geometry
            ``tile_dataset.py`` used to build the training set, and the per-tile detections are
            shifted back into frame coordinates and merged with class-wise suppression. Tile
            geometry is read from the export, never recomputed here, so training and inference
            cannot drift apart silently.

Both modes write the same COCO detection format in full-frame coordinates, so one evaluator
scores every arm.

Class ids are translated by **name**, not by arithmetic. The model reports an index into its own
class list; the ground truth uses the dataset's one-based category ids. Mapping those with
``index + 1`` is correct only while the two orders happen to agree, and a silent off-by-one
would move every detection into the neighbouring class. Reading the name from the model and
looking the id up in the ground truth cannot drift.

Usage::

    python src/predict.py --model yolo26 --weights runs/arm_b/train/weights/best.pt \
        --prepared prepared --dataset /content/dataset --split test --inference full \
        --out runs/arm_b_eval_full --evaluate

    python src/predict.py --model yolo26 --weights runs/arm_b/train/weights/best.pt \
        --prepared prepared_tiled --dataset /content/dataset --split test --inference tiled \
        --gt prepared/coco/test.json --out runs/arm_b_eval_tiled --evaluate
"""

from __future__ import annotations

import argparse
# csv is no longer needed: the tile manifest is written as plain rows
import json
import sys
import time
from pathlib import Path

import numpy as np

# Line-buffered output, for the same reason as in train.py: a long inference run launched as a
# child process should be readable while it runs, not after it finishes.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
import merge_tiles  # noqa: E402

# A low threshold costs nothing and lets the evaluator see the whole recall curve. Scoring at
# a framework default of 0.5 would cripple whichever arm is scored that way.
DEFAULT_CONF = 0.001
DEFAULT_MAX_DET = 300
SOURCE_IMAGE_DIR = "images/train"

# Configured paths mean the same thing wherever the command is run from, so a relative one is
# resolved against the repository root rather than against the current working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent


def repo_path(value):
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else (REPO_ROOT / path)


def read_tile_meta(prepared: Path) -> dict:
    path = prepared / "tile_meta.json"
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Tiled inference must use the geometry the model was trained "
            "with, so the tiled export has to be present."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def read_ground_truth(path: Path) -> dict:
    gt = json.loads(path.read_text(encoding="utf-8"))
    if not gt.get("annotations") and not gt.get("images"):
        raise SystemExit(f"{path} has no images")
    missing = [image for image in gt["images"] if "width" not in image or "height" not in image]
    if missing:
        raise SystemExit(f"{path} is missing width/height on {len(missing)} images")
    return gt


def class_map_by_name(model_names: dict, categories: list[dict]) -> dict[int, int]:
    """Translate model class indices into ground-truth category ids, matching on name."""
    by_name = {category["name"]: category["id"] for category in categories}
    unknown = sorted({name for name in model_names.values() if name not in by_name})
    if unknown:
        raise SystemExit(
            f"the model predicts classes the ground truth does not contain: {unknown}.\n"
            f"  ground-truth classes: {sorted(by_name)}"
        )
    mapping = {int(index): by_name[name] for index, name in model_names.items()}
    if len(set(mapping.values())) != len(mapping):
        raise SystemExit(f"class names do not map one-to-one: {mapping}")
    return mapping


class Detector:
    """One loaded checkpoint, behind an interface both frameworks can satisfy."""

    def __init__(self, model_name: str, weights: Path, settings) -> None:
        self.model_name = model_name
        self.weights = str(weights)
        if model_name == "yolo26":
            from ultralytics import YOLO

            self.model = YOLO(self.weights)
            self.names = {int(index): name for index, name in self.model.names.items()}
        else:
            from rfdetr import RFDETRMedium, RFDETRSmall

            builder = {"small": RFDETRSmall, "medium": RFDETRMedium}[settings.rfdetr_size]
            # The checkpoint records the geometry it was trained at. Building the model without
            # it falls back to RF-DETR's default (512 px, positional grid 32), and arm C was
            # trained at 640 px with a grid of 40: read that way it barely fires, which is what
            # the first test reading (AP 0.0129) measured. The geometry is therefore taken from
            # the checkpoint itself, and the run refuses to continue if it did not take effect.
            trained = {}
            try:
                import torch

                checkpoint = torch.load(self.weights, map_location="cpu", weights_only=False)
                trained = dict(checkpoint.get("model_config") or {})
                trained_names = (checkpoint.get("args") or {}).get("class_names")
                del checkpoint
            except Exception as exc:  # noqa: BLE001
                trained_names = None
                print(f"could not read the checkpoint's model_config: {type(exc).__name__}: {exc}")
            kwargs = {key: trained[key] for key in ("resolution", "positional_encoding_size",
                                                    "num_classes") if key in trained}
            if settings.resolution:
                kwargs["resolution"] = settings.resolution
            print(f"rfdetr geometry from the checkpoint: {kwargs}")
            try:
                self.model = builder(pretrain_weights=self.weights, **kwargs)
            except Exception as exc:  # noqa: BLE001
                print(f"building with {sorted(kwargs)} failed ({type(exc).__name__}: {exc}); "
                      "retrying with the resolution alone")
                kwargs = {"resolution": kwargs["resolution"]} if "resolution" in kwargs else {}
                self.model = builder(pretrain_weights=self.weights, **kwargs)
            used = getattr(getattr(self.model, "model", None), "resolution", None)
            print(f"rfdetr inference resolution: {used}")
            if "resolution" in kwargs and used is not None and int(used) != int(kwargs["resolution"]):
                raise SystemExit(f"RF-DETR is running at {used} px but the checkpoint was trained "
                                 f"at {kwargs['resolution']} px; refusing to score it")
            # RF-DETR reports bare indices; its class order is the order of the categories in
            # the training annotations, which the caller supplies.
            self.names = settings.rfdetr_class_names
            if trained_names and self.names and list(self.names.values()) != list(trained_names):
                raise SystemExit(f"class order {list(self.names.values())} does not match the "
                                 f"checkpoint's {list(trained_names)}")
        self.imgsz = settings.imgsz

    def predict(self, images: list[np.ndarray]) -> list[list[dict]]:
        """Return one list of ``{class_index, score, xyxy}`` per input image."""
        if self.model_name == "yolo26":
            # Ultralytics reads a numpy array as BGR, the OpenCV convention, and these frames are
            # decoded by Pillow as RGB. Passed unchanged, every frame reached the network with red
            # and blue swapped, while training (which decodes through OpenCV) saw true colour.
            # The readings stored before this line was added were all made that way.
            images = [np.ascontiguousarray(image[..., ::-1]) for image in images]
            results = self.model.predict(
                source=images,
                imgsz=self.imgsz,
                conf=DEFAULT_CONF,
                max_det=DEFAULT_MAX_DET,
                verbose=False,
            )
            out = []
            for result in results:
                boxes = result.boxes
                if boxes is None or not len(boxes):
                    out.append([])
                    continue
                xyxy = boxes.xyxy.cpu().numpy()
                scores = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy()
                out.append(
                    [
                        {"class_index": int(c), "score": float(s), "xyxy": [float(v) for v in b]}
                        for b, s, c in zip(xyxy, scores, classes)
                    ]
                )
            return out

        from PIL import Image

        def convert(detections) -> list[dict]:
            if detections is None or not len(detections):
                return []
            return [
                {"class_index": int(c), "score": float(s), "xyxy": [float(v) for v in b]}
                for b, s, c in zip(detections.xyxy, detections.confidence, detections.class_id)
            ]

        pictures = [Image.fromarray(image) for image in images]
        # A batch is much faster on a GPU; one image at a time is the path that is known to work,
        # so it is the fallback whenever the batch call is refused or returns the wrong shape.
        if len(pictures) > 1 and not getattr(self, "_single_only", False):
            try:
                batch = self.model.predict(pictures, threshold=DEFAULT_CONF)
                if isinstance(batch, (list, tuple)) and len(batch) == len(pictures):
                    return [convert(d) for d in batch]
                print("rfdetr batch predict returned an unexpected shape; using single images")
            except Exception as exc:  # noqa: BLE001
                print(f"rfdetr batch predict failed ({type(exc).__name__}); using single images")
            self._single_only = True
        return [convert(self.model.predict(p, threshold=DEFAULT_CONF)) for p in pictures]


def to_records(results: list[dict], class_map: dict[int, int]) -> list[dict]:
    records = []
    for det in results:
        category = class_map.get(det["class_index"])
        if category is None:
            continue
        x1, y1, x2, y2 = det["xyxy"]
        if x2 <= x1 or y2 <= y1:
            continue
        records.append(
            {
                "category_id": category,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": det["score"],
            }
        )
    return records


def read_progress(path: Path) -> set[int]:
    """Image ids already written to the per-image record file.

    A torn final line is possible if the process was killed mid-write, so it is skipped rather
    than allowed to abort the read: one lost frame is re-run, which is the correct outcome.
    """
    done: set[int] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(int(json.loads(line)["image_id"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return done


def _records_to_frame(results: list[dict], class_map: dict[int, int], offset_x: int,
                      offset_y: int, tile_width: int,
                      image_id: int) -> tuple[list[dict], int]:
    """Shift one tile's detections into frame coordinates, counting border-touching boxes."""
    records = []
    edge_touching = 0
    for record in to_records(results, class_map):
        x, y, w, h = record["bbox"]
        if x <= 0.5 or y <= 0.5 or x + w >= tile_width - 0.5 or y + h >= tile_width - 0.5:
            edge_touching += 1
        records.append(
            {
                # Merging groups by (image, class) even when only one image is in hand, so the
                # identifier travels with the record rather than being attached later.
                "image_id": image_id,
                "category_id": record["category_id"],
                "bbox": [x + offset_x, y + offset_y, w, h],
                "score": record["score"],
            }
        )
    return records, edge_touching


def run_inference(detector, image_dir: Path, gt: dict, class_map: dict[int, int],
                  out_dir: Path, split: str, mode: str, batch: int, limit: int,
                  resume: bool, tiling: dict | None = None, nms_iou: float = 0.5,
                  max_det: int = DEFAULT_MAX_DET) -> dict:
    """Run inference once per image, writing one record per image as it completes.

    Two problems are solved together here. **Memory**: detections are merged per image and
    streamed to disk instead of accumulating for the whole split, which on sixty thousand tiles
    would otherwise be millions of boxes held in a list. **A disconnect**: the per-image file is
    the progress record, so a re-run with --resume skips what is already done rather than repeating
    an hour of inference.
    """
    from PIL import Image

    names = [image["file_name"] for image in gt["images"]]
    ids = [image["id"] for image in gt["images"]]
    sizes = [(image["width"], image["height"]) for image in gt["images"]]
    if limit:
        names, ids, sizes = names[:limit], ids[:limit], sizes[:limit]

    records_path = out_dir / f"dets_{split}_{mode}.jsonl"
    manifest_path = out_dir / f"tiles_used_{mode}.csv"
    done = read_progress(records_path) if resume else set()
    if resume and done:
        print(f"resuming: {len(done)} of {len(names)} images already have detections")
    elif records_path.exists() and not resume:
        records_path.unlink()

    stats = {"mode": mode, "images": len(names), "images_this_run": 0,
             "tiles": 0, "edge_touching": 0, "resumed_from": len(done)}
    started = time.time()
    tile_size = int(tiling["tile"]) if tiling else 0
    stride = int(tiling["stride"]) if tiling else 0

    with records_path.open("a", encoding="utf-8") as records, \
            manifest_path.open("a", encoding="utf-8", newline="") as manifest:
        if manifest.tell() == 0:
            manifest.write("split,tile,source,x0,y0,width,height,frame_width,frame_height,"
                           "instances,image_id\n")

        def write_image(image_id: int, detections: list[dict]) -> None:
            records.write(json.dumps({"image_id": image_id, "detections": detections}) + "\n")
            records.flush()

        if mode == "full":
            pending: list[np.ndarray] = []
            pending_ids: list[int] = []
            pending_scale: list[tuple[float, float]] = []
            size_of = dict(zip(ids, sizes))
            todo = [(name, image_id) for name, image_id in zip(names, ids) if image_id not in done]
            stats["frames_rescaled"] = 0

            def flush_full() -> None:
                if not pending:
                    return
                for image_id, (sx, sy), results in zip(pending_ids, pending_scale,
                                                       detector.predict(pending)):
                    records_out = to_records(results, class_map)
                    if (sx, sy) != (1.0, 1.0):
                        # Frames read from a downscaled copy are mapped back into the ground
                        # truth's frame here, so the file is native whatever was read. Arm B's
                        # first whole-frame reading skipped this and stored AP 0.0074 for 0.1113.
                        for record in records_out:
                            x, y, w, h = record["bbox"]
                            record["bbox"] = [x * sx, y * sy, w * sx, h * sy]
                    write_image(image_id, records_out)
                    stats["images_this_run"] += 1
                pending.clear()
                pending_ids.clear()
                pending_scale.clear()

            for name, image_id in todo:
                with Image.open(image_dir / name) as handle:
                    pending.append(np.asarray(handle.convert("RGB")))
                disk_h, disk_w = pending[-1].shape[:2]
                native_w, native_h = size_of[image_id]
                if (disk_w, disk_h) != (native_w, native_h):
                    stats["frames_rescaled"] += 1
                pending_scale.append((native_w / disk_w, native_h / disk_h))
                pending_ids.append(image_id)
                if len(pending) >= batch:
                    flush_full()
                if stats["images_this_run"] % 50 == 0 and stats["images_this_run"]:
                    print(f"  {stats['images_this_run']}/{len(todo)} images this run, "
                          f"{(time.time() - started) / 60:.1f} min", flush=True)
            flush_full()

        else:
            from tile_dataset import tile_grid

            for position, (name, image_id, (width, height)) in enumerate(
                zip(names, ids, sizes), 1
            ):
                if image_id in done:
                    continue
                with Image.open(image_dir / name) as handle:
                    frame = np.asarray(handle.convert("RGB"))
                if (frame.shape[1], frame.shape[0]) != (width, height):
                    raise SystemExit(
                        f"{name} is {frame.shape[1]}x{frame.shape[0]} on disk but the annotations "
                        f"say {width}x{height}; the tile grid would not line up"
                    )

                grid = tile_grid(width, height, tile_size, stride)
                stem = Path(name).stem
                frame_detections: list[dict] = []
                for start in range(0, len(grid), batch):
                    chunk = grid[start:start + batch]
                    tiles = [frame[y0:y0 + th, x0:x0 + tw] for x0, y0, tw, th in chunk]
                    for results, (x0, y0, tw, th) in zip(detector.predict(tiles), chunk):
                        shifted, edge = _records_to_frame(results, class_map, x0, y0,
                                                          tile_size, image_id)
                        frame_detections.extend(shifted)
                        stats["edge_touching"] += edge
                        manifest.write(
                            f"{split},{stem}__x{x0}_y{y0}.jpg,{name},{x0},{y0},{tw},{th},"
                            f"{width},{height},,{image_id}\n"
                        )
                        stats["tiles"] += 1
                    manifest.flush()

                merged, _ = merge_tiles.suppress(frame_detections, nms_iou, max_det,
                                                 merge_tiles.DEFAULT_PRE_NMS_CAP)
                write_image(image_id, merged)
                stats["images_this_run"] += 1
                if position % 25 == 0 or position == len(names):
                    print(f"  {position}/{len(names)} frames, {stats['tiles']} tiles, "
                          f"{(time.time() - started) / 60:.1f} min", flush=True)

    stats["minutes"] = round((time.time() - started) / 60, 1)
    stats["images_with_detections"] = len(read_progress(records_path))
    return stats


def finalise(records_path: Path, destination: Path) -> int:
    """Stream the per-image records into one flat COCO detection file.

    Written incrementally rather than assembled in memory: a split's worth of detections is tens
    of megabytes of JSON and does not need to exist as objects all at once.
    """
    count = 0
    with records_path.open(encoding="utf-8") as source, \
            destination.open("w", encoding="utf-8") as target:
        target.write("[")
        for line in source:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            for detection in record["detections"]:
                if count:
                    target.write(",")
                target.write(json.dumps({**detection, "image_id": record["image_id"]}))
                count += 1
        target.write("]")
    return count



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=["yolo26", "rfdetr"])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--prepared", required=True, help="the export the checkpoint was trained on")
    parser.add_argument("--dataset", required=True, help="dataset root holding images/train")
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--inference", default="full", choices=["full", "tiled"])
    parser.add_argument("--gt", help="ground-truth COCO json; defaults to <prepared>/coco/<split>.json")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rfdetr-size", default="small", choices=["small", "medium"])
    parser.add_argument("--resolution", type=int, default=None,
                        help="RF-DETR input size; by default the one recorded in the checkpoint")
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=DEFAULT_MAX_DET)
    parser.add_argument("--limit", type=int, default=0, help="first N images, for a quick check")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip images whose detections are already on disk; inference on a full split is long "
             "enough that losing it to a disconnect would be wasteful",
    )
    parser.add_argument("--evaluate", action="store_true", help="score against --gt immediately")
    parser.add_argument("--tag", default="", help="suffix for the output file name")
    # The tile geometry normally comes from the export, so training and inference cannot drift.
    # A tile-size sweep intentionally breaks that rule - it asks how much of the result is the
    # particular 640-pixel geometry - so the override has to be explicit, and it is recorded in
    # the summary so a reader can tell an override from a trained geometry.
    parser.add_argument("--tile-size", type=int,
                        help="override the export's tile size (inference only; sweep use)")
    parser.add_argument("--tile-stride", type=int,
                        help="override the export's tile stride (inference only; sweep use)")
    # The organisers' validation split lives in `images/val`, not `images/train`, and it is scored
    # without retraining. A relative value is resolved against the dataset root so a caller can
    # write `--image-dir images/val` and mean it.
    parser.add_argument("--image-dir", default=SOURCE_IMAGE_DIR,
                        help=f"frames to read, relative to --dataset (default {SOURCE_IMAGE_DIR})")
    args = parser.parse_args()

    args.prepared = str(repo_path(args.prepared))
    args.dataset = str(repo_path(args.dataset))
    args.weights = str(repo_path(args.weights))
    args.out = str(repo_path(args.out))
    if args.gt:
        args.gt = str(repo_path(args.gt))

    prepared = Path(args.prepared)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir = Path(args.dataset) / args.image_dir
    if not image_dir.is_dir():
        raise SystemExit(f"{image_dir} is not a directory; pass --dataset as the dataset root "
                         f"and --image-dir relative to it")

    gt_path = Path(args.gt) if args.gt else prepared / "coco" / f"{args.split}.json"
    gt = read_ground_truth(gt_path)

    if args.inference == "tiled":
        tiling = dict(read_tile_meta(prepared)["tiling"])
        print(f"tiling from {prepared / 'tile_meta.json'}: {tiling}")
        if args.tile_size or args.tile_stride:
            trained = (tiling["tile"], tiling["stride"])
            if args.tile_size:
                tiling["tile"] = args.tile_size
            if args.tile_stride:
                tiling["stride"] = args.tile_stride
            print(f"OVERRIDE: tile {trained[0]}/stride {trained[1]} -> "
                  f"tile {tiling['tile']}/stride {tiling['stride']}. The checkpoint was not "
                  "trained at this geometry, so this is a geometry sweep, not a clean reading.")

    # RF-DETR does not expose class names, so its order is taken from the training annotations.
    rfdetr_categories = None
    if args.model == "rfdetr":
        training_annotations = prepared / "rfdetr" / "train" / "_annotations.coco.json"
        if not training_annotations.exists():
            raise SystemExit(f"{training_annotations} not found; cannot resolve class order")
        categories = json.loads(training_annotations.read_text(encoding="utf-8"))["categories"]
        ordered = sorted(categories, key=lambda category: category["id"])
        rfdetr_categories = {index: category["name"] for index, category in enumerate(ordered)}
    args.rfdetr_class_names = rfdetr_categories

    detector = Detector(args.model, Path(args.weights), args)
    class_map = class_map_by_name(detector.names, gt["categories"])
    print(f"class map (model index -> ground-truth category id): {class_map}")
    expected = {index: index + 1 for index in range(len(class_map))}
    if class_map != expected:
        print(f"NOTE: the class map is not the default {expected}. It was built from the model's "
              f"own class names, so it is still correct, but check it before trusting numbers.")

    started = time.time()
    suffix = f"_{args.tag}" if args.tag else ""
    summary: dict = {"gt": str(gt_path), "weights": args.weights, "model": args.model,
                     "inference": args.inference, "split": args.split}

    stats = run_inference(
        detector, image_dir, gt, class_map, out_dir, args.split, args.inference,
        args.batch, args.limit, args.resume,
        tiling if args.inference == "tiled" else None, args.nms_iou, args.max_det,
    )
    if args.inference == "tiled":
        stats["tile_geometry"] = {"tile": int(tiling["tile"]),
                                  "stride": int(tiling["stride"]),
                                  "overridden": bool(args.tile_size or args.tile_stride)}
    records_path = out_dir / f"dets_{args.split}_{args.inference}.jsonl"
    det_path = out_dir / f"dets_{args.split}{suffix}.json"
    total = finalise(records_path, det_path)
    summary.update(stats)
    summary["detections"] = total
    summary["conf_threshold"] = DEFAULT_CONF
    summary["max_det"] = args.max_det
    summary["minutes"] = round((time.time() - started) / 60, 1)
    (out_dir / f"predict_summary{suffix}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {det_path} ({total} frame detections)")
    if args.inference == "tiled":
        print(f"tile manifest: {out_dir / f'tiles_used_{args.inference}.csv'}")

    if args.evaluate:
        from analyze import report

        detections = json.loads(det_path.read_text(encoding="utf-8"))
        result = report(f"{args.model} {args.inference}{suffix} on {args.split}",
                        gt, detections, args.max_det, None)
        del detections
        (out_dir / f"metrics{suffix}.json").write_text(
            json.dumps(
                {
                    "summary": result["summary"],
                    "rows": result["rows"],
                    "n_images": result["n_images"],
                    "n_boxes": result["n_boxes"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {out_dir / f'metrics{suffix}.json'}")


if __name__ == "__main__":
    main()
