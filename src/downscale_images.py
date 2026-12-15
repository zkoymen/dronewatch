"""Make a smaller copy of the source frames, for the arms that never see full resolution.

Why this exists
---------------
The full-frame arms letterbox every image to 640 pixels. Reading a 3840x2160 JPEG to produce a
640-pixel view means decoding twelve times more pixels than the network can use, and with mosaic
enabled each training sample reads **four** images, so one epoch of arm B decodes about twenty-two
thousand 4K frames. On a two-core Colab runtime that dominates the epoch: the GPU sits idle waiting
for a CPU to finish unpacking pixels it will immediately throw away.

Downscaling once to 1280 pixels on the long side removes that cost without removing information.
A 1280x720 frame letterboxed to 640 is the same view of the world as a 3840x2160 frame letterboxed
to 640, to within the resampling filter, and the annotations are stored normalised so they need no
adjustment at all.

What this does **not** touch is the tiled arm. Tiles are cut at native resolution by
`tile_dataset.py` from the original frames, and that is the whole point of tiling; nothing here
changes them. Evaluation also reads the originals, so a checkpoint is scored on the real frames.

Usage::

    python src/downscale_images.py --source /content/dataset --dest /content/dataset_1280
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SOURCE_IMAGES = "images/train"
ANNOTATIONS = "annotations/instances_train.json"
DEFAULT_MAX_SIDE = 1280


def resized_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Long side becomes max_side, aspect preserved, never upscaled."""
    longest = max(width, height)
    if longest <= max_side:
        return width, height
    scale = max_side / longest
    return max(1, round(width * scale)), max(1, round(height * scale))


def convert_one(task: dict) -> tuple[str, int, bool]:
    from PIL import Image

    source = Path(task["source"])
    target = Path(task["target"])
    if target.exists():
        return source.name, 0, True

    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as handle:
        width, height = resized_size(handle.width, handle.height, task["max_side"])
        # JPEG decoding can be told to skip work when the target is smaller: draft() asks the
        # decoder for a reduced-scale image, which is where most of the saving comes from.
        handle.draft("RGB", (width, height))
        image = handle.convert("RGB").resize((width, height), Image.LANCZOS)
    partial = target.with_name(target.name + ".partial")
    image.save(partial, format="JPEG", quality=task["quality"], subsampling=0)
    os.replace(partial, target)
    return source.name, target.stat().st_size, False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="dataset root holding images/train")
    parser.add_argument("--dest", required=True)
    parser.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE)
    parser.add_argument("--quality", type=int, default=92)
    parser.add_argument("--workers", type=int, default=8, help="0 or 1 runs serially")
    parser.add_argument("--limit", type=int, default=0, help="first N images, for a quick check")
    args = parser.parse_args()

    source_root, dest_root = Path(args.source), Path(args.dest)
    source_dir = source_root / SOURCE_IMAGES
    if not source_dir.is_dir():
        raise SystemExit(f"{source_dir} is not a directory")

    names = sorted(path.name for path in source_dir.glob("*.jpg"))
    if args.limit:
        names = names[: args.limit]
    if not names:
        raise SystemExit(f"no .jpg files in {source_dir}")

    tasks = [
        {
            "source": str(source_dir / name),
            "target": str(dest_root / SOURCE_IMAGES / name),
            "max_side": args.max_side,
            "quality": args.quality,
        }
        for name in names
    ]
    (dest_root / SOURCE_IMAGES).mkdir(parents=True, exist_ok=True)

    # The annotations travel unchanged: bounding boxes are stored normalised, so a smaller image
    # needs no correction and the labels stay valid for both copies.
    annotations = source_root / ANNOTATIONS
    if annotations.exists():
        target_annotations = dest_root / ANNOTATIONS
        target_annotations.parent.mkdir(parents=True, exist_ok=True)
        if not target_annotations.exists():
            shutil.copy2(annotations, target_annotations)

    print(f"downscaling {len(tasks)} images to at most {args.max_side} px on the long side")
    started = time.time()
    written = 0
    skipped = 0
    produced = 0

    def report(done: int) -> None:
        elapsed = time.time() - started
        rate = done / max(elapsed, 1e-6)
        remaining = (len(tasks) - done) / max(rate, 1e-6) / 60
        print(f"  {done}/{len(tasks)} images, {produced / 1e6:.0f} MB written, "
              f"{elapsed / 60:.1f} min elapsed, about {remaining:.0f} min left", flush=True)

    if args.workers <= 1:
        for index, task in enumerate(tasks, 1):
            _name, size, reused = convert_one(task)
            produced += size
            skipped += int(reused)
            written += int(not reused)
            if index % 200 == 0 or index == len(tasks):
                report(index)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, (_name, size, reused) in enumerate(
                pool.map(convert_one, tasks, chunksize=8), 1
            ):
                produced += size
                skipped += int(reused)
                written += int(not reused)
                if index % 200 == 0 or index == len(tasks):
                    report(index)

    elapsed = (time.time() - started) / 60
    total = sum(path.stat().st_size for path in (dest_root / SOURCE_IMAGES).glob("*.jpg"))
    print(f"\n{written} written, {skipped} already present, in {elapsed:.1f} minutes")
    print(f"{dest_root} holds {total / 1e9:.2f} GB")
    print("point the full-frame exports at this directory; leave the original alone for tiling")


if __name__ == "__main__":
    main()
