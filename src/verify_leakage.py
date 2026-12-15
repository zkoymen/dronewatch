"""Verify whether the official SeaDronesSee ODv2 train/val split really leaks across flights.

Three separate questions, each answered from the shipped files alone:

1. Provenance. Did the split come from the organisers, or was it created locally? The file
   counts and the folder structure are compared against the counts published on the official
   website.

2. Correspondence. Does ``instances_val.json`` describe exactly the images sitting in
   ``images/val/``? If the annotation files and the image folders disagree, the split is not
   what it claims to be.

3. The real test. Sharing a *source video name* only implies leakage if that name identifies one
   flight. If the same file name was reused across different flights, dates or locations, then
   "same video" is meaningless and the leakage claim is wrong. This is checked by comparing, for
   images that share a video name, their capture timestamps and their GPS coordinates.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import os
import sys

# Dataset root: first argument, else $SEADRONESSEE, else ./seadronessee-odv2
DATASET = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SEADRONESSEE", "seadronessee-odv2"))

# Published on https://seadronessee.cs.uni-tuebingen.de/ (dataset page, retrieved 2026-10-14):
# "Object Detection v2: 8,930 train images, 1,547 validation images, 3,750 testing images"
OFFICIAL = {"train": 8930, "val": 1547, "test": 3750}


def load(split):
    with (DATASET / "annotations" / f"instances_{split}.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def source_dict(image: dict) -> dict:
    """`source` is a dict in train/val but a bare string in the official test file."""
    source = image.get("source")
    return source if isinstance(source, dict) else {}


def haversine_meters(lat1, lon1, lat2, lon2):
    radius = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def main():
    print("=" * 74)
    print("1. PROVENANCE — do the local files match the officially published split?")
    print("=" * 74)

    annotations = {}
    for split in OFFICIAL:
        path = DATASET / "annotations" / f"instances_{split}.json"
        if not path.exists():
            print(f"  {split}: annotation file MISSING")
            continue
        data = load(split)
        annotations[split] = data
        files_on_disk = sorted(p.name for p in (DATASET / "images" / split).glob("*.jpg"))
        declared = sorted(im["file_name"] for im in data["images"])
        print(f"  {split}:")
        print(f"    official count published by the organisers : {OFFICIAL[split]}")
        print(f"    images present in images/{split}/          : {len(files_on_disk)}")
        print(f"    images declared in instances_{split}.json  : {len(declared)}")
        print(f"    sets identical                             : "
              f"{set(files_on_disk) == set(declared)}")

    print()
    print("=" * 74)
    print("2. IS 'SAME VIDEO NAME' ACTUALLY 'SAME FLIGHT'?")
    print("=" * 74)

    train = annotations["train"]
    val = annotations["val"]

    def collect(data):
        out = defaultdict(list)
        for im in data["images"]:
            src = source_dict(im)
            video = src.get("video")
            if not video:
                continue
            meta = im.get("meta") or {}
            out[video].append(
                {
                    "file": im["file_name"],
                    "when": im.get("date_time") or meta.get("datetime(utc)"),
                    "lat": meta.get("latitude"),
                    "lon": meta.get("longitude"),
                }
            )
        return out

    train_by_video = collect(train)
    val_by_video = collect(val)

    shared = sorted(set(train_by_video) & set(val_by_video))
    print(f"  video names in train: {len(train_by_video)}")
    print(f"  video names in val  : {len(val_by_video)}")
    print(f"  names in both       : {len(shared)}")
    print()

    # If one video name really is one flight, all its images should be close in time and space.
    print("  Per shared video name: is it consistent with ONE flight?")
    print()
    print(f"  {'video':<32}{'tr':>5}{'va':>5}{'time span h':>13}{'loc span km':>13}"
          f"{'nearest va-tr m':>17}")
    print("  " + "-" * 90)

    verdicts = []
    for video in shared:
        tr, va = train_by_video[video], val_by_video[video]

        def span(rows, key):
            values = [r[key] for r in rows if r[key]]
            return values

        times = span(tr, "when") + span(va, "when")
        time_span_h = None
        if times:
            parsed = sorted(times)
            try:
                from datetime import datetime
                first = datetime.fromisoformat(parsed[0].replace(" ", "T"))
                last = datetime.fromisoformat(parsed[-1].replace(" ", "T"))
                time_span_h = (last - first).total_seconds() / 3600.0
            except Exception:
                time_span_h = None

        coords = [(r["lat"], r["lon"]) for r in tr + va if r["lat"] and r["lon"]]
        loc_span_km = None
        if len(coords) > 1:
            lats = [c[0] for c in coords]
            lons = [c[1] for c in coords]
            loc_span_km = haversine_meters(min(lats), min(lons), max(lats), max(lons)) / 1000.0

        # nearest validation image to any training image of the same video
        nearest = None
        tr_coords = [(r["lat"], r["lon"]) for r in tr if r["lat"] and r["lon"]]
        va_coords = [(r["lat"], r["lon"]) for r in va if r["lat"] and r["lon"]]
        if tr_coords and va_coords:
            best = min(
                haversine_meters(a[0], a[1], b[0], b[1])
                for a in va_coords[:40]
                for b in tr_coords[:40]
            )
            nearest = best

        print(f"  {video[:31]:<32}{len(tr):>5}{len(va):>5}"
              f"{(f'{time_span_h:.1f}' if time_span_h is not None else 'n/a'):>13}"
              f"{(f'{loc_span_km:.2f}' if loc_span_km is not None else 'n/a'):>13}"
              f"{(f'{nearest:.1f}' if nearest is not None else 'n/a'):>17}")

        if time_span_h is not None and loc_span_km is not None:
            verdicts.append((video, time_span_h, loc_span_km, nearest))

    print()
    if verdicts:
        big_time = [v for v in verdicts if v[1] > 24]
        big_space = [v for v in verdicts if v[2] > 5]
        print(f"  video names spanning more than 24 hours : {len(big_time)}")
        print(f"  video names spanning more than 5 km     : {len(big_space)}")
        nearest_values = [v[3] for v in verdicts if v[3] is not None]
        if nearest_values:
            nearest_values.sort()
            print(f"  distance from a val image to the nearest train image of the same video name:")
            print(f"    median {nearest_values[len(nearest_values)//2]:.1f} m   "
                  f"min {nearest_values[0]:.1f} m   max {nearest_values[-1]:.1f} m")


if __name__ == "__main__":
    main()
