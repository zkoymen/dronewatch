"""Stratified error analysis for the detector comparison.

This is where the project's contribution is actually produced. A single average precision
number says almost nothing about a maritime search-and-rescue detector; what matters is *where*
it fails. This script slices the same detections by class, by object size, by drone platform
and by flight altitude, and reports each slice with its own ground-truth count attached.

Two design rules are enforced deliberately:

* **Every cell carries its support.** A cell with no ground-truth instances is reported as
  undefined and excluded from any mean, never silently counted as zero. Averaging a missing
  class in as 0.0 is the most common way a table like this lies.
* **Cells with very few instances are flagged.** Average precision computed from a handful of
  boxes is noise, and it must be labelled as such rather than presented as a finding.

Usage::

    python src/analyze.py --gt gt.json --dt dets.json --dataset /path/to/dataset --out analysis
    python src/analyze.py --gt gt.json --dt-a a.json --dt-b b.json --label-a leaky --label-b clean
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from coco_eval import evaluate_data

CLASS_NAMES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
SMALL_SUPPORT = 20
ALTITUDE_BINS = [(0, 20), (20, 35), (35, 50), (50, 10_000)]
SIZE_BINS = [("small", "AP_small"), ("medium", "AP_medium"), ("large", "AP_large")]


def subset_gt(gt: dict, image_ids: set[int]) -> dict:
    return {
        "images": [im for im in gt["images"] if im["id"] in image_ids],
        "annotations": [a for a in gt["annotations"] if a["image_id"] in image_ids],
        "categories": gt["categories"],
    }


def subset_dt(detections: list, image_ids: set[int]) -> list:
    return [d for d in detections if d["image_id"] in image_ids]


def image_strata(gt: dict) -> dict[str, dict[str, set[int]]]:
    """Group image ids by platform and by altitude band."""
    by_platform: dict[str, set[int]] = defaultdict(set)
    by_altitude: dict[str, set[int]] = defaultdict(set)

    for image in gt["images"]:
        source = image.get("source") or {}
        by_platform[source.get("drone") or "unknown"].add(image["id"])

        meta = image.get("meta") or {}
        altitude = meta.get("height_above_takeoff(meter)")
        if altitude is None:
            by_altitude["unknown"].add(image["id"])
            continue
        placed = False
        for low, high in ALTITUDE_BINS:
            if low <= float(altitude) < high:
                by_altitude[f"{low}-{high if high < 10_000 else '+'}m"].add(image["id"])
                placed = True
                break
        if not placed:
            by_altitude["unknown"].add(image["id"])

    return {"platform": by_platform, "altitude": by_altitude}


def score(gt: dict, detections: list, max_dets: int) -> dict:
    return evaluate_data(gt, detections, max_dets=max_dets)


def format_ap(value: float) -> str:
    return "  n/a " if value is None or value != value else f"{value:.4f}"


def report(title: str, gt: dict, detections: list, max_dets: int, image_ids: set[int] | None,
           flag_low_support: bool = True) -> dict:
    if image_ids is not None:
        gt_slice = subset_gt(gt, image_ids)
        dt_slice = subset_dt(detections, image_ids)
    else:
        gt_slice, dt_slice = gt, detections

    n_images = len(gt_slice["images"])
    n_boxes = len(gt_slice["annotations"])
    support = defaultdict(int)
    for ann in gt_slice["annotations"]:
        support[ann["category_id"]] += 1

    result = score(gt_slice, dt_slice, max_dets)
    print(f"\n{title}")
    print(f"  images={n_images}  gt_boxes={n_boxes}  detections={len(dt_slice)}")
    print(f"  AP={format_ap(result['AP'])}  AP50={format_ap(result['AP50'])}  "
          f"AP75={format_ap(result['AP75'])}")
    print(f"  AP_small={format_ap(result['AP_small'])}  AP_medium={format_ap(result['AP_medium'])}"
          f"  AP_large={format_ap(result['AP_large'])}")

    print("  per class:")
    rows = []
    for category in sorted(support):
        if category == 0:
            continue
        value = result["per_category_AP"].get(category)
        n = support[category]
        flag = ""
        if flag_low_support and n < SMALL_SUPPORT:
            flag = f"   <- only {n} instances, treat as indicative"
        name = CLASS_NAMES[category - 1] if 1 <= category <= 5 else str(category)
        print(f"    {name:<24} AP={format_ap(value)}  n={n}{flag}")
        rows.append(
            {"stratum": title, "class": name, "AP": value, "n_instances": n, "n_images": n_images}
        )
    return {"summary": result, "rows": rows, "n_images": n_images, "n_boxes": n_boxes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--dt")
    parser.add_argument("--dt-a", help="first of two runs to compare (for example the leaky split)")
    parser.add_argument("--dt-b", help="second of two runs to compare")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    parser.add_argument("--dataset", help="dataset root, needed for platform and altitude strata")
    parser.add_argument("--out", default="analysis")
    parser.add_argument("--max-dets", type=int, default=100)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    print(f"ground truth: {len(gt['images'])} images, {len(gt['annotations'])} boxes")

    all_rows: list[dict] = []
    payload: dict = {}

    if args.dt_a and args.dt_b:
        dets_a = json.loads(Path(args.dt_a).read_text(encoding="utf-8"))
        dets_b = json.loads(Path(args.dt_b).read_text(encoding="utf-8"))

        res_a = report(f"overall ({args.label_a})", gt, dets_a, args.max_dets, None)
        res_b = report(f"overall ({args.label_b})", gt, dets_b, args.max_dets, None)
        all_rows += res_a["rows"] + res_b["rows"]

        gap = None
        if res_a["summary"]["AP"] == res_a["summary"]["AP"] and \
           res_b["summary"]["AP"] == res_b["summary"]["AP"]:
            gap = res_a["summary"]["AP"] - res_b["summary"]["AP"]
            print(f"\nLEAKAGE GAP: {args.label_a} AP {res_a['summary']['AP']:.4f} minus "
                  f"{args.label_b} AP {res_b['summary']['AP']:.4f} = {gap:+.4f}")
            print("  Both numbers come from the SAME checkpoint, so this difference contains")
            print("  no training variance: it isolates the effect of the split itself.")

        payload = {"a": {args.label_a: res_a["summary"]}, "b": {args.label_b: res_b["summary"]},
                   "leakage_gap_AP": gap}
    else:
        if not args.dt:
            raise SystemExit("provide --dt, or both --dt-a and --dt-b")
        detections = json.loads(Path(args.dt).read_text(encoding="utf-8"))
        overall = report("overall", gt, detections, args.max_dets, None)
        all_rows += overall["rows"]
        payload["overall"] = overall["summary"]

        strata = image_strata(gt)
        for kind, groups in strata.items():
            print(f"\n================ by {kind} ================")
            payload[kind] = {}
            for name in sorted(groups):
                ids = groups[name]
                res = report(f"{kind}={name}", gt, detections, args.max_dets, ids)
                payload[kind][name] = {"summary": res["summary"], "n_images": res["n_images"],
                                       "n_boxes": res["n_boxes"]}
                for row in res["rows"]:
                    row["stratum"] = f"{kind}={name}"
                all_rows += res["rows"]

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)

    if all_rows:
        with (out_dir / "metrics_table.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["stratum", "class", "AP", "n_instances", "n_images"]
            )
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"\nwrote {out_dir / 'metrics.json'} and {out_dir / 'metrics_table.csv'}")


if __name__ == "__main__":
    main()
