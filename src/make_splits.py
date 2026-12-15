"""Build reproducible splits for SeaDronesSee Object Detection v2.

Source of truth: the official COCO annotations under ``annotations/``. This script writes
four split families over the 8,930 fully labelled training images. All of them are plain
CSVs of file names so that every reported number is traceable to an exact image set.

Split families
--------------
``grouped_*``      70/15/15 with whole source videos held out. The honest protocol: frames
                   from one video are near-duplicates, so a per-image split leaks.
``random_*``       The same proportions drawn per image, reproducing the optimism of the
                   official validation split.
``leakage_*``      The headline experiment. Videos are divided into two disjoint halves.
                   The model trains on most of half A and is evaluated on (a) held-out
                   images from half A -- same videos as training, therefore leaky -- and
                   (b) images from half B, whose videos were never seen. One checkpoint,
                   two test sets, so the difference isolates leakage with no training
                   variance.
``cv5/fold{i}_*``  Video-grouped 5-fold cross-validation. Folds are balanced on PER-CLASS
                   INSTANCE COUNTS rather than image counts, because whole-video allocation
                   otherwise concentrates rare classes into single folds: measured
                   variation of 12x for life_saving_appliances and 8x for jetski.

Usage::

    python src/make_splits.py --dataset /path/to/seadronessee-odv2 --out splits
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 0
CLASS_IDS = (1, 2, 3, 4, 5)
CLASS_NAMES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
MAIN_SPLITS = ("train", "val", "test")
MAIN_SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}
N_FOLDS = 5
# Still images carry no video field, so sessions are inferred from the file numbering: a jump
# larger than this between consecutive file numbers is treated as the start of a new session.
# This is a heuristic and is documented as such.
SESSION_GAP = 20


def load_annotations(dataset: Path) -> dict:
    with (dataset / "annotations" / "instances_train.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def source_dict(image: dict) -> dict:
    """Return the image's `source` as a dictionary.

    The official train and validation files store `source` as a dictionary, but the test file
    stores it as a bare string such as "mavic". Code that calls `.get()` on it unguarded raises
    AttributeError, so every access goes through here.
    """
    source = image.get("source")
    return source if isinstance(source, dict) else {}


def build_session_map(images: list[dict]) -> dict[str, str]:
    """Infer still-image sessions from gaps in the file numbering, per folder."""
    numbers: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for image in images:
        source = source_dict(image)
        if source.get("video"):
            continue
        folder = source.get("folder_name") or "stills"
        name = source.get("image_name") or image.get("file_name") or ""
        digits = re.findall(r"(\d+)", name)
        if digits:
            numbers[folder].append((int(digits[-1]), image["file_name"]))

    session_of: dict[str, str] = {}
    for folder, entries in numbers.items():
        entries.sort()
        session = 0
        previous = None
        for number, file_name in entries:
            if previous is not None and number - previous > SESSION_GAP:
                session += 1
            previous = number
            session_of[file_name] = f"stills:{folder}:{session:03d}"
    return session_of


def group_key(image: dict, session_of: dict[str, str]) -> str:
    """Leakage-safe grouping key: one source video is one group, one still session is one group."""
    source = source_dict(image)
    video = source.get("video")
    if video:
        return f"video:{video}"
    return session_of.get(image["file_name"], f"stills:{image['file_name']}")


def allocate(groups: dict[str, list[str]], vectors: dict[str, list[int]], parts: tuple[str, ...],
             shares: dict[str, float]) -> dict[str, list[str]]:
    """Greedily assign whole groups so that per-class instance counts approach the shares."""
    totals = [sum(vectors[g][i] for g in groups) for i in range(len(CLASS_IDS))]
    current = {p: [0] * len(CLASS_IDS) for p in parts}
    assigned: dict[str, list[str]] = {p: [] for p in parts}

    order = sorted(groups, key=lambda g: (-sum(vectors[g]), g))
    for key in order:
        best, best_score = parts[0], float("-inf")
        for part in parts:
            score = 0.0
            for i, total in enumerate(totals):
                if total == 0:
                    continue
                want = shares[part] * total
                deficit = (want - current[part][i]) / total
                score = max(score, deficit)
            if score > best_score:
                best, best_score = part, score
        assigned[best].extend(groups[key])
        for i, value in enumerate(vectors[key]):
            current[best][i] += value
    return assigned


def allocate_random(images: list[str], shares: dict[str, float], rng: random.Random) -> dict[str, list[str]]:
    shuffled = list(images)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * shares["train"])
    n_val = int(n * shares["val"])
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def write_family(out_dir: Path, family: str, assignment: dict[str, list[str]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for part, files in assignment.items():
        with (out_dir / f"{family}_{part}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["file_name"])
            writer.writerows((f,) for f in sorted(files))


def audit(name: str, assignment: dict[str, list[str]], vectors: dict[str, list[int]],
          group_of: dict[str, str], image_of: dict[str, dict]) -> None:
    """Print the per-part audit table that every reported split must pass."""
    print(f"=== {name} ===")
    header = f"  {'part':<11}{'videos':>7}{'images':>8}" + "".join(f"{c[:11]:>13}" for c in CLASS_NAMES)
    print(header)
    for part in assignment:
        files = assignment[part]
        videos = len({group_of[f] for f in files})
        totals = [0] * len(CLASS_IDS)
        for f in files:
            vec = vectors[group_of[f]]
            for i, value in enumerate(vec):
                totals[i] += value
        row = f"  {part:<11}{videos:>7}{len(files):>8}" + "".join(f"{t:>13}" for t in totals)
        print(row)
    print()


def verify_no_leak(assignment: dict[str, list[str]], group_of: dict[str, str]) -> None:
    owner: dict[str, str] = {}
    for part, files in assignment.items():
        for f in files:
            if f in owner:
                raise AssertionError(f"image in two parts: {f}")
            owner[f] = part
    by_group: dict[str, set[str]] = defaultdict(set)
    for f, part in owner.items():
        by_group[group_of[f]].add(part)
    leaks = {g: sorted(p) for g, p in by_group.items() if len(p) > 1}
    if leaks:
        raise AssertionError(f"group crosses parts: {list(leaks.items())[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", default="splits")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    out_dir = Path(args.out)
    data = load_annotations(dataset)

    per_image = defaultdict(Counter)
    for ann in data["annotations"]:
        per_image[ann["image_id"]][ann["category_id"]] += 1

    session_of = build_session_map(data["images"])

    groups: dict[str, list[str]] = defaultdict(list)
    group_of: dict[str, str] = {}
    image_of: dict[str, dict] = {}
    for image in data["images"]:
        key = group_key(image, session_of)
        groups[key].append(image["file_name"])
        group_of[image["file_name"]] = key
        image_of[image["file_name"]] = image

    vectors: dict[str, list[int]] = {
        key: [sum(per_image[image_of[f]["id"]][c] for f in members) for c in CLASS_IDS]
        for key, members in groups.items()
    }

    print(f"images: {len(data['images'])}   groups: {len(groups)}   "
          f"video groups: {sum(1 for k in groups if k.startswith('video:'))}\n")

    # 1. main grouped split and its random counterpart
    grouped = allocate(groups, vectors, MAIN_SPLITS, MAIN_SHARES)
    random_split = allocate_random(list(image_of), MAIN_SHARES, random.Random(SEED))
    audit("grouped 70/15/15 (whole videos held out)", grouped, vectors, group_of, image_of)
    audit("random 70/15/15 (per image)", random_split, vectors, group_of, image_of)
    verify_no_leak(grouped, group_of)
    print("verification: no group crosses a part boundary  OK\n")

    # 2. leakage experiment: two disjoint video halves
    video_groups = [g for g in groups if g.startswith("video:")]
    rng = random.Random(SEED)
    rng.shuffle(video_groups)
    half = len(video_groups) // 2
    half_a, half_b = video_groups[:half], video_groups[half:]

    a_files = [f for g in half_a for f in groups[g]]
    b_files = [f for g in half_b for f in groups[g]]
    rng.shuffle(a_files)
    cut = int(len(a_files) * 0.85)
    leakage = {
        "train": a_files[:cut],
        "test_leaky": a_files[cut:],
        "test_clean": b_files,
    }
    audit("leakage experiment (train on half A, two test sets)", leakage, vectors, group_of, image_of)

    # 3. grouped 5-fold cross-validation
    fold_parts = tuple(f"fold{i}" for i in range(N_FOLDS))
    fold_shares = {p: 1.0 / N_FOLDS for p in fold_parts}
    folds = allocate(groups, vectors, fold_parts, fold_shares)
    audit(f"grouped {N_FOLDS}-fold, balanced on per-class instances", folds, vectors, group_of, image_of)

    # ---- write -------------------------------------------------------------------
    write_family(out_dir, "grouped", grouped)
    write_family(out_dir, "random", random_split)
    write_family(out_dir, "leakage", leakage)
    cv_dir = out_dir / "cv5"
    for fold in fold_parts:
        write_family(cv_dir, fold, {"test": folds[fold]})

    meta = {
        "dataset": "SeaDronesSee Object Detection v2",
        "source_annotation": "annotations/instances_train.json",
        "seed": SEED,
        "group_definition": "one source video is one group; stills are grouped into inferred sessions",
        "session_gap": SESSION_GAP,
        "class_names": CLASS_NAMES,
        "source_category_ids": list(CLASS_IDS),
        "group_count": len(groups),
        "image_count": len(data["images"]),
        "counts": {
            family: {part: len(files) for part, files in assignment.items()}
            for family, assignment in (
                ("grouped", grouped),
                ("random", random_split),
                ("leakage", leakage),
            )
        },
    }
    (out_dir / "split_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
