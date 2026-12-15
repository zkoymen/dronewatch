"""Shared access to the split files, which are the single source of truth.

Which image belongs to which split is decided once, in ``splits/*.csv``, and every export,
training run and evaluation is tied back to those files. The fingerprint below is how that
tie is made checkable: an export records the fingerprint of the splits it was built from, a
training run records the fingerprint it is training on, and the two are compared before any
GPU time is spent.

That guard exists because a stale export is not visibly different from a correct one. The
split generator was corrected once - the first version leaked 1,554 still images across
train and test because session boundaries were inferred by integer-dividing file numbers by
50 - and an export built before that fix looks entirely normal on inspection.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

SPLIT_NAMES = ("train", "val", "test")


def read_split_files(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        return [row["file_name"] for row in csv.DictReader(handle)]


def split_fingerprint(splits_dir: Path, split_kind: str) -> dict:
    """Hash each split file so that a run can be tied to an exact set of images."""
    out: dict[str, dict] = {}
    for name in SPLIT_NAMES:
        path = splits_dir / f"{split_kind}_{name}.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            rows = sum(1 for _ in csv.DictReader(handle))
        out[name] = {
            "sha256_16": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
            "images": rows,
        }
    return out


def describe_fingerprint(fingerprint: dict) -> str:
    return "  ".join(
        f"{name}={value['images']} ({value['sha256_16']})"
        for name, value in sorted(fingerprint.items())
    )


def check_export_freshness(export_meta: Path, splits_dir: Path, split_kind: str) -> dict:
    """Refuse to use an export that was not built from the splits in the repository.

    Returns the fingerprint on success and raises otherwise. A missing fingerprint is also a
    failure: an export that cannot prove what it was built from is not usable evidence.
    """
    current = split_fingerprint(splits_dir, split_kind)
    if not current:
        # An empty fingerprint means the split files were not found at all, which is a different
        # problem from a mismatch and deserves a different message. It happened once already:
        # a relative --splits resolved against the wrong directory and a correct export was
        # reported as stale.
        raise SystemExit(
            f"no split files were found in {splits_dir.resolve() if splits_dir.exists() else splits_dir}.\n"
            "  Expected <split_kind>_train.csv, _val.csv and _test.csv there. Paths are resolved\n"
            "  relative to the repository root unless given as absolute paths."
        )
    if not export_meta.exists():
        raise SystemExit(
            f"{export_meta} does not exist, so this export cannot be tied to a split. "
            f"Rebuild it from {splits_dir}."
        )
    meta = json.loads(export_meta.read_text(encoding="utf-8"))
    recorded = meta.get("split_fingerprint")
    if not recorded:
        raise SystemExit(
            f"{export_meta} records no split fingerprint. It was produced before the split "
            f"files were hashed and cannot be trusted to match them; rebuild the export."
        )
    if recorded != current:
        raise SystemExit(
            "STALE EXPORT - the export was built from a different set of splits.\n"
            f"  export  : {export_meta}\n"
            f"  recorded: {describe_fingerprint(recorded)}\n"
            f"  current : {describe_fingerprint(current)}\n"
            "Training on this would compare arms on different data. Rebuild the export."
        )
    return current
