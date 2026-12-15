"""Train one detector arm from a single run config file.

One script drives both families so that the comparison stays controlled: identical data,
identical splits, identical checkpointing discipline. Only the architecture differs.

Every run is described by one JSON file in ``configs/`` and the resolved settings are written
to ``run_config.json`` next to the outputs, together with library versions, the fingerprint of
the split files actually used, and the fingerprint the export was built from. That is what
makes "same configuration" auditable after the fact rather than a claim about a memory.

Four operational rules are built in, each because it has already cost time or would:

* **Resumable.** Colab has no background execution; a closed tab kills the runtime. Ultralytics
  resumes from ``last.pt``, and RF-DETR's own resume support is probed rather than assumed.
* **Checkpointed off the runtime.** Training writes to local disk for speed and a background
  thread mirrors checkpoints to a directory that survives, because ``/content`` does not.
* **Refuses a stale export.** The export must have been built from the split files currently in
  the repository. An export built from an older split looks completely normal and would make
  the arms incomparable.
* **Reads the settings back.** RF-DETR has been reported to ignore ``lr`` silently. Silent
  misconfiguration is worse than a crash, so the resolved values are read from the model and
  compared with what was asked for.

Usage::

    python src/train.py --config configs/arm_a_yolo26_tiled.json
    python src/train.py --config configs/arm_b_yolo26_full.json --epochs 4   # CLI wins
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# Line-buffered output, set from inside rather than from the caller. A child process writing to a
# pipe has its standard output block buffered, so a training run can sit silent for minutes with
# nothing on screen while it is in fact working - the banner, the model table and the dataset scan
# all wait for the buffer to fill. Reconfiguring here means the fix travels with the script
# instead of depending on how it was launched.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):  # not a real stream; nothing to reconfigure
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits_io import check_export_freshness, describe_fingerprint, split_fingerprint  # noqa: E402

# Colab has no background execution, so anything left only in /content is lost with the runtime.
# Everything small is mirrored to a surviving directory by a thread while training runs.
MIRROR_INTERVAL_SECONDS = 30
MIRROR_SETTLE_SECONDS = 8
# The rule is "everything worth keeping and small enough to move", not a list of patterns that grows
# every time something is forgotten. That list was the source of the problem: it carried the weights,
# then `results.csv`, then the plots, and each addition followed an incident where a session died
# holding the only copy of something. Run records, arguments, metrics, curves and rendered figures
# are all small files inside the run directory, so they are all mirrored.
#
# Two things are excluded on purpose. `.jsonl` holds per-image detections, which are hundreds of
# megabytes and can be regenerated from a checkpoint; anything above MIRROR_MAX_BYTES is excluded
# for the same reason.
MIRROR_MAX_BYTES = 20 * 1024 * 1024
MIRROR_EXCLUDED_SUFFIXES = (".jsonl", ".partial")

# Paths in a config file are written relative to the repository, so they mean the same thing
# wherever the command is run from. Resolving them against the current working directory instead
# produced a false staleness failure: started from outside the repository, the default --splits
# pointed at nothing, the split fingerprint came back empty, and a perfectly good export was
# refused as stale.
REPO_ROOT = Path(__file__).resolve().parent.parent


def repo_path(value):
    """Resolve a configured path against the repository root rather than the current directory."""
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else (REPO_ROOT / path)

DEFAULTS: dict = {
    "model": None,                 # "yolo26" or "rfdetr"
    "prepared": None,              # export produced by prepare_dataset.py or tile_dataset.py
    "out": None,                   # where this run writes
    "splits": "splits",
    "split_kind": "grouped",
    "epochs": 100,
    "batch": 16,
    "imgsz": 640,
    "resolution": 640,
    "grad_accum": 1,
    "lr": 1e-4,
    "rfdetr_size": "small",
    "seed": 0,
    "workers": 8,
    "patience": 100,
    "resume": False,
    "ckpt_mirror": None,           # e.g. /content/drive/MyDrive/dronewatch-runs/arm_a
    "checkpoint_candidates": [],
    "cache": False,
    "ultralytics": {},
    "rfdetr": {},
}

BEST_CHECKPOINT_RULE = {
    "yolo26": (
        "best.pt, chosen by Ultralytics fitness = 0.1 * mAP50 + 0.9 * mAP50-95 on the "
        "validation split this run was configured with"
    ),
    "rfdetr": (
        "checkpoint_best_ema.pth, the EMA weights with the best validation mean average "
        "precision. Corrected from an earlier note that said 'best validation loss': the "
        "training log states that val/loss is not computed unless compute_val_loss=True, so "
        "the monitored quantity is mAP and not a loss."
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def versions() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_cuda": None,
    }
    for module in ("numpy", "torch", "ultralytics", "rfdetr", "pytorch_lightning"):
        try:
            imported = __import__(module)
            info[module] = getattr(imported, "__version__", "unknown")
        except Exception:  # noqa: BLE001 - a missing optional library is information, not an error
            info[module] = None
    try:
        import torch

        info["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 1
            )
    except Exception:  # noqa: BLE001
        pass
    return info


# ----------------------------------------------------------------------- run description


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", help="one JSON file per run; CLI flags override it")
    parser.add_argument("--model", choices=["yolo26", "rfdetr"])
    parser.add_argument("--prepared")
    parser.add_argument("--out")
    parser.add_argument("--splits")
    parser.add_argument("--split-kind", choices=["grouped", "random"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--rfdetr-size", choices=["small", "medium"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--ckpt-mirror")
    parser.add_argument("--checkpoint-candidates", nargs="+")
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--cache", action="store_true", default=None)
    parser.add_argument("--skip-staleness-check", action="store_true")
    parser.add_argument(
        "--allow-limited-export",
        action="store_true",
        help=(
            "accept an export built with --limit. A diagnostic run needs a handful of images; "
            "a real run never does, and the guard against one is deliberately explicit"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve the config, verify the export and write run_config.json, then stop",
    )
    return parser


def resolve_settings(argv=None) -> tuple[dict, dict, argparse.Namespace]:
    parser = build_parser()
    args = parser.parse_args(argv)
    provided = {key: value for key, value in vars(args).items() if value is not None}
    # Parser control flags are not run settings and must not end up in the recorded config.
    skip_staleness_check = bool(provided.pop("skip_staleness_check", False))
    args.skip_staleness_check = skip_staleness_check
    allow_limited = bool(provided.pop("allow_limited_export", False))
    args.allow_limited_export = allow_limited
    provided.pop("dry_run", None)

    config: dict = {}
    config_path = provided.pop("config", None)
    if config_path:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        unknown = set(config) - set(DEFAULTS) - {"run", "arm", "description", "notes"}
        if unknown:
            # A typo in a config key would otherwise be silently ignored, and the run would
            # quietly use the default instead of what was intended.
            raise SystemExit(
                f"unknown keys in {config_path}: {sorted(unknown)}.\n"
                f"known keys: {sorted(DEFAULTS)}"
            )

    settings = {**DEFAULTS, **{k: v for k, v in config.items() if k in DEFAULTS}, **provided}
    for required in ("model", "prepared", "out"):
        if not settings.get(required):
            raise SystemExit(f"'{required}' is required, in the config file or on the command line")
    if settings["model"] == "yolo26" and not settings["checkpoint_candidates"]:
        raise SystemExit("checkpoint_candidates is empty; name the pretrained checkpoint to start from")
    for key in ("splits", "prepared", "out", "ckpt_mirror"):
        settings[key] = repo_path(settings.get(key))
    return settings, config, args


def check_export(prepared: Path, splits_dir: Path, split_kind: str, skip: bool,
                 allow_limited: bool = False) -> tuple[dict, dict]:
    """Verify the export matches the committed splits, and refuse a smoke-sized one."""
    meta_path = None
    for candidate in ("tile_meta.json", "prepare_meta.json"):
        if (prepared / candidate).exists():
            meta_path = prepared / candidate
            break
    if meta_path is None:
        raise SystemExit(
            f"{prepared} holds neither tile_meta.json nor prepare_meta.json, so it is not an "
            "export this project produced. Build it with prepare_dataset.py or tile_dataset.py."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fingerprint = split_fingerprint(splits_dir, split_kind)
    if skip:
        print(f"WARNING: staleness check skipped on request ({meta_path})")
    else:
        check_export_freshness(meta_path, splits_dir, split_kind)
        print(f"export is current: {describe_fingerprint(fingerprint)}")
    if meta.get("limit"):
        if not allow_limited:
            raise SystemExit(
                f"{meta_path} was built with a limit of {meta['limit']} images per split. That is "
                "a diagnostic export; a real run needs the full split.\n"
                "  A diagnostic run states its intent with --allow-limited-export."
            )
        print(f"NOTE: diagnostic run on an export limited to {meta['limit']} images per split")
    return meta, fingerprint


class CheckpointMirror(threading.Thread):
    """Copy checkpoint files to a surviving directory while training runs.

    Training writes to local disk because Drive is slow for the many small reads a dataloader
    makes, and this thread copies the checkpoints out. A file is only copied once its
    modification time is a few seconds old, so nothing is mirrored mid-write, and the copy
    goes to a temporary name before being moved into place so a mirror is never half a file.
    """

    def __init__(self, source: Path, destination: Path) -> None:
        super().__init__(daemon=True, name="checkpoint-mirror")
        self.source = source
        self.destination = destination
        self._stop = threading.Event()
        self.copied: dict[str, float] = {}

    def _candidates(self):
        for path in self.source.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix in MIRROR_EXCLUDED_SUFFIXES:
                continue
            try:
                if path.stat().st_size > MIRROR_MAX_BYTES:
                    continue
            except OSError:
                continue
            yield path

    def sync(self) -> None:
        now = time.time()
        for path in self._candidates():
            try:
                stat = path.stat()
            except OSError:
                continue
            if now - stat.st_mtime < MIRROR_SETTLE_SECONDS:
                continue
            if self.copied.get(str(path)) == stat.st_mtime:
                continue
            target = self.destination / path.relative_to(self.source)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            try:
                shutil.copy2(path, partial)
                os.replace(partial, target)
            except OSError as exc:
                print(f"  mirror: could not copy {path.name}: {type(exc).__name__}: {exc}")
                continue
            self.copied[str(path)] = stat.st_mtime
            print(f"  mirror: {target} ({target.stat().st_size / 1e6:.1f} MB)")

    def run(self) -> None:
        while not self._stop.wait(MIRROR_INTERVAL_SECONDS):
            self.sync()

    def stop(self) -> None:
        self._stop.set()
        self.sync()


# ---------------------------------------------------------------------------- training


def train_yolo(prepared: Path, out_dir: Path, settings: dict) -> dict:
    from ultralytics import YOLO

    data = prepared / "yolo" / "data.yaml"
    if not data.exists():
        raise SystemExit(f"{data} not found; the export does not contain a YOLO layout")

    weights_dir = out_dir / "train" / "weights"
    outcome: dict = {"resumed": False}
    model = None

    if settings["resume"]:
        last = weights_dir / "last.pt"
        if not last.exists():
            raise SystemExit(
                f"--resume was given but {last} does not exist. Mirroring puts a copy in the "
                "mirror directory; restore it to that path and run again."
            )
        # Ultralytics reloads every training argument from the checkpoint's own saved args, so
        # passing them again here would either be ignored or conflict with the checkpoint.
        print(f"resuming from {last}")
        model = YOLO(str(last))
        model.train(resume=True)
        outcome["resumed"] = True
        outcome["checkpoint"] = str(last)
    else:
        kwargs = {
            "data": str(data),
            "epochs": settings["epochs"],
            "imgsz": settings["imgsz"],
            "batch": settings["batch"],
            "seed": settings["seed"],
            "patience": settings["patience"],
            "workers": settings["workers"],
            "cache": settings["cache"],
            "project": str(out_dir),
            "name": "train",
            "exist_ok": True,
            "deterministic": True,
            "val": True,
            "plots": True,
        }
        kwargs.update(settings["ultralytics"])
        last_error = None
        for candidate in settings["checkpoint_candidates"]:
            try:
                model = YOLO(candidate)
                model.train(**kwargs)
            except Exception as exc:  # noqa: BLE001 - try the next named checkpoint
                last_error = f"{candidate}: {type(exc).__name__}: {exc}"
                print(f"failed with {last_error}")
                continue
            outcome["checkpoint"] = candidate
            (out_dir / "checkpoint_name.txt").write_text(candidate, encoding="utf-8")
            break
        if "checkpoint" not in outcome:
            raise SystemExit(f"no YOLO checkpoint could be trained. Last error: {last_error}")

    best = weights_dir / "best.pt"
    if not best.exists():
        raise SystemExit(f"training finished but {best} was not written")
    outcome["weights"] = str(best)
    outcome["results_csv"] = str(out_dir / "train" / "results.csv")
    outcome["effective_args"] = effective_args(model)
    return outcome


def train_rfdetr(prepared: Path, out_dir: Path, settings: dict) -> dict:
    import rfdetr
    from rfdetr import RFDETRMedium, RFDETRSmall

    dataset_dir = prepared / "rfdetr"
    if not (dataset_dir / "train" / "_annotations.coco.json").exists():
        raise SystemExit(f"{dataset_dir} is not a Roboflow-layout export; RF-DETR needs one")

    resolution = settings["resolution"]
    if resolution % 32 != 0:
        raise SystemExit(f"resolution {resolution} must be divisible by 32")

    builder = {"small": RFDETRSmall, "medium": RFDETRMedium}[settings["rfdetr_size"]]
    model = builder()
    requested_lr = settings["lr"]
    print(f"rfdetr {getattr(rfdetr, '__version__', 'unknown')}, size={settings['rfdetr_size']}")

    kwargs = {
        "dataset_dir": str(dataset_dir),
        "epochs": settings["epochs"],
        "batch_size": settings["batch"],
        "grad_accum_steps": settings["grad_accum"],
        "lr": requested_lr,
        "resolution": resolution,
        # Documented cause of progressive CUDA out-of-memory, and on by default, which would
        # also train this arm on a different resolution distribution from the YOLO arm.
        "multi_scale": False,
        "output_dir": str(out_dir),
    }
    kwargs.update(settings["rfdetr"])

    outcome: dict = {"resumed": False}
    if settings["resume"]:
        # RF-DETR's resume support is not documented, so it is probed instead of assumed.
        if "resume" in inspect.signature(model.train).parameters:
            kwargs["resume"] = True
            outcome["resumed"] = True
            print("resuming: the installed rfdetr accepts a resume argument")
        else:
            raise SystemExit(
                "resume was requested but this rfdetr version exposes no resume argument.\n"
                "  A disconnect therefore costs this arm from the last mirrored checkpoint.\n"
                "  Re-run without --resume to start again, or restore the checkpoint and use\n"
                "  a version that supports it. The run is not silently restarted."
            )

    model.train(**kwargs)

    # Read back what actually took effect. A silently ignored learning rate produces numbers
    # that belong to a different configuration, which is worse than a crash.
    for attribute, requested in (("lr", requested_lr), ("num_classes", None)):
        try:
            resolved = getattr(model.model.__dict__["args"], attribute)
        except Exception as exc:  # noqa: BLE001
            print(f"could not read back {attribute}: {type(exc).__name__}: {exc}")
            continue
        outcome[f"resolved_{attribute}"] = resolved
        print(f"requested {attribute}={requested}  resolved {attribute}={resolved}")
        if attribute == "lr" and resolved is not None and abs(float(resolved) - requested) > 1e-12:
            print("WARNING: the learning rate was NOT applied. This run's numbers are suspect.")
        if attribute == "num_classes" and resolved is not None and int(resolved) != 5:
            print(f"WARNING: the model resolved {resolved} classes, but the dataset has 5.")

    for candidate in ("checkpoint_best_ema.pth", "checkpoint_best_total.pth", "last.ckpt"):
        path = out_dir / candidate
        if path.exists():
            outcome["weights"] = str(path)
            break
    if "weights" not in outcome:
        raise SystemExit(f"training finished but no checkpoint was found in {out_dir}")
    return outcome


# -------------------------------------------------------------------------------- main


def jsonable(settings: dict) -> dict:
    """The resolved settings with paths as strings, so they can be written to the run record."""
    return {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in settings.items()
    }


def effective_args(model) -> dict:
    """Read back the settings the trainer actually used.

    A resumed run ignores the settings it was launched with: Ultralytics reloads every training
    argument from the checkpoint's own saved args. Recording what was requested therefore documents
    the wrong run - an arm written into its config as fifty epochs trained to a hundred because its
    checkpoint predated the change, and the record said fifty. The trainer's resolved args are the
    only description of what happened.
    """
    try:
        args = model.trainer.args
    except Exception:  # noqa: BLE001 - a missing trainer means a non-standard return path
        return {"readable": False}
    interesting = ("epochs", "time", "imgsz", "batch", "optimizer", "lr0", "mosaic",
                   "close_mosaic", "patience", "freeze", "seed", "data")
    resolved = {}
    for key in interesting:
        value = getattr(args, key, None)
        if value is not None:
            resolved[key] = value
    resolved["readable"] = True
    return resolved


def main() -> None:
    settings, config, args = resolve_settings()
    prepared = Path(settings["prepared"])
    out_dir = Path(settings["out"])
    out_dir.mkdir(parents=True, exist_ok=True)

    meta, fingerprint = check_export(
        prepared, Path(settings["splits"]), settings["split_kind"], args.skip_staleness_check,
        args.allow_limited_export,
    )

    run = {
        "run": config.get("run", out_dir.name),
        "arm": config.get("arm"),
        "description": config.get("description"),
        "notes": config.get("notes"),
        "started_utc": utc_now(),
        "settings": jsonable(settings),
        "versions": versions(),
        "export": {
            "path": str(prepared),
            "counts": meta.get("counts"),
            "tiling": meta.get("tiling"),
            "export_fingerprint": meta.get("split_fingerprint"),
        },
        "split_fingerprint": fingerprint,
        "best_checkpoint_rule": BEST_CHECKPOINT_RULE[settings["model"]],
    }
    (out_dir / "run_config.json").write_text(json.dumps(run, indent=2), encoding="utf-8")

    print(json.dumps({"run": run["run"], "model": settings["model"],
                      "epochs": settings["epochs"], "settings": jsonable(settings)}, indent=2))
    print(f"export: {prepared}  ({describe_fingerprint(fingerprint)})")

    if args.dry_run:
        print("\ndry run: configuration resolved and export verified. No training was started.")
        (out_dir / "run_config.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        return

    mirror = None
    if settings["ckpt_mirror"]:
        mirror_dir = Path(settings["ckpt_mirror"])
        mirror_dir.mkdir(parents=True, exist_ok=True)
        mirror = CheckpointMirror(out_dir, mirror_dir)
        mirror.start()
        print(f"mirroring checkpoints to {mirror_dir} every {MIRROR_INTERVAL_SECONDS}s")

    started = time.time()
    try:
        outcome = train_yolo(prepared, out_dir, settings) if settings["model"] == "yolo26" \
            else train_rfdetr(prepared, out_dir, settings)
    finally:
        if mirror is not None:
            mirror.stop()

    run["finished_utc"] = utc_now()
    run["minutes"] = round((time.time() - started) / 60, 1)
    run["outcome"] = outcome
    (out_dir / "run_config.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    (out_dir / "weights_path.txt").write_text(str(outcome["weights"]), encoding="utf-8")
    print(json.dumps(outcome, indent=2))
    print(f"\nrun finished in {run['minutes']} minutes")
    print(f"weights: {outcome['weights']}")
    print("next: score it with src/predict.py, in both inference modes if it trained on tiles")


if __name__ == "__main__":
    main()
