"""Get the dataset into the runtime quickly, by whichever route actually works.

Why this exists
---------------
The dataset lives in Google Drive and every training session needs it on local disk. Reading
it through the Drive **mount** is the worst case for a FUSE filesystem: thousands of small
files, each with its own round trip. Measured one file at a time on the development machine
that is **0.7 MB/s**, which turns 5.9 GB into two and a half hours, and parallelism does not
rescue it because the mount serialises what it can.

Two routes, and the fast one is the default:

``api``    Download through the Drive API over ordinary HTTPS, with a thread pool. This is a
           straightforward bulk transfer rather than a filesystem emulation, and it is
           typically an order of magnitude faster. Needs a one-off Google sign-in in Colab.
``mount``  Copy through the mounted Drive. No sign-in, but slow. Kept because it always works,
           and because a slow copy that finishes beats a fast one that cannot authenticate.

Both routes skip files already present with the matching size, so an interrupted transfer
resumes instead of starting again, and both report the measured rate as they go.

This script only ever reads from the dataset.

Usage::

    # in Colab, from a notebook cell. NOT from a subprocess: the one-off Google sign-in goes
    # through Colab's own authentication machinery, which belongs to the kernel.
    import sys; sys.path.insert(0, "src")
    import copy_dataset
    copy_dataset.run_api(dest="/content/dataset", workers=8)          # the dataset, fast
    copy_dataset.push_file("/content/prepared_tiled.zip")             # cache a build
    copy_dataset.pull_file("prepared_tiled.zip", dest="/content")     # reuse it next session

    # the CLI, for use outside a notebook or when no sign-in is needed
    python src/copy_dataset.py dataset --method api --dest /content/dataset
    python src/copy_dataset.py dataset --method mount \\
        --source /content/drive/MyDrive/seadronessee-odv2 --dest /content/dataset --workers 16
    python src/copy_dataset.py push --path /content/prepared_tiled.zip
    python src/copy_dataset.py pull --name prepared_tiled.zip --dest /content
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEFAULT_FOLDER_NAME = "seadronessee-odv2"
DEFAULT_ARCHIVE_FOLDER = "dronewatch-prepared"
# Only these are ever needed: the annotations, and the images the three splits are drawn from.
WANTED_PATHS = ("annotations", "images/train")
CHUNK = 8 * 1024 * 1024
WARN_RATE_MBPS = 5.0


def human(megabytes: float) -> str:
    return f"{megabytes:.0f} MB" if megabytes < 1024 else f"{megabytes / 1024:.2f} GB"


# ---------------------------------------------------------------------------- mount route


def collect_mount_jobs(source: Path) -> list[tuple[Path, Path]]:
    jobs: list[tuple[Path, Path]] = []
    for folder in WANTED_PATHS:
        directory = source / folder
        if not directory.is_dir():
            raise SystemExit(f"{directory} is not a directory; check --source")
        print(f"  listing {directory} ...", flush=True)
        for path in sorted(directory.glob("*")):
            if path.is_file():
                jobs.append((path, Path(folder) / path.name))
    return jobs


# ------------------------------------------------------------------------------ api route


def find_folder(service, name: str) -> str:
    folders = search_folders(service, name)
    if not folders:
        raise SystemExit(
            f"no Drive folder named '{name}' was found for this account.\n"
            "  Pass --folder-id explicitly, or use --method mount."
        )
    if len(folders) > 1:
        print(f"  {len(folders)} folders named '{name}'; using the first. "
              "Pass --folder-id to choose deliberately.")
    return folders[0]["id"]


def list_children(service, folder_id: str) -> list[dict]:
    files: list[dict] = []
    token = None
    while True:
        response = service.files().list(
            q=f"'{folder_id}' in parents and trashed = false",
            fields="nextPageToken, files(id,name,size,mimeType)",
            pageSize=1000,
            pageToken=token,
        ).execute()
        files.extend(response.get("files", []))
        token = response.get("nextPageToken")
        if not token:
            return files


def collect_api_jobs(service, folder_id: str) -> list[dict]:
    """Walk the two folders we need and return one job per file."""
    jobs: list[dict] = []
    root = list_children(service, folder_id)
    by_name = {entry["name"]: entry for entry in root}
    for wanted in WANTED_PATHS:
        head = wanted.split("/")[0]
        entry = by_name.get(head)
        if entry is None:
            raise SystemExit(f"'{head}' is not in the Drive folder; expected {WANTED_PATHS}")
        if "/" not in wanted:
            jobs.extend(
                {"id": child["id"], "name": child["name"], "size": int(child.get("size", 0)),
                 "relative": Path(head) / child["name"]}
                for child in list_children(service, entry["id"])
                if child["mimeType"] != "application/vnd.google-apps.folder"
            )
            continue
        tail = wanted.split("/", 1)[1]
        nested = {child["name"]: child for child in list_children(service, entry["id"])}
        if tail not in nested:
            raise SystemExit(f"'{wanted}' was not found inside the Drive folder")
        jobs.extend(
            {"id": child["id"], "name": child["name"], "size": int(child.get("size", 0)),
             "relative": Path(wanted) / child["name"]}
            for child in list_children(service, nested[tail]["id"])
            if child["mimeType"] != "application/vnd.google-apps.folder"
        )
    return jobs


def build_service():
    try:
        from google.colab import auth
        from googleapiclient.discovery import build
    except ImportError:
        raise SystemExit(
            "the Drive API route needs Colab's google-auth packages, which are not importable\n"
            "  here. Run it inside Colab, or use --method mount."
        )
    auth.authenticate_user()
    return build("drive", "v3", cache_discovery=False)


_local_service = threading.local()


def thread_service():
    """One Drive client per worker thread: httplib2 is not thread-safe."""
    if not hasattr(_local_service, "service"):
        from googleapiclient.discovery import build

        _local_service.service = build("drive", "v3", cache_discovery=False)
    return _local_service.service


def search_folders(service, name: str, parent_id: str | None = None) -> list[dict]:
    query = (
        f"name = '{name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    )
    if parent_id:
        query += f" and '{parent_id}' in parents"
    response = service.files().list(q=query, fields="files(id,name)", pageSize=50).execute()
    return response.get("files", [])


def ensure_folder(service, name: str) -> str:
    found = search_folders(service, name)
    if found:
        return found[0]["id"]
    created = service.files().create(
        body={"name": name, "mimeType": "application/vnd.google-apps.folder"},
        fields="id",
    ).execute()
    print(f"  created the Drive folder '{name}'")
    return created["id"]


def find_file(service, folder_id: str, name: str) -> dict | None:
    response = service.files().list(
        q=f"name = '{name}' and '{folder_id}' in parents and trashed = false",
        fields="files(id,name,size)",
        pageSize=10,
    ).execute()
    files = response.get("files", [])
    return files[0] if files else None


def push_file(path, folder_name: str = DEFAULT_ARCHIVE_FOLDER, remote_name: str | None = None):
    """Upload one file. Call from the notebook kernel, like ``run_api``.

    The archive exists so that a later session does not rebuild what this one already built.
    Moving it through the Drive mount would put a multi-gigabyte transfer back on the slow
    path, which is the whole thing this module exists to avoid.
    """
    from googleapiclient.http import MediaFileUpload

    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"{path} is not a file")
    name = remote_name or path.name
    service = build_service()
    folder_id = ensure_folder(service, folder_name)
    existing = find_file(service, folder_id, name)
    megabytes = path.stat().st_size / 1e6
    print(f"uploading {path.name} ({human(megabytes)}) to Drive:{folder_name}")
    media = MediaFileUpload(str(path), chunksize=CHUNK, resumable=True)
    if existing:
        request = service.files().update(fileId=existing["id"], media_body=media, fields="id,size")
    else:
        request = service.files().create(
            body={"name": name, "parents": [folder_id]}, media_body=media, fields="id,size"
        )
    started = time.time()
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            done = status.progress() * megabytes
            rate = status.progress() * megabytes / max(time.time() - started, 1e-6)
            print(f"  {status.progress() * 100:5.1f}%  {human(done)}  {rate:.1f} MB/s", flush=True)
    elapsed = (time.time() - started) / 60
    rate = megabytes / max(elapsed * 60, 1e-9)
    print(f"uploaded in {elapsed:.1f} minutes ({rate:.1f} MB/s)")
    print(f"remote id {response['id']}")
    return response


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parallel_download(file_id: str, target: Path, size: int, workers: int) -> bool:
    """Fetch one file over several ranged requests, writing into one preallocated file.

    A single Drive connection runs at about 4 MB/s whatever the file size, so a 2.5 GB archive
    costs ten minutes on one stream and about two on six. Range requests are what makes that
    possible, and also what makes it dangerous: a server that ignores the header answers 200 with
    the whole file, and writing that at an offset corrupts the result. The only dependable check
    is the digest Drive publishes, so the caller verifies it and falls back on any mismatch.
    """
    from googleapiclient.http import MediaIoBaseDownload

    chunk = size // workers
    ranges = []
    for index in range(workers):
        start = index * chunk
        end = size - 1 if index == workers - 1 else (index + 1) * chunk - 1
        ranges.append((start, end))

    with target.open("wb") as handle:
        handle.truncate(size)

    done_bytes = [0] * len(ranges)
    errors: list[str] = []

    def fetch(index: int, start: int, end: int) -> None:
        try:
            request = thread_service().files().get_media(fileId=file_id)
            request.headers["Range"] = f"bytes={start}-{end}"
            with target.open("r+b") as handle:
                handle.seek(start)
                downloader = MediaIoBaseDownload(handle, request, chunksize=CHUNK)
                finished = False
                while not finished:
                    status, finished = downloader.next_chunk()
                    if status:
                        done_bytes[index] = int(status.progress() * (end - start + 1))
        except Exception as exc:  # noqa: BLE001 - reported, the caller falls back
            errors.append(f"chunk {index}: {type(exc).__name__}: {exc}")

    started = time.time()
    threads = [threading.Thread(target=fetch, args=(index, start, end), daemon=True)
               for index, (start, end) in enumerate(ranges)]
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        time.sleep(5)
        moved = sum(done_bytes) / 1e6
        rate = moved / max(time.time() - started, 1e-6)
        print(f"  {moved:.0f} MB of {size / 1e6:.0f} MB, {rate:.1f} MB/s over "
              f"{workers} streams", flush=True)
    for thread in threads:
        thread.join()

    if errors:
        print("  ranged download failed: " + "; ".join(errors[:3]))
        return False
    return target.stat().st_size == size


def pull_file(name: str, dest, folder_name: str = DEFAULT_ARCHIVE_FOLDER,
              workers: int = 6) -> Path:
    """Download one file by name. Call from the notebook kernel."""
    from googleapiclient.http import MediaIoBaseDownload

    service = build_service()
    folders = search_folders(service, folder_name)
    if not folders:
        raise SystemExit(f"no Drive folder named '{folder_name}'; nothing to pull")
    entry = find_file(service, folders[0]["id"], name)
    if entry is None:
        raise SystemExit(f"'{name}' is not in Drive:{folder_name}")

    target = Path(dest) / name
    size = int(entry.get("size", 0))
    digest = entry.get("md5Checksum")
    if target.exists() and target.stat().st_size == size:
        print(f"{target} is already present and complete")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    megabytes = size / 1e6
    started = time.time()

    if workers > 1 and size > 16 * 1024 * 1024:
        print(f"downloading {name} ({human(megabytes)}) with {workers} ranged streams")
        if _parallel_download(entry["id"], target, size, workers):
            if digest and _md5(target) != digest:
                print("  digest mismatch after the parallel fetch; falling back to one stream")
            else:
                elapsed = (time.time() - started) / 60
                rate = megabytes / max(elapsed * 60, 1e-9)
                print(f"downloaded to {target} in {elapsed:.1f} minutes ({rate:.1f} MB/s)")
                return target

    # One stream: the safe path, and the fallback whenever the ranged attempt disappoints.
    print(f"downloading {name} ({human(megabytes)}) on one stream")
    partial = target.with_name(target.name + ".partial")
    request = service.files().get_media(fileId=entry["id"])
    started = time.time()
    with partial.open("wb") as handle:
        downloader = MediaIoBaseDownload(handle, request, chunksize=CHUNK)
        finished = False
        while not finished:
            status, finished = downloader.next_chunk()
            if status:
                done = status.progress() * megabytes
                rate = done / max(time.time() - started, 1e-6)
                print(f"  {status.progress() * 100:5.1f}%  {human(done)}  {rate:.1f} MB/s",
                      flush=True)
    os.replace(partial, target)
    if digest and _md5(target) != digest:
        raise SystemExit(f"{target} does not match the digest Drive reports for {name}")
    elapsed = (time.time() - started) / 60
    print(f"downloaded to {target} in {elapsed:.1f} minutes")
    return target


# -------------------------------------------------------------------------------- shared


class Transfer:
    """Shared progress, rate measurement and destination bookkeeping.

    The rate is judged once, after ``check_after`` seconds, and the verdict is recorded rather
    than raised. Raising from inside a worker thread would be swallowed by the future, and the
    transfer would appear to stop for no reason - which is a worse failure than being slow.
    """

    def __init__(self, dest: Path, total_bytes: int, jobs: int, check_after: int,
                 max_minutes: float, route: str = "api", workers: int = 8) -> None:
        self.dest = dest
        self.total_bytes = total_bytes
        self.jobs = jobs
        self.check_after = check_after
        self.max_minutes = max_minutes
        self.route = route
        self.workers = workers
        self.done_bytes = 0
        self.done = 0
        self.skipped = 0
        self.errors: list[str] = []
        self.stop_reason: str | None = None
        self.started = time.time()
        self._checked = False
        self._lock = threading.Lock()

    def record(self, size: int, skipped: bool = False) -> None:
        with self._lock:
            self.done += 1
            if skipped:
                self.skipped += 1
            else:
                self.done_bytes += size
            self._report_locked()

    def record_error(self, message: str) -> None:
        with self._lock:
            self.errors.append(message)

    def _report_locked(self) -> None:
        elapsed = time.time() - self.started
        if not self._checked and elapsed >= self.check_after and self.done_bytes > 0:
            self._checked = True
            rate = self.done_bytes / 1e6 / elapsed
            projected = (self.total_bytes - self.done_bytes) / 1e6 / max(rate, 1e-6) / 60
            print(f"\n  measured {rate:.1f} MB/s")
            print(f"  {human(self.done_bytes / 1e6)} of {human(self.total_bytes / 1e6)} done, "
                  f"{self.done}/{self.jobs} files")
            print(f"  remaining: about {projected:.0f} minutes")
            if projected > self.max_minutes > 0:
                self.stop_reason = (
                    f"STOPPING as requested at --max-minutes {self.max_minutes:g}: the "
                    f"projection is {projected:.0f} minutes at {rate:.1f} MB/s.\n"
                    "  If you would rather it finished slowly than not at all, re-run with\n"
                    "  --max-minutes 0. Otherwise use the fast route: --method api, which\n"
                    "  downloads over HTTPS instead of through the Drive mount."
                )
            elif rate < WARN_RATE_MBPS:
                # Only blame the mount when the mount is what is being used. This message used
                # to fire on the API route too, telling the user to switch to the route they
                # were already on.
                if self.route == "mount":
                    print(f"  WARNING: {rate:.1f} MB/s. The Drive mount serialises small files;")
                    print("  the API route is typically faster: --method api.")
                else:
                    per_file = self.workers / max(rate, 1e-6) * 0.7
                    print(f"  NOTE: {rate:.1f} MB/s across {self.workers} workers. This transfer")
                    print("  is latency-bound, not bandwidth-bound: 8,933 files of about 700 KB")
                    print("  each, so throughput is roughly workers divided by round-trip time.")
                    print(f"  More workers is the lever - doubling them should roughly double")
                    print(f"  the rate. Interrupt this cell and raise the worker count; files")
                    print(f"  already here are skipped, so a re-run continues rather than restarts.")
                print("  It carries on regardless.")
            print(flush=True)
        if self.done % 250 == 0 or self.done == self.jobs:
            elapsed = time.time() - self.started
            print(f"  {self.done}/{self.jobs} files, {human(self.done_bytes / 1e6)} copied"
                  f"{f', {self.skipped} already present' if self.skipped else ''}, "
                  f"{elapsed / 60:.1f} min", flush=True)


def _is_transient(exc: Exception) -> bool:
    """Whether a failed request is worth retrying rather than reporting."""
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "resp", None)
        status = getattr(response, "status", None)
    if isinstance(status, int):
        # 403 is what Drive returns for a rate limit as well as for a real permission problem;
        # retrying it costs little and the alternative is a failed file.
        return status in (403, 408, 429, 500, 502, 503, 504)
    text = str(exc).lower()
    return any(word in text for word in ("timeout", "timed out", "connection", "reset",
                                         "temporarily", "rate limit", "quota"))


def _retrying(call, attempts: int = 4, base_delay: float = 1.5):
    """Run a request, retrying the failures that are worth retrying.

    Eight thousand requests will occasionally hit a rate limit or a dropped connection. Without
    this, each of those becomes a failed file and the whole transfer ends with a non-zero exit
    over a handful of retryable misses.
    """
    for attempt in range(attempts):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - re-raised when it is not transient
            if attempt == attempts - 1 or not _is_transient(exc):
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise RuntimeError("unreachable")


def transfer(jobs, work, dest: Path, total: int, workers: int, check_after: int,
             max_minutes: float, route: str = "api") -> Transfer:
    """Run the workers, stop early only if a stop was asked for, and report."""
    state = Transfer(dest, total, len(jobs), check_after, max_minutes, route, workers)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(work, state, job) for job in jobs]
        for _future in as_completed(futures):
            if state.stop_reason:
                break
    finally:
        pool.shutdown(wait=state.stop_reason is None, cancel_futures=True)
    if state.stop_reason:
        raise SystemExit(state.stop_reason)
    report(state)
    return state


def report(state: Transfer) -> None:
    elapsed = time.time() - state.started
    print(f"\ncopied {human(state.done_bytes / 1e6)} in {elapsed / 60:.1f} minutes "
          f"({state.done_bytes / 1e6 / max(elapsed, 1e-6):.1f} MB/s)")
    if state.skipped:
        print(f"{state.skipped} files were already present and were not transferred again")
    if state.errors:
        print(f"{len(state.errors)} files failed:")
        for message in state.errors[:10]:
            print(f"  - {message}")
        raise SystemExit(1)
    print(f"dataset ready at {state.dest}")
    print("per-epoch reading now happens from local disk, not from the network")


def copy_mount_file(state: Transfer, job: dict) -> None:
    source, target = job["source"], job["target"]
    try:
        if target.exists() and target.stat().st_size == source.stat().st_size:
            state.record(0, skipped=True)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        shutil.copy2(source, partial)
        os.replace(partial, target)
        state.record(source.stat().st_size)
    except Exception as exc:  # noqa: BLE001 - one unreadable file is not fatal
        state.record_error(f"{target.name}: {type(exc).__name__}: {exc}")
        state.record(0)


def download_api_file(state: Transfer, job: dict) -> None:
    from googleapiclient.http import MediaIoBaseDownload

    target = Path(state.dest) / job["relative"]
    try:
        if target.exists() and target.stat().st_size == job["size"]:
            state.record(0, skipped=True)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")

        def fetch():
            service = thread_service()
            request = service.files().get_media(fileId=job["id"])
            with partial.open("wb") as handle:
                downloader = MediaIoBaseDownload(handle, request, chunksize=CHUNK)
                finished = False
                while not finished:
                    _status, finished = downloader.next_chunk()

        _retrying(fetch)
        os.replace(partial, target)
        state.record(job["size"])
    except Exception as exc:  # noqa: BLE001 - report and keep going
        state.record_error(f"{job['relative']}: {type(exc).__name__}: {exc}")
        state.record(0)


def run_mount(source, dest, workers: int = 16, check_after: int = 90,
              max_minutes: float = 0.0) -> Transfer:
    source, dest = Path(source), Path(dest)
    print(f"route: mount ({source})")
    pairs = collect_mount_jobs(source)
    jobs = [{"source": src, "target": dest / relative} for src, relative in pairs]
    total = sum(job["source"].stat().st_size for job in jobs)
    print(f"{len(jobs)} files, {human(total / 1e6)} in total")
    return transfer(jobs, copy_mount_file, dest, total, workers, check_after,
                    max_minutes, route="mount")


def run_api(dest, folder_id=None, folder_name: str = DEFAULT_FOLDER_NAME, workers: int = 8,
            check_after: int = 90, max_minutes: float = 0.0, limit: int = 0) -> Transfer:
    """Download the dataset through the Drive API.

    **Call this from the notebook kernel, not from a subprocess.** The one-off Google sign-in
    goes through Colab's own authentication machinery, which belongs to the kernel; run it in a
    child process and it fails without printing anything useful, which is exactly how this went
    wrong the first time.
    """
    service = build_service()
    folder_id = folder_id or find_folder(service, folder_name)
    print(f"route: Drive API (folder id {folder_id})")
    jobs = collect_api_jobs(service, folder_id)
    if limit:
        jobs = jobs[:limit]
    total = sum(job["size"] for job in jobs)
    print(f"{len(jobs)} files, {human(total / 1e6)} in total, from Drive")
    return transfer(jobs, download_api_file, Path(dest), total, workers, check_after,
                    max_minutes, route="api")


def delete_file(name: str, folder_name: str = DEFAULT_ARCHIVE_FOLDER) -> None:
    """Remove one file from the archive folder, so a cache does not become permanent clutter."""
    service = build_service()
    folders = search_folders(service, folder_name)
    if not folders:
        raise SystemExit(f"no Drive folder named '{folder_name}'")
    entry = find_file(service, folders[0]["id"], name)
    if entry is None:
        raise SystemExit(f"'{name}' is not in Drive:{folder_name}, so there is nothing to delete")
    service.files().delete(fileId=entry["id"]).execute()
    print(f"deleted {name} from Drive:{folder_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    dataset = sub.add_parser("dataset", help="bring the dataset into the runtime")
    dataset.add_argument("--method", default="api", choices=["api", "mount"])
    dataset.add_argument("--source", help="mount path, for --method mount")
    dataset.add_argument("--dest", required=True)
    dataset.add_argument("--folder-id", help="Drive folder id; found by name when omitted")
    dataset.add_argument("--folder-name", default=DEFAULT_FOLDER_NAME)
    dataset.add_argument("--workers", type=int, default=24,
                         help="parallel requests; the transfer is latency-bound, so this is "
                              "the lever that actually moves the rate")
    dataset.add_argument("--check-after", type=int, default=90,
                         help="seconds before the rate is judged")
    dataset.add_argument("--max-minutes", type=float, default=0.0,
                         help="stop if the copy projects beyond this; 0 never stops")
    dataset.add_argument("--limit", type=int, default=0, help="first N files, for a quick check")

    push = sub.add_parser("push", help="upload one file to the archive folder")
    push.add_argument("--path", required=True)
    push.add_argument("--folder", default=DEFAULT_ARCHIVE_FOLDER)
    push.add_argument("--name", help="remote name; defaults to the local file name")

    pull = sub.add_parser("pull", help="download one file from the archive folder")
    pull.add_argument("--name", required=True)
    pull.add_argument("--dest", required=True)
    pull.add_argument("--folder", default=DEFAULT_ARCHIVE_FOLDER)

    erase = sub.add_parser("delete", help="remove one file from the archive folder")
    erase.add_argument("--name", required=True)
    erase.add_argument("--folder", default=DEFAULT_ARCHIVE_FOLDER)

    args = parser.parse_args()
    if args.command == "push":
        push_file(args.path, args.folder, args.name)
        return
    if args.command == "pull":
        pull_file(args.name, args.dest, args.folder)
        return
    if args.command == "delete":
        delete_file(args.name, args.folder)
        return

    Path(args.dest).mkdir(parents=True, exist_ok=True)
    if args.method == "mount":
        if not args.source:
            raise SystemExit("--method mount needs --source, the mounted dataset directory")
        run_mount(args.source, args.dest, args.workers, args.check_after, args.max_minutes)
    else:
        run_api(args.dest, args.folder_id, args.folder_name, args.workers, args.check_after,
                args.max_minutes, args.limit)


if __name__ == "__main__":
    main()

