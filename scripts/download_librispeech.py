"""Download and extract one LibriSpeech subset (with resume + MD5 check).

Laptop (initial testing, ~338 MB download, ~350 MB on disk afterwards):
    .\\.venv\\Scripts\\python.exe scripts\\download_librispeech.py --subset dev-clean

Kaggle (large subsets belong there, not on the laptop):
    python scripts/download_librispeech.py --subset train-clean-100 --dest /kaggle/temp/raw --allow-large

Steps: download to <dest>/<subset>.tar.gz.part (resumable) -> verify MD5 ->
extract only LibriSpeech/... safely -> delete the archive (unless --keep-archive).
"""

import argparse
import hashlib
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from tqdm import tqdm

# Mirrors in order of preference. openslr.elda.org (EU) was the reachable one
# during setup; the others are tried as fallbacks.
MIRRORS = [
    "https://openslr.elda.org/resources/12",
    "https://www.openslr.org/resources/12",
    "https://us.openslr.org/resources/12",
]

# From https://openslr.elda.org/resources/12/md5sum.txt
MD5 = {
    "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
    "dev-other": "c8d0bcc9cca99d4f8b62fcc847357931",
    "test-clean": "32fa31d27d2e1cad72775fee3f4849a9",
    "test-other": "fb5a50374b501bb3bac4815ee91d3135",
    "train-clean-100": "2a93770f6d5c6c964bc36631d331a522",
    "train-clean-360": "c0e676e450a7ff2f54aeade5171606fa",
    "train-other-500": "d1a0fd59409feb2c614ce4d30c387708",
}
SMALL_SUBSETS = {"dev-clean", "dev-other", "test-clean", "test-other"}  # < 400 MB each

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f, tqdm(total=path.stat().st_size, unit="B",
                                     unit_scale=True, desc="MD5 check") as bar:
        while block := f.read(chunk):
            h.update(block)
            bar.update(len(block))
    return h.hexdigest()


STALL_SECONDS = 60          # a connection that delivers less than
STALL_MIN_BYTES = 1 << 20   # 1 MB in 60 s is dropped and resumed (HTTP Range)


class Stalled(Exception):
    pass


def download(url, part_path, timeout=30):
    """Download url into part_path, resuming from its current size.

    Never discards downloaded bytes: if the server does not honour the Range
    request, this raises (the caller tries the next mirror) instead of restarting.
    A connection that is open but (almost) not delivering raises Stalled."""
    done = part_path.stat().st_size if part_path.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "speech-dataset-downloader"})
    if done:
        req.add_header("Range", f"bytes={done}-")
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 416 and done:           # nothing left to fetch; MD5 check decides
            return
        raise
    with resp:
        if done:
            cr = resp.headers.get("Content-Range", "")
            if resp.status != 206 or not cr.startswith(f"bytes {done}-"):
                raise RuntimeError(f"server did not resume at byte {done} "
                                   f"(status {resp.status}, Content-Range {cr!r}); "
                                   "partial file kept")
        total = done + int(resp.headers.get("Content-Length", 0))
        with open(part_path, "ab" if done else "wb") as f, \
                tqdm(total=total, initial=done, unit="B", unit_scale=True,
                     desc="Download", mininterval=5) as bar:
            win_start, win_bytes = time.monotonic(), 0
            # read1 returns whatever has arrived (read(n) would wait for all n bytes,
            # so a trickling connection could hang it indefinitely)
            while block := resp.read1(1 << 16):
                f.write(block)
                bar.update(len(block))
                win_bytes += len(block)
                if time.monotonic() - win_start >= STALL_SECONDS:
                    if win_bytes < STALL_MIN_BYTES:
                        raise Stalled(f"only {win_bytes / 1e3:.0f} kB in "
                                      f"{STALL_SECONDS} s - reconnecting")
                    win_start, win_bytes = time.monotonic(), 0
        if total and part_path.stat().st_size < total:
            raise ConnectionError(f"connection closed at {part_path.stat().st_size} "
                                  f"of {total} bytes")


def fetch_archive(subset, dest, retries=3, rounds=3):
    archive = dest / f"{subset}.tar.gz"
    if archive.exists():
        print(f"Archive already present: {archive}")
        return archive
    part = dest / f"{subset}.tar.gz.part"
    last_err = None
    for _ in range(rounds):              # the partial file is shared by all mirrors
        for base in MIRRORS:
            url = f"{base}/{subset}.tar.gz"
            failures = 0                 # only failures WITHOUT progress count
            while failures < retries:
                before = part.stat().st_size if part.exists() else 0
                try:
                    print(f"Downloading {url} (resuming at {before / 1e6:.1f} MB)",
                          flush=True)
                    download(url, part)
                    part.rename(archive)
                    return archive
                except Exception as e:  # noqa: BLE001 - network errors vary a lot
                    last_err = e
                    after = part.stat().st_size if part.exists() else 0
                    failures = 0 if after > before else failures + 1
                    print(f"  interrupted: {type(e).__name__}: {e} "
                          f"(now {after / 1e6:.1f} MB, retrying)", flush=True)
                    time.sleep(2 * (failures + 1))
    raise RuntimeError(f"All mirrors failed for {subset} (partial file kept: {part}): "
                       f"{last_err}")


def extract(archive, dest, subset):
    """Stream-extract only LibriSpeech/* members, with path-safety filter."""
    prefix = "LibriSpeech/"
    count = 0
    with tarfile.open(archive, "r|gz") as tar:
        for member in tqdm(tar, desc="Extract", unit=" files"):
            if not member.name.startswith(prefix):
                continue
            # filter="data" blocks absolute paths, '..', links outside dest, devices.
            tar.extract(member, dest, filter="data")
            count += 1
    subset_dir = dest / "LibriSpeech" / subset
    if not subset_dir.is_dir():
        raise RuntimeError(f"Expected folder not found after extraction: {subset_dir}")
    return subset_dir, count


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="dev-clean", choices=sorted(MD5))
    ap.add_argument("--dest", type=Path, default=PROJECT_ROOT / "data" / "raw")
    ap.add_argument("--keep-archive", action="store_true",
                    help="keep the .tar.gz after extraction (default: delete to save disk)")
    ap.add_argument("--allow-large", action="store_true",
                    help="required for training subsets (6+ GB); meant for Kaggle")
    args = ap.parse_args()

    if args.subset not in SMALL_SUBSETS and not args.allow_large:
        sys.exit(f"'{args.subset}' is a large training subset. Download it on Kaggle "
                 f"with --allow-large, not on the laptop.")

    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / "LibriSpeech" / f".{args.subset}.complete"
    if marker.exists():
        print(f"{args.subset} already downloaded and extracted: {marker.parent / args.subset}")
        return

    free_gb = shutil.disk_usage(dest).free / 1e9
    print(f"Free disk at {dest}: {free_gb:.1f} GB")

    archive = fetch_archive(args.subset, dest)
    digest = md5sum(archive)
    if digest != MD5[args.subset]:
        archive.unlink()
        sys.exit(f"MD5 mismatch ({digest} != {MD5[args.subset]}). Corrupt archive "
                 f"deleted - run the script again to re-download.")
    print("MD5 OK")

    subset_dir, n = extract(archive, dest, args.subset)
    n_flac = sum(1 for _ in subset_dir.rglob("*.flac"))
    n_trans = sum(1 for _ in subset_dir.rglob("*.trans.txt"))
    print(f"Extracted {n} entries -> {subset_dir}")
    print(f"  {n_flac} .flac files, {n_trans} transcript files")

    if not args.keep_archive:
        archive.unlink()
        print(f"Deleted archive {archive.name} to save disk space")
    marker.write_text(f"md5={digest}\nflac={n_flac}\ntranscripts={n_trans}\n")
    print("Done.")


if __name__ == "__main__":
    main()
