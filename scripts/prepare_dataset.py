"""Clean LibriSpeech-format data and write train/validation manifests.

For every utterance it:
  * matches audio <-> transcript (reports audio without text and text without audio)
  * fully decodes the audio (reports unreadable / empty / silent / NaN files)
  * converts to 16 kHz mono - ONLY files that are not already 16 kHz mono are
    re-written (to --processed-dir); correct files are referenced in place,
    so no audio is duplicated (low disk usage, works on read-only Kaggle input)
  * normalizes the transcript (lowercase a-z, apostrophe, space)
  * drops clips outside --min-dur / --max-dur
and writes:
  <manifest-dir>/train.csv, val.csv     utt_id, audio_path, duration, text, speaker_id
  <manifest-dir>/rejected.csv           every dropped item with its reason
  <manifest-dir>/summary.json           counts and hours

Laptop (dev-clean, split by speaker into train/val):
    .\\.venv\\Scripts\\python.exe scripts\\prepare_dataset.py

Kaggle (train on train-clean-100, validate on dev-clean):
    python scripts/prepare_dataset.py --root /kaggle/input/<dataset> \\
        --subsets train-clean-100 --val-subset dev-clean \\
        --processed-dir /kaggle/working/processed --manifest-dir /kaggle/working/manifests
"""

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_utils import TARGET_SR, inspect_audio, save_flac  # noqa: E402
from src.text_utils import normalize_text  # noqa: E402

MANIFEST_FIELDS = ["utt_id", "audio_path", "duration", "text", "speaker_id"]


# --------------------------------------------------------------------------
# Locating data
# --------------------------------------------------------------------------
def find_subset_dir(root, subset, max_depth=4):
    """Find <subset> folder under root (handles root/, root/LibriSpeech/, and
    nested Kaggle dataset layouts)."""
    root = Path(root)
    for cand in (root / subset, root / "LibriSpeech" / subset):
        if cand.is_dir():
            return cand
    frontier = [root]
    for _ in range(max_depth):
        nxt = []
        for d in frontier:
            for child in (c for c in d.iterdir() if c.is_dir()):
                if child.name == subset:
                    return child
                nxt.append(child)
        frontier = nxt
    raise FileNotFoundError(f"Subset folder '{subset}' not found under {root}")


def read_speaker_genders(subset_dir):
    """Parse LibriSpeech SPEAKERS.TXT (if present) -> {speaker_id: 'M'/'F'}."""
    for p in (subset_dir.parent / "SPEAKERS.TXT", subset_dir / "SPEAKERS.TXT"):
        if p.is_file():
            genders = {}
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith(";"):
                    continue
                parts = [x.strip() for x in line.split("|")]
                if len(parts) >= 2 and parts[0].isdigit():
                    genders[parts[0]] = parts[1]
            return genders
    return {}


def collect_items(subset_dir):
    """Pair transcripts with audio.

    Returns (items, problems). items: dicts with utt_id, audio, raw_text, speaker_id.
    problems: dicts for transcript lines without audio and audio without transcript.
    """
    items, problems = [], []
    seen_audio = set()
    for trans in sorted(subset_dir.rglob("*.trans.txt")):
        for line_no, line in enumerate(
                trans.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not line.strip():
                continue
            utt_id, _, text = line.strip().partition(" ")
            audio = trans.parent / f"{utt_id}.flac"
            if not audio.is_file():
                problems.append({"utt_id": utt_id, "audio_path": str(audio),
                                 "reason": "missing_audio",
                                 "detail": f"{trans.name}:{line_no}"})
                continue
            seen_audio.add(audio.resolve())
            items.append({"utt_id": utt_id, "audio": audio, "raw_text": text,
                          "speaker_id": utt_id.split("-")[0]})
    for audio in sorted(subset_dir.rglob("*.flac")):
        if audio.resolve() not in seen_audio:
            problems.append({"utt_id": audio.stem, "audio_path": str(audio),
                             "reason": "missing_transcript", "detail": ""})
    return items, problems


# --------------------------------------------------------------------------
# Per-utterance processing
# --------------------------------------------------------------------------
def process_item(item, subset_dir, processed_dir, min_dur, max_dur):
    """Return (record, None) if accepted, else (None, rejection)."""
    def reject(reason, detail=""):
        return None, {"utt_id": item["utt_id"], "audio_path": str(item["audio"]),
                      "reason": reason, "detail": detail}

    text, removed = normalize_text(item["raw_text"])
    if not text:
        return reject("empty_transcript", repr(item["raw_text"][:50]))

    info = inspect_audio(item["audio"])
    if not info["ok"]:
        return reject(info["reason"])
    dur = info["duration"]
    if dur < min_dur:
        return reject("too_short", f"{dur:.2f}s")
    if dur > max_dur:
        return reject("too_long", f"{dur:.2f}s")

    audio_path = item["audio"]
    if info["needs_conversion"]:
        rel = item["audio"].relative_to(subset_dir.parent)
        audio_path = processed_dir / rel.with_suffix(".flac")
        if not audio_path.is_file():
            save_flac(audio_path, info["wav"], TARGET_SR)

    return {"utt_id": item["utt_id"], "audio_path": audio_path.resolve().as_posix(),
            "duration": round(dur, 3), "text": text, "speaker_id": item["speaker_id"],
            "_converted": info["needs_conversion"],
            "_src": f"{info['sample_rate']}Hz/{info['channels']}ch",
            "_removed": "".join(sorted(removed))}, None


def process_subset(subset_dir, args, max_dur=None):
    items, rejected = collect_items(subset_dir)
    records = []
    max_dur = args.max_dur if max_dur is None else max_dur
    worker = lambda it: process_item(it, subset_dir, args.processed_dir,  # noqa: E731
                                     args.min_dur, max_dur)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rec, rej in tqdm(pool.map(worker, items), total=len(items),
                             desc=f"Checking {subset_dir.name}", unit=" utt"):
            (records if rec else rejected).append(rec or rej)
    return records, rejected


# --------------------------------------------------------------------------
# Splitting and output
# --------------------------------------------------------------------------
def split_by_speaker(records, val_fraction, seed, genders):
    """No speaker appears in both splits. Validation speakers are drawn
    separately per gender (when known) to keep the split balanced."""
    by_group = defaultdict(list)
    for spk in sorted({r["speaker_id"] for r in records}):
        by_group[genders.get(spk, "?")].append(spk)
    rng = random.Random(seed)
    val_spk = set()
    for group in sorted(by_group):
        spks = by_group[group]
        rng.shuffle(spks)
        val_spk.update(spks[:max(1, math.ceil(len(spks) * val_fraction))])
    train = [r for r in records if r["speaker_id"] not in val_spk]
    val = [r for r in records if r["speaker_id"] in val_spk]
    return train, val


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def stats(rows):
    secs = sum(r["duration"] for r in rows)
    return {"utterances": len(rows), "hours": round(secs / 3600, 3),
            "speakers": len({r["speaker_id"] for r in rows}),
            "min_dur": min((r["duration"] for r in rows), default=0),
            "max_dur": max((r["duration"] for r in rows), default=0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT / "data" / "raw",
                    help="folder that contains the LibriSpeech subset folder(s)")
    ap.add_argument("--subsets", nargs="+", default=["dev-clean"],
                    help="subset(s) used for training (and for val if --val-subset is not set)")
    ap.add_argument("--val-subset", default=None,
                    help="separate subset for validation; otherwise split --subsets by speaker")
    ap.add_argument("--val-fraction", type=float, default=0.1,
                    help="fraction of speakers held out for validation (default 0.1)")
    ap.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    ap.add_argument("--manifest-dir", type=Path, default=PROJECT_ROOT / "data" / "manifests")
    ap.add_argument("--min-dur", type=float, default=0.5)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--val-max-dur", type=float, default=None,
                    help="max duration for --val-subset (default: same as --max-dur); "
                         "set high (e.g. 40) to validate on the complete subset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    genders, train_pool, rejected = {}, [], []
    for subset in args.subsets:
        d = find_subset_dir(args.root, subset)
        print(f"Found {subset}: {d}")
        genders.update(read_speaker_genders(d))
        recs, rej = process_subset(d, args)
        train_pool += recs
        rejected += rej

    if args.val_subset:
        d = find_subset_dir(args.root, args.val_subset)
        print(f"Found {args.val_subset} (validation): {d}")
        val, rej = process_subset(d, args, max_dur=args.val_max_dur)
        rejected += rej
        train = train_pool
        overlap = {r["speaker_id"] for r in train} & {r["speaker_id"] for r in val}
        if overlap:
            print(f"WARNING: {len(overlap)} speakers in both train and val")
    else:
        train, val = split_by_speaker(train_pool, args.val_fraction, args.seed, genders)

    if not train or not val:
        sys.exit("ERROR: train or validation set is empty - check paths and filters.")

    train.sort(key=lambda r: r["utt_id"])
    val.sort(key=lambda r: r["utt_id"])
    md = args.manifest_dir
    write_csv(md / "train.csv", train, MANIFEST_FIELDS)
    write_csv(md / "val.csv", val, MANIFEST_FIELDS)
    write_csv(md / "rejected.csv", rejected,
              ["utt_id", "audio_path", "reason", "detail"])

    accepted = train + val
    removed_chars = Counter(c for r in accepted for c in r["_removed"])
    summary = {
        "subsets": args.subsets, "val_subset": args.val_subset,
        "target_sample_rate": TARGET_SR,
        "duration_filter_sec": [args.min_dur, args.max_dur],
        "train": stats(train), "val": stats(val),
        "rejected": dict(Counter(r["reason"] for r in rejected)),
        "source_formats": dict(Counter(r["_src"] for r in accepted)),
        "converted_files": sum(r["_converted"] for r in accepted),
        "chars_removed_from_text": dict(removed_chars),
        "charset": "".join(sorted({c for r in accepted for c in r["text"]})),
    }
    (md / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + json.dumps(summary, indent=2))
    print(f"\nManifests written to {md.resolve()}")


if __name__ == "__main__":
    main()
