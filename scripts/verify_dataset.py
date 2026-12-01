"""Independent checks on the generated manifests (run after prepare_dataset.py).

    .\\.venv\\Scripts\\python.exe scripts\\verify_dataset.py
    .\\.venv\\Scripts\\python.exe scripts\\verify_dataset.py --full   # decode every file

Checks: columns, no duplicate IDs, no speaker overlap, every audio file exists,
audio is 16 kHz mono with matching duration, text uses the allowed charset,
and a sample turns into a valid log-Mel spectrogram.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.transforms as T

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_utils import TARGET_SR, load_audio  # noqa: E402
from src.text_utils import ENGLISH_CHARS  # noqa: E402

FIELDS = ["utt_id", "audio_path", "duration", "text", "speaker_id"]
results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n       {detail}" if detail else ""))


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-dir", type=Path, default=PROJECT_ROOT / "data" / "manifests")
    ap.add_argument("--full", action="store_true", help="decode every file, not a sample")
    ap.add_argument("--sample", type=int, default=200)
    args = ap.parse_args()

    splits = {}
    for name in ("train", "val"):
        p = args.manifest_dir / f"{name}.csv"
        if not p.is_file():
            report(f"{name}.csv exists", False, str(p))
            sys.exit(1)
        fields, rows = read(p)
        report(f"{name}.csv columns + non-empty", fields == FIELDS and len(rows) > 0,
               f"{len(rows)} rows, {sum(float(r['duration']) for r in rows) / 3600:.2f} h")
        splits[name] = rows
    train, val = splits["train"], splits["val"]
    allrows = train + val

    ids = [r["utt_id"] for r in allrows]
    report("No duplicate utterance IDs", len(ids) == len(set(ids)))

    overlap = {r["speaker_id"] for r in train} & {r["speaker_id"] for r in val}
    report("No speaker in both train and val", not overlap,
           f"train speakers={len({r['speaker_id'] for r in train})}, "
           f"val speakers={len({r['speaker_id'] for r in val})}")

    missing = [r["audio_path"] for r in allrows if not Path(r["audio_path"]).is_file()]
    report("Every audio file exists", not missing,
           f"{len(missing)} missing" + (f", e.g. {missing[0]}" if missing else ""))

    bad_text = [r["utt_id"] for r in allrows
                if not r["text"] or set(r["text"]) - ENGLISH_CHARS
                or r["text"] != r["text"].strip() or "  " in r["text"]]
    report("Transcripts clean (a-z, ', single spaces)", not bad_text,
           f"{len(bad_text)} bad" if bad_text else
           f"charset: {''.join(sorted(set(''.join(r['text'] for r in allrows))))!r}")

    rows = allrows if args.full else random.Random(0).sample(
        allrows, min(args.sample, len(allrows)))
    bad_fmt, bad_dur = [], []
    for r in rows:
        info = sf.info(r["audio_path"])
        if info.samplerate != TARGET_SR or info.channels != 1:
            bad_fmt.append(r["utt_id"])
        if abs(info.frames / info.samplerate - float(r["duration"])) > 0.01:
            bad_dur.append(r["utt_id"])
    label = "all" if args.full else f"sample of {len(rows)}"
    report(f"Audio is 16 kHz mono ({label})", not bad_fmt, f"{len(bad_fmt)} wrong")
    report(f"Durations match manifest ({label})", not bad_dur, f"{len(bad_dur)} mismatched")

    mel = T.MelSpectrogram(sample_rate=TARGET_SR, n_fft=400, hop_length=160, n_mels=80)
    r = rows[0]
    wav = load_audio(r["audio_path"])
    feats = torch.log(mel(wav) + 1e-6)
    ok = feats.shape[0] == 80 and torch.isfinite(feats).all().item()
    report("Audio -> log-Mel features", ok,
           f"{r['utt_id']}: {wav.numel()} samples -> {tuple(feats.shape)} | \"{r['text'][:60]}\"")

    print("-" * 70)
    print(f"{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
