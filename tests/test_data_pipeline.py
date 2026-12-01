"""Tests for the data pipeline using a tiny fake LibriSpeech folder.

Real LibriSpeech has (almost) no broken files, so these tests plant the
problems on purpose and check that each one is caught.

    .\\.venv\\Scripts\\python.exe -m pytest tests -q
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_utils import inspect_audio, load_audio  # noqa: E402
from src.text_utils import normalize_text  # noqa: E402


def tone(seconds, sr, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    return np.stack([x] * channels, axis=1) if channels > 1 else x


def make_fake_librispeech(root):
    """root/LibriSpeech/dev-clean/<spk>/<chapter>/... with planted problems."""
    lines = {}
    for spk in ("100", "200", "300", "400"):
        d = root / "LibriSpeech" / "dev-clean" / spk / "1"
        d.mkdir(parents=True)
        for i in range(3):
            utt = f"{spk}-1-{i:04d}"
            sf.write(d / f"{utt}.flac", tone(1.5, 16000), 16000)
            lines.setdefault(d, []).append(f"{utt} HELLO WORLD NUMBER {i}")
    d1 = root / "LibriSpeech" / "dev-clean" / "100" / "1"
    # 44.1 kHz stereo -> must be converted
    sf.write(d1 / "100-1-0100.flac", tone(2.0, 44100, channels=2), 44100)
    lines[d1].append(f"100-1-0100 IT{chr(0x2019)}S A WELL-KNOWN TEST")  # curly apostrophe
    # corrupt file (random bytes)
    (d1 / "100-1-0101.flac").write_bytes(b"not really flac" * 50)
    lines[d1].append("100-1-0101 CORRUPT")
    # audio without transcript
    sf.write(d1 / "100-1-0102.flac", tone(1.0, 16000), 16000)
    # transcript without audio
    lines[d1].append("100-1-0103 NO AUDIO HERE")
    # silent file
    sf.write(d1 / "100-1-0104.flac", np.zeros(16000, np.float32), 16000)
    lines[d1].append("100-1-0104 SILENCE")
    # too long (25 s)
    sf.write(d1 / "100-1-0105.flac", tone(25, 16000), 16000)
    lines[d1].append("100-1-0105 VERY LONG")
    # transcript that becomes empty after cleaning
    sf.write(d1 / "100-1-0106.flac", tone(1.0, 16000), 16000)
    lines[d1].append("100-1-0106 ...")
    for d, ls in lines.items():
        (d / f"{d.parent.name}-{d.name}.trans.txt").write_text("\n".join(ls) + "\n", encoding="utf-8")


def test_normalize_text():
    assert normalize_text(f"IT{chr(0x2019)}S A WELL-KNOWN  TEST.")[0] == "it's a well known test"
    assert normalize_text("...")[0] == ""


def test_inspect_and_load(tmp_path):
    p = tmp_path / "s.wav"
    sf.write(p, tone(1.0, 8000, channels=2), 8000)
    info = inspect_audio(p)
    assert info["ok"] and info["needs_conversion"]
    assert abs(info["duration"] - 1.0) < 1e-3
    assert load_audio(p).shape == (16000,)
    assert inspect_audio(tmp_path / "nope.wav")["reason"] == "missing_audio"


def test_prepare_dataset_end_to_end(tmp_path):
    make_fake_librispeech(tmp_path / "raw")
    md, proc = tmp_path / "manifests", tmp_path / "processed"
    cmd = [sys.executable, str(ROOT / "scripts" / "prepare_dataset.py"),
           "--root", str(tmp_path / "raw"), "--processed-dir", str(proc),
           "--manifest-dir", str(md), "--val-fraction", "0.25"]
    subprocess.run(cmd, check=True, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")

    summary = json.loads((md / "summary.json").read_text())
    assert summary["rejected"] == {
        "missing_audio": 1, "missing_transcript": 1, "silent": 1,
        "too_long": 1, "empty_transcript": 1,
        "unreadable (LibsndfileError)": 1,
    }
    assert summary["converted_files"] == 1

    rows = []
    for name in ("train", "val"):
        with open(md / f"{name}.csv", encoding="utf-8") as f:
            rows += [dict(r, split=name) for r in csv.DictReader(f)]
    assert len(rows) == 13                      # 12 normal + 1 converted
    spk = {s: {r["speaker_id"] for r in rows if r["split"] == s} for s in ("train", "val")}
    assert spk["train"].isdisjoint(spk["val"]) and spk["val"]

    conv = next(r for r in rows if r["utt_id"] == "100-1-0100")
    assert conv["text"] == "it's a well known test"
    assert Path(conv["audio_path"]).is_relative_to(proc.resolve())
    info = sf.info(conv["audio_path"])
    assert (info.samplerate, info.channels) == (16000, 1)

    # Re-running the verifier on these manifests must pass.
    v = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_dataset.py"),
                        "--manifest-dir", str(md), "--full"],
                       capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
    assert v.returncode == 0, v.stdout


def test_val_max_dur_keeps_long_validation_clips(tmp_path):
    """--val-max-dur lets the validation subset keep clips longer than --max-dur."""
    import shutil
    make_fake_librispeech(tmp_path / "raw")
    ls = tmp_path / "raw" / "LibriSpeech"
    shutil.copytree(ls / "dev-clean", ls / "test-clean")    # second subset as validation
    md = tmp_path / "manifests"
    base = [sys.executable, str(ROOT / "scripts" / "prepare_dataset.py"),
            "--root", str(tmp_path / "raw"), "--subsets", "dev-clean",
            "--val-subset", "test-clean", "--processed-dir", str(tmp_path / "proc"),
            "--manifest-dir", str(md)]
    for extra, expect_long in (([], False), (["--val-max-dur", "40"], True)):
        subprocess.run(base + extra, check=True, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
        with open(md / "val.csv", encoding="utf-8") as f:
            ids = {r["utt_id"] for r in csv.DictReader(f)}
        with open(md / "train.csv", encoding="utf-8") as f:
            train_ids = {r["utt_id"] for r in csv.DictReader(f)}
        assert ("100-1-0105" in ids) == expect_long          # the 25 s clip
        assert "100-1-0105" not in train_ids                 # training limit unchanged
