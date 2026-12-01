"""Audio loading and checks shared by data preparation, training and the app.

All audio is converted to TARGET_SR (16 kHz) mono float32 in [-1, 1].
soundfile (libsndfile) is used for decoding; torchaudio only for resampling.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

TARGET_SR = 16000
SILENCE_PEAK = 1e-4   # peak amplitude below this = effectively silent file


def load_audio(path, target_sr=TARGET_SR):
    """Load any soundfile-readable file as a 1-D 16 kHz mono float32 tensor."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # (frames, ch)
    wav = torch.from_numpy(data.mean(axis=1))                      # downmix to mono
    if sr != target_sr:
        wav = AF.resample(wav, sr, target_sr)
    return wav


def inspect_audio(path, target_sr=TARGET_SR):
    """Fully decode a file and report problems.

    Returns a dict with: ok, reason, sample_rate, channels, duration (seconds,
    after conversion to target_sr), needs_conversion, and `wav` (the converted
    16 kHz mono tensor, only when ok is True). Never raises on bad audio.
    """
    out = {"ok": False, "reason": "", "sample_rate": None, "channels": None,
           "duration": 0.0, "needs_conversion": False, "wav": None}
    path = Path(path)
    if not path.is_file():
        out["reason"] = "missing_audio"
        return out
    if path.stat().st_size == 0:
        out["reason"] = "empty_file"
        return out
    try:
        # Decoding the whole file (not just the header) catches truncated files.
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001 - libsndfile raises several types
        out["reason"] = f"unreadable ({type(e).__name__})"
        return out

    out["sample_rate"], out["channels"] = sr, data.shape[1]
    if data.shape[0] == 0:
        out["reason"] = "zero_samples"
        return out
    if not np.isfinite(data).all():
        out["reason"] = "nan_or_inf_samples"
        return out
    if np.abs(data).max() < SILENCE_PEAK:
        out["reason"] = "silent"
        return out

    out["needs_conversion"] = sr != target_sr or data.shape[1] != 1
    wav = torch.from_numpy(data.mean(axis=1))
    if sr != target_sr:
        wav = AF.resample(wav, sr, target_sr)
    out["wav"] = wav
    out["duration"] = wav.numel() / target_sr
    out["ok"] = True
    return out


def save_flac(path, wav, sr=TARGET_SR):
    """Save a 1-D float tensor as 16-bit FLAC (lossless, ~half the size of WAV)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = wav.clamp(-1.0, 1.0).numpy()
    sf.write(str(path), data, sr, subtype="PCM_16", format="FLAC")
