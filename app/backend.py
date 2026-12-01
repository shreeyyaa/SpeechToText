"""Model loading, inference and audio handling for the web UI (no Gradio code here).

There is no placeholder or fake transcription: text comes only from our own
trained CNN + BiGRU + CTC checkpoint (best_model.pt written by src/train.py).
Until that file exists the app reports "Model not trained yet".

The app only *uses* src/ (audio loading, model, tokenizer); the model
architecture, training code and configs are not changed.
"""

import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_utils import TARGET_SR, inspect_audio  # noqa: E402

ALLOWED_EXTENSIONS = {".wav", ".flac", ".mp3"}
MAX_SECONDS = 120.0                       # longer clips are rejected (memory / response time)
LANGUAGES = [("English", "en")]           # the model is trained on English LibriSpeech
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "best_model.pt"   # where the Kaggle result goes


# ---------------------------------------------------------------------------
# Model states
# ---------------------------------------------------------------------------
class ModelNotReady:
    """No usable checkpoint yet. Never produces text."""

    is_ready = False
    short_name = "Model not trained yet"

    def __init__(self, reason=None):
        self.reason = reason or (f"No trained checkpoint found at "
                                 f"{_rel(DEFAULT_CHECKPOINT)}. Train the model on Kaggle and "
                                 f"place best_model.pt there.")
        self.name = "Model not trained yet"
        self.details = self.reason

    def transcribe(self, wav):
        raise RuntimeError("model not trained yet")


class ModelTranscriber:
    """Our own trained model, loaded from a best_model.pt checkpoint."""

    is_ready = True
    short_name = "Model live"

    def __init__(self, checkpoint, device="cpu"):
        import torch
        from src.features import normalize_waveform
        from src.model import ModelConfig, SpeechRecognizer
        from src.tokenizer import CharTokenizer

        self.torch, self.normalize = torch, normalize_waveform
        self.device = torch.device(device)
        self.path = Path(checkpoint)
        ckpt = torch.load(self.path, map_location=self.device, weights_only=True)
        if "state_dict" not in ckpt or "config" not in ckpt:
            raise ValueError("not a best_model.pt checkpoint (expected 'config' and "
                             "'state_dict'; use best_model.pt, not last.pt)")
        self.model = SpeechRecognizer(ModelConfig(**ckpt["config"]))
        self.model.load_state_dict(ckpt["state_dict"])          # strict: architecture must match
        self.model.to(self.device).eval()
        self.tokenizer = CharTokenizer.load(ROOT / self.model.cfg.vocab_path)
        if "vocab" in ckpt and list(ckpt["vocab"]) != self.tokenizer.id_to_char[1:]:
            raise ValueError("checkpoint vocabulary does not match configs/vocab_en.json")
        if self.tokenizer.vocab_size != self.model.cfg.vocab_size:
            raise ValueError("model output size does not match the tokenizer")
        self.epoch, self.wer, self.cer = ckpt.get("epoch"), ckpt.get("wer"), ckpt.get("cer")
        params = self.model.num_parameters() / 1e6
        meta = [f"{params:.2f} M params"]
        if self.epoch is not None:
            meta.append(f"epoch {self.epoch}")
        if self.wer is not None:
            meta.append(f"val WER {self.wer:.1%}")
        self.name = f"Own model - {self.path.name}"
        self.details = " · ".join(meta)
        self._lock = threading.Lock()
        # Warm-up: the first forward pass initialises CPU kernels (can take seconds);
        # do it at load time so the user's first request is fast. Output is discarded.
        with torch.inference_mode():
            self.model(torch.zeros(1, TARGET_SR, device=self.device))

    def transcribe(self, wav):
        """16 kHz mono float tensor -> text. Same preprocessing as training:
        normalize_waveform, then the model's own log-Mel features (eval mode)."""
        with self._lock, self.torch.inference_mode():
            x = self.normalize(wav).unsqueeze(0).to(self.device)
            return self.model.transcribe(x, self.tokenizer)[0]


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


class ModelRegistry:
    """Finds and (re)loads the checkpoint on demand.

    Uses --checkpoint / STT_CHECKPOINT, else checkpoints/best_model.pt. The file is
    checked on every request, so a checkpoint copied in while the app runs is picked
    up, and a replaced (newer) checkpoint is reloaded.
    """

    def __init__(self, checkpoint=None, device="cpu"):
        explicit = checkpoint or os.environ.get("STT_CHECKPOINT")
        self.path = Path(explicit) if explicit else DEFAULT_CHECKPOINT
        self.device = device
        self._model, self._stamp = None, None
        self._lock = threading.Lock()

    def get(self):
        if not self.path.is_file():
            self._model = None
            return ModelNotReady(None if self.path == DEFAULT_CHECKPOINT else
                                 f"Checkpoint not found: {self.path}")
        st = self.path.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        with self._lock:
            if self._model is None or stamp != self._stamp:
                try:
                    self._model = ModelTranscriber(self.path, self.device)
                    self._stamp = stamp
                except Exception as e:                  # corrupt / incompatible file
                    self._model, self._stamp = None, None
                    return ModelNotReady(f"Checkpoint {_rel(self.path)} could not be loaded: "
                                         f"{type(e).__name__}: {e}")
            return self._model


class FixedModel:
    """Registry stand-in that always returns one transcriber (tests, scripts)."""

    def __init__(self, transcriber):
        self.transcriber = transcriber

    def get(self):
        return self.transcriber


def make_transcriber(checkpoint=None, device="cpu"):
    """Load a specific checkpoint now (raises if it does not exist or is invalid);
    with no path: the default checkpoint if present, else ModelNotReady."""
    checkpoint = checkpoint or os.environ.get("STT_CHECKPOINT")
    if not checkpoint:
        return ModelRegistry(device=device).get()
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return ModelTranscriber(path, device)


# ---------------------------------------------------------------------------
# Transcription request (UI independent)
# ---------------------------------------------------------------------------
NOT_READY_PREFIX = "⚠️ Model not trained yet"


def process_audio(path, transcriber):
    """Audio file path -> (transcript, status markdown). Never raises.
    The transcript is always the model's real output (possibly empty)."""
    if not path:
        return "", "⚠️ Please upload an audio file or record from the microphone first."
    ext = Path(path).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return "", (f"⚠️ Unsupported file type `{ext or 'none'}`. "
                    f"Please use WAV, FLAC or MP3.")
    if not getattr(transcriber, "is_ready", True):
        return "", f"{NOT_READY_PREFIX}. {transcriber.reason}"
    t0 = time.perf_counter()
    info = inspect_audio(path)            # decode, downmix, resample to 16 kHz, check
    if not info["ok"]:
        reason = {"silent": "the recording is silent",
                  "empty_file": "the file is empty",
                  "zero_samples": "the file contains no audio",
                  "missing_audio": "the file could not be found"}.get(
            info["reason"], "the file could not be decoded")
        return "", f"⚠️ Could not transcribe: {reason}."
    if info["duration"] > MAX_SECONDS:
        return "", (f"⚠️ Audio is {info['duration']:.0f} s long; the limit is "
                    f"{MAX_SECONDS:.0f} s. Please use a shorter clip.")
    try:
        text = transcriber.transcribe(info["wav"])
    except Exception as e:                # keep the UI alive on model errors
        return "", f"❌ Transcription failed: {type(e).__name__}: {e}"
    dt = time.perf_counter() - t0
    note = " · no speech recognized" if not text else ""
    status = (f"✅ **Done** · {info['duration']:.1f} s audio · "
              f"{info['sample_rate'] / 1000:g} kHz"
              f"{' → 16 kHz' if info['sample_rate'] != TARGET_SR else ''}"
              f"{' · stereo → mono' if (info['channels'] or 1) > 1 else ''} · "
              f"processed in {dt:.2f} s{note}")
    return text, status


# ---------------------------------------------------------------------------
# File information + waveform (shown as soon as audio is added)
# ---------------------------------------------------------------------------
def audio_details(path, bars=72):
    """Metadata + waveform peaks for the details panel. None when there is no file;
    {'error': ...} when the file cannot be read."""
    if not path:
        return None
    p = Path(path)
    try:
        meta = sf.info(str(p))
        data, _ = sf.read(str(p), dtype="float32", always_2d=True)
    except Exception:
        return {"error": "This file could not be read as audio.", "name": p.name}
    mono = data.mean(axis=1)
    peaks = []
    if mono.size:
        for chunk in np.array_split(np.abs(mono), bars):
            peaks.append(float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0)
        top = max(peaks) or 1.0
        peaks = [p_ / top for p_ in peaks]
    return {"name": p.name, "format": (meta.format or p.suffix.lstrip(".")).upper(),
            "duration": meta.frames / meta.samplerate if meta.samplerate else 0.0,
            "sample_rate": meta.samplerate, "channels": meta.channels,
            "size": p.stat().st_size, "peaks": peaks}


def text_stats(text):
    words = len(text.split())
    return {"words": words, "chars": len(text),
            "read_seconds": round(words / 3.3)}          # ~200 words per minute


def write_txt(text, source_name=None):
    """Save the transcript to a .txt file for the download button."""
    if not text:
        return None
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(source_name).stem)[:40] if source_name else ""
    folder = Path(tempfile.gettempdir()) / "speechtotext_app"
    folder.mkdir(exist_ok=True)
    out = folder / f"transcript_{stem or 'audio'}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    out.write_text(text + "\n", encoding="utf-8")
    return str(out)
