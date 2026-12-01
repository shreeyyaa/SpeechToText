"""Tests for the Gradio app (app/app.py + app/backend.py).

No placeholder text exists any more: the app either runs our own model or says
"Model not trained yet". Model tests use a checkpoint of our own architecture with
random weights (no pretrained model) - its output is meaningless text, but it is
the real inference path, so the app's output must equal the model's output.
Skipped where gradio / app/ are not present (e.g. the Kaggle training notebook).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

gr = pytest.importorskip("gradio")

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "app" / "app.py").is_file():          # the Kaggle code zip has no app/
    pytest.skip("app/ not present", allow_module_level=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import app as webapp  # noqa: E402
import backend  # noqa: E402
from src.audio_utils import load_audio  # noqa: E402
from src.features import normalize_waveform  # noqa: E402
from src.model import build_model  # noqa: E402


def speechlike(seconds, sr, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    return np.stack([x] * channels, axis=1) if channels > 1 else x


def save_random_checkpoint(path, seed=0):
    torch.manual_seed(seed)
    model, tok = build_model(ROOT / "configs" / "model_small.yaml")
    model.save(path, vocab=tok.id_to_char[1:], epoch=3, step=1234, wer=0.42, cer=0.15)
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("audio")
    sf.write(d / "a.wav", speechlike(2.0, 16000), 16000)
    sf.write(d / "b.flac", speechlike(1.5, 44100, channels=2), 44100)
    sf.write(d / "c.mp3", speechlike(2.0, 22050), 22050, format="MP3")
    sf.write(d / "silent.wav", np.zeros(16000, np.float32), 16000)
    sf.write(d / "long.wav", speechlike(backend.MAX_SECONDS + 1, 8000), 8000)
    (d / "broken.mp3").write_bytes(b"not audio" * 100)
    (d / "notes.txt").write_text("hello")
    return d


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    ckpt = save_random_checkpoint(tmp_path_factory.mktemp("ckpt") / "best_model.pt")
    return backend.ModelTranscriber(ckpt)


def direct_transcript(model, path):
    """What our model outputs for a file, computed without the app."""
    wav = normalize_waveform(load_audio(path)).unsqueeze(0)
    return model.model.transcribe(wav, model.tokenizer)[0]


# ---- real inference -----------------------------------------------------------
@pytest.mark.parametrize("name, dur", [("a.wav", 2.0), ("b.flac", 1.5), ("c.mp3", 2.0)])
def test_app_output_is_the_models_output(clips, model, name, dur):
    text, status = backend.process_audio(str(clips / name), model)
    assert status.startswith("✅") and f"{dur:.1f} s audio" in status
    assert text == direct_transcript(model, clips / name)        # no fake / altered text
    assert "placeholder" not in text.lower()
    assert set(text) <= set(model.tokenizer.id_to_char[1:])


def test_resampling_and_downmix_reported(clips, model):
    _, status = backend.process_audio(str(clips / "b.flac"), model)
    assert "44.1 kHz → 16 kHz" in status and "stereo → mono" in status


def test_model_metadata(model):
    assert model.is_ready and "3.37 M params" in model.details
    assert "epoch 3" in model.details and "val WER 42.0%" in model.details


@pytest.mark.parametrize("path, msg", [
    (None, "upload an audio file or record"),
    ("notes.txt", "Unsupported file type"),
    ("silent.wav", "silent"),
    ("broken.mp3", "could not be decoded"),
    ("long.wav", "limit is"),
])
def test_bad_inputs_give_friendly_messages(clips, model, path, msg):
    p = str(clips / path) if path else None
    text, status = backend.process_audio(p, model)
    assert text == "" and status.startswith("⚠️") and msg in status


def test_model_errors_do_not_crash(clips):
    class Broken:
        is_ready = True

        def transcribe(self, wav):
            raise RuntimeError("boom")
    text, status = backend.process_audio(str(clips / "a.wav"), Broken())
    assert text == "" and "Transcription failed" in status


# ---- not trained yet ------------------------------------------------------------
def test_not_ready_produces_no_text(clips):
    text, status = backend.process_audio(str(clips / "a.wav"), backend.ModelNotReady())
    assert text == "" and status.startswith(backend.NOT_READY_PREFIX)
    assert "best_model.pt" in status


def test_registry_hot_loads_and_reloads_checkpoint(tmp_path, clips, monkeypatch):
    path = tmp_path / "checkpoints" / "best_model.pt"
    monkeypatch.setattr(backend, "DEFAULT_CHECKPOINT", path)
    monkeypatch.delenv("STT_CHECKPOINT", raising=False)
    reg = backend.ModelRegistry()
    assert not reg.get().is_ready                                # nothing trained yet
    path.parent.mkdir()
    save_random_checkpoint(path, seed=0)
    m1 = reg.get()
    assert m1.is_ready and reg.get() is m1                       # loaded once, then cached
    out1 = backend.process_audio(str(clips / "a.wav"), m1)[0]
    save_random_checkpoint(path, seed=1)                         # newer checkpoint replaces it
    import os
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10**9))
    m2 = reg.get()
    assert m2 is not m1 and m2.is_ready
    assert backend.process_audio(str(clips / "a.wav"), m2)[0] == direct_transcript(m2, clips / "a.wav")
    assert out1 == direct_transcript(m1, clips / "a.wav")


def test_invalid_checkpoints_are_rejected_clearly(tmp_path, monkeypatch):
    monkeypatch.delenv("STT_CHECKPOINT", raising=False)
    last = tmp_path / "last.pt"
    torch.save({"model": {}, "optimizer": {}}, last)             # training state, not best_model
    m = backend.ModelRegistry(str(last)).get()
    assert not m.is_ready and "could not be loaded" in m.reason and "last.pt" in m.reason
    bad_vocab = tmp_path / "v.pt"
    save_random_checkpoint(bad_vocab)
    ck = torch.load(bad_vocab, weights_only=True)
    ck["vocab"] = list("abc")
    torch.save(ck, bad_vocab)
    m = backend.ModelRegistry(str(bad_vocab)).get()
    assert not m.is_ready and "vocabulary" in m.reason
    with pytest.raises(FileNotFoundError):
        backend.make_transcriber(str(tmp_path / "nope.pt"))
    assert "not found" in backend.ModelRegistry(str(tmp_path / "nope.pt")).get().reason


# ---- through the running Gradio server -------------------------------------------
def _serve(models):
    demo = webapp.build_ui(models)
    demo.launch(prevent_thread_lock=True, server_port=None, quiet=True,
                theme=webapp.THEME, css=webapp.CSS)
    return demo


def test_ui_end_to_end_real_model(clips, model):
    from gradio_client import Client, handle_file
    demo = _serve(backend.FixedModel(model))
    try:
        client = Client(demo.local_url, verbose=False)
        for name in ("a.wav", "b.flac", "c.mp3"):
            text, status = client.predict(handle_file(str(clips / name)), api_name="/transcribe")
            assert status.startswith("✅"), (name, status)
            assert text == direct_transcript(model, clips / name), name
    finally:
        demo.close()


def test_ui_end_to_end_not_trained(clips):
    from gradio_client import Client, handle_file
    demo = _serve(backend.FixedModel(backend.ModelNotReady()))
    try:
        client = Client(demo.local_url, verbose=False)
        text, status = client.predict(handle_file(str(clips / "a.wav")), api_name="/transcribe")
        assert text == "" and status.startswith(backend.NOT_READY_PREFIX)
    finally:
        demo.close()
