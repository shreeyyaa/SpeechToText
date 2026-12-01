"""Tests for the redesigned UI helpers (app/backend.py, app/components.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("gradio")
ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "app" / "components.py").is_file():      # the Kaggle code zip has no app/
    pytest.skip("app/ not present", allow_module_level=True)
sys.path.insert(0, str(ROOT / "app"))

import backend  # noqa: E402
import components as ui  # noqa: E402


def test_audio_details_and_waveform(tmp_path):
    p = tmp_path / "s.flac"
    t = np.arange(44100 * 2) / 44100
    sf.write(p, np.stack([np.sin(2 * np.pi * 300 * t) * np.linspace(0, 1, t.size)] * 2, 1), 44100)
    info = backend.audio_details(str(p), bars=50)
    assert info["format"] == "FLAC" and info["channels"] == 2 and info["sample_rate"] == 44100
    assert abs(info["duration"] - 2.0) < 1e-3 and len(info["peaks"]) == 50
    assert max(info["peaks"]) == 1.0 and info["peaks"][0] < info["peaks"][-1]   # rising envelope
    html = ui.details_panel(info)
    assert "44.1 kHz → 16 kHz" in html and "Stereo → mono" in html and "00:02" in html
    assert ui.waveform(info).count("<i ") == 50
    assert backend.audio_details(None) is None
    bad = tmp_path / "x.mp3"
    bad.write_bytes(b"junk" * 50)
    assert "error" in backend.audio_details(str(bad)) and "alert" in ui.details_panel(backend.audio_details(str(bad)))


def test_transcript_card_states_escape_html():
    assert "tcard empty" in ui.transcript_card("empty")
    assert "eq" in ui.transcript_card("loading") and "skel" in ui.transcript_card("loading")
    done = ui.transcript_card("done", "<script>x</script> hi", 5.0, "English", "Own model")
    assert "&lt;script&gt;" in done and "<script>" not in done and "00:00 – 00:05" in done
    nr = ui.transcript_card("notready", message="No trained checkpoint found")
    assert "Model not trained yet" in nr and "No trained checkpoint found" in nr
    assert "No speech was recognized" in ui.transcript_card("nospeech", duration=3.0)
    assert "tcard error" in ui.transcript_card("error", message="bad file")


def test_stats_and_txt_export():
    s = backend.text_stats("hello big world")
    assert s["words"] == 3 and s["chars"] == 15
    assert "1.25 s" in ui.stats_panel(s, 4.0, 1.25)
    path = backend.write_txt("hello world", "my clip?.wav")
    assert path.endswith(".txt") and "my_clip_" in Path(path).name
    assert Path(path).read_text(encoding="utf-8") == "hello world\n"
    assert backend.write_txt("") is None


def test_header_and_model_card_reflect_model_state():
    nr = backend.ModelNotReady()
    assert "Model not trained yet" in ui.header(nr) and "placeholder" in ui.mode_pill(nr)
    assert "not trained yet" in ui.model_card(nr)

    class Live:
        is_ready, short_name = True, "Model live"
        name, details = "Own model - best_model.pt", "3.37 M params · epoch 7 · val WER 21.0%"
    assert "Model live" in ui.header(Live()) and "live" in ui.mode_pill(Live())
    assert "val WER 21.0%" in ui.model_card(Live())
    assert ui.fmt_time(75) == "01:15" and ui.fmt_size(2048) == "2.0 KB"
