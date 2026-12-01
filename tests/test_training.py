"""Tests for metrics and the training pipeline (tiny model, synthetic data)."""

import csv
import math
import random
import sys
from pathlib import Path

import jiwer
import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import ErrorRateMeter, cer, edit_distance, wer  # noqa: E402
from src.model import SpeechRecognizer  # noqa: E402
from src.train import (EarlyStopper, load_config, lr_lambda,  # noqa: E402
                       param_groups, train)


# ---- metrics -------------------------------------------------------------
@pytest.mark.parametrize("ref, hyp, d", [
    ("", "", 0), ("abc", "abc", 0), ("abc", "", 3), ("", "ab", 2),
    ("kitten", "sitting", 3), ("flaw", "lawn", 2),
    (["the", "cat"], ["the", "bat", "sat"], 2),
])
def test_edit_distance(ref, hyp, d):
    assert edit_distance(ref, hyp) == d
    assert edit_distance(hyp, ref) == d


def test_wer_cer_match_jiwer():
    rng = random.Random(0)
    words = "the a cat sat on mat hello world speech model".split()
    refs = [" ".join(rng.choices(words, k=rng.randint(1, 12))) for _ in range(200)]
    hyps = []
    for r in refs:                                  # random corruptions
        w = r.split()
        for _ in range(rng.randint(0, 3)):
            op = rng.random()
            if op < 0.33 and w:
                w.pop(rng.randrange(len(w)))
            elif op < 0.66:
                w.insert(rng.randint(0, len(w)), rng.choice(words))
            elif w:
                w[rng.randrange(len(w))] = rng.choice(words)
        hyps.append(" ".join(w) or "x")
    assert math.isclose(wer(refs, hyps), jiwer.wer(refs, hyps), rel_tol=1e-9)
    assert math.isclose(cer(refs, hyps), jiwer.cer(refs, hyps), rel_tol=1e-9)


def test_meter_counts():
    m = ErrorRateMeter()
    m.update(["hello world", "ok"], ["hello word", "ok"])
    assert m.wer == 1 / 3 and m.exact == 1 and m.utterances == 2
    assert m.cer == 1 / 13


# ---- schedule / optimizer / early stopping / config ---------------------
def test_lr_schedule():
    f = lr_lambda(warmup_steps=10, total_steps=110, min_ratio=0.1)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.55)             # halfway through cosine
    assert f(110) == pytest.approx(0.1) and f(500) == pytest.approx(0.1)
    vals = [f(s) for s in range(10, 111)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))   # monotone decay


def test_param_groups_no_decay_on_bias_and_norm():
    m = SpeechRecognizer(tiny_model_cfg_obj())
    decay, no_decay = param_groups(m, 0.01)
    names = {id(p): n for n, p in m.named_parameters()}
    assert all(p.dim() >= 2 for p in decay["params"])
    assert any("norm" in names[id(p)] for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(m.parameters()))


def test_early_stopper():
    s = EarlyStopper(patience=2, min_delta=0.01)
    assert s.step(0.5) and not s.should_stop
    assert not s.step(0.495) and not s.should_stop     # below min_delta
    assert s.step(0.40)
    assert not s.step(0.41) and not s.step(0.40)
    assert s.should_stop


def test_config_unknown_key():
    with pytest.raises(ValueError, match="unknown config key"):
        load_config(overrides={"training": {"learning_rate": 1}})


# ---- end-to-end training on synthetic data ------------------------------
def tiny_model_cfg_obj():
    from src.model import ModelConfig
    return ModelConfig(conv_channels=4, proj_dim=32, rnn_hidden=32, rnn_layers=2)


@pytest.fixture(scope="module")
def tiny_setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    (d / "model.yaml").write_text(
        "model:\n  conv_channels: 4\n  proj_dim: 32\n  rnn_hidden: 32\n  rnn_layers: 2\n"
        f"  vocab_path: {(ROOT / 'configs' / 'vocab_en.json').as_posix()}\n")
    rng = np.random.default_rng(0)
    words = ["yes", "no", "up", "down", "left", "right"]
    for split, n in (("train", 12), ("val", 4)):
        rows = []
        for i in range(n):
            dur = 0.6 + 0.1 * (i % 5)
            t = np.arange(int(dur * 16000)) / 16000
            wav = 0.3 * np.sin(2 * np.pi * (200 + 50 * (i % 6)) * t) + 0.01 * rng.standard_normal(t.size)
            p = d / f"{split}{i}.flac"
            sf.write(p, wav.astype(np.float32), 16000)
            rows.append({"utt_id": f"{split}{i}", "audio_path": p.as_posix(), "duration": dur,
                         "text": words[i % 6], "speaker_id": "1"})
        with open(d / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return d


def cfg_for(setup, out, **training):
    base = {"output_dir": str(out), "epochs": 2, "warmup_steps": 2, "log_every": 1,
            "checkpoint_every_minutes": 1000, "amp": False, "seed": 0, "val_examples": 2}
    base.update(training)
    return load_config(overrides={
        "model_config": str(setup / "model.yaml"),
        "data": {"train_manifest": str(setup / "train.csv"),
                 "val_manifest": str(setup / "val.csv"),
                 "max_batch_seconds": 3.0, "max_batch_size": 4, "num_workers": 0},
        "training": base})


def test_training_end_to_end(tiny_setup, tmp_path):
    s = train(cfg_for(tiny_setup, tmp_path / "run"), device="cpu")
    out = tmp_path / "run"
    assert s["status"] == "finished" and s["epochs_done"] == 2
    for f in ("last.pt", "best_model.pt", "history.csv", "train.log",
              "summary.json", "config.yaml"):
        assert (out / f).is_file(), f
    hist = list(csv.DictReader(open(out / "history.csv", encoding="utf-8")))
    assert len(hist) == 2
    for r in hist:
        assert float(r["train_loss"]) > 0 and float(r["val_loss"]) > 0
        assert 0 <= float(r["cer"]) and 0 <= float(r["wer"])
    best = torch.load(out / "best_model.pt", weights_only=True)
    assert best["vocab"][0] == " " and math.isclose(best["wer"], s["best_wer"])
    m = SpeechRecognizer.load(out / "best_model.pt")       # loadable for inference
    assert m.num_parameters() < 100_000


def test_exact_resume_mid_epoch(tiny_setup, tmp_path):
    """Stopping mid-epoch and resuming must give exactly the same model as
    training straight through. (Stops at step 3 of a 4-batch epoch; step 4 would be
    an epoch boundary and miss the DataLoader-RNG bug this test once let through.)"""
    a = train(cfg_for(tiny_setup, tmp_path / "a"), device="cpu")
    b1 = train(cfg_for(tiny_setup, tmp_path / "b", max_steps=3), device="cpu")
    assert b1["status"].startswith("stopped") and b1["steps"] == 3
    ck = torch.load(tmp_path / "b" / "last.pt", weights_only=False)
    assert 0 < ck["state"]["batch_in_epoch"] < a["steps"] // a["epochs_done"]   # truly mid-epoch
    b2 = train(cfg_for(tiny_setup, tmp_path / "b"), device="cpu")   # auto-resume
    assert b2["status"] == "finished" and b2["steps"] == a["steps"]
    wa = torch.load(tmp_path / "a" / "last.pt", weights_only=False)["model"]
    wb = torch.load(tmp_path / "b" / "last.pt", weights_only=False)["model"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k
    assert [h["wer"] for h in a["history"]] == [h["wer"] for h in b2["history"]]


def test_resume_rejects_different_model(tiny_setup, tmp_path):
    train(cfg_for(tiny_setup, tmp_path / "r", epochs=1), device="cpu")
    other = tiny_setup / "model2.yaml"
    other.write_text((tiny_setup / "model.yaml").read_text().replace("rnn_layers: 2",
                                                                      "rnn_layers: 3"))
    cfg = cfg_for(tiny_setup, tmp_path / "r")
    cfg["model_config"] = str(other)
    with pytest.raises(ValueError, match="different model config"):
        train(cfg, device="cpu")


def test_early_stopping_triggers(tiny_setup, tmp_path):
    # lr = 0 -> weights never change -> WER never improves after epoch 1
    s = train(cfg_for(tiny_setup, tmp_path / "es", epochs=10, lr=0.0,
                      early_stopping_patience=2), device="cpu")
    assert s["status"].startswith("early stopped") and s["epochs_done"] == 3


def test_warns_when_warmup_longer_than_run(tiny_setup, tmp_path):
    """The Kaggle smoke run (66 steps, warmup 1000) never left warmup; this must be logged."""
    train(cfg_for(tiny_setup, tmp_path / "w", epochs=1, warmup_steps=1000), device="cpu")
    assert "never reaches its peak" in (tmp_path / "w" / "train.log").read_text(encoding="utf-8")
    train(cfg_for(tiny_setup, tmp_path / "ok", epochs=1), device="cpu")
    assert "never reaches" not in (tmp_path / "ok" / "train.log").read_text(encoding="utf-8")


def test_scheduler_steps_only_after_real_optimizer_steps(tiny_setup, tmp_path, monkeypatch):
    """With fp16 AMP, GradScaler skips optimizer.step() when gradients overflow (typically
    the first steps). The LR scheduler must not step then - otherwise PyTorch warns
    "Detected call of lr_scheduler.step() before optimizer.step()" and the schedule drifts."""
    import warnings

    class OverflowingScaler:                  # behaves like GradScaler hitting inf grads
        def __init__(self, *a, skip_first=2, **k):
            self.scale_, self.left = 65536.0, skip_first

        def scale(self, loss):
            return loss

        def unscale_(self, opt):
            pass

        def step(self, opt):
            if self.left:
                self.left -= 1
                self.overflow = True             # real GradScaler: optimizer.step() skipped
            else:
                self.overflow = False
                opt.step()

        def update(self):
            if self.overflow:
                self.scale_ /= 2

        def get_scale(self):
            return self.scale_

        def state_dict(self):
            return {"scale": self.scale_, "left": self.left}

        def load_state_dict(self, d):
            self.scale_, self.left = d["scale"], d["left"]

    monkeypatch.setattr(torch.amp, "GradScaler", OverflowingScaler)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s = train(cfg_for(tiny_setup, tmp_path / "amp", epochs=1), device="cpu")
    assert not [w for w in caught if "lr_scheduler.step()" in str(w.message)]
    ck = torch.load(tmp_path / "amp" / "last.pt", weights_only=False)
    assert ck["scheduler"]["last_epoch"] == s["steps"] - 2    # skipped updates not scheduled


def test_select_hours_random_subset_over_all_speakers():
    from src.train import select_hours
    rng = random.Random(1)
    # 40 speakers x 50 clips, grouped by speaker like a LibriSpeech manifest
    spk = [s for s in range(40) for _ in range(50)]
    dur = [rng.uniform(2, 16) for _ in spk]
    total_h = sum(dur) / 3600
    idx = select_hours(dur, total_h / 2, seed=0)
    got = sum(dur[i] for i in idx) / 3600
    assert total_h / 2 <= got <= total_h / 2 + 16 / 3600            # stops right after the target
    assert idx == sorted(set(idx))                                    # manifest order, no repeats
    assert len({spk[i] for i in idx}) == 40                          # not just the first speakers
    assert idx == select_hours(dur, total_h / 2, seed=0)             # same every session
    assert idx != select_hours(dur, total_h / 2, seed=1)
    assert len(select_hours(dur, total_h * 2, seed=0)) == len(dur)   # more than all -> all


def test_train_hours_subset_keeps_full_validation(tiny_setup, tmp_path):
    from src.model import build_model
    from src.train import build_datasets
    cfg = cfg_for(tiny_setup, tmp_path / "x")
    _, tok = build_model(tiny_setup / "model.yaml")
    full_train, full_val = build_datasets(cfg, tok)
    cfg["data"]["train_hours"] = 0.0015                               # ~5.4 s of the ~9.6 s
    sub_train, sub_val = build_datasets(cfg, tok)
    assert 0 < len(sub_train) < len(full_train)
    assert set(sub_train.utt_ids) <= set(full_train.utt_ids)
    assert sub_val.utt_ids == full_val.utt_ids                       # validation untouched
    for i, u in enumerate(sub_train.utt_ids):                          # rows stay aligned
        j = full_train.utt_ids.index(u)
        assert (sub_train.paths[i], sub_train.texts[i], sub_train.durations[i]) == \
               (full_train.paths[j], full_train.texts[j], full_train.durations[j])


def test_exact_resume_with_train_hours_subset(tiny_setup, tmp_path):
    """The subset is rebuilt in every session; resume must still be exact."""
    a = train(cfg_for(tiny_setup, tmp_path / "a"), device="cpu")    # all data, for comparison
    sub = {"train_hours": 0.0015}
    def run(out, **kw):
        cfg = cfg_for(tiny_setup, out, **kw)
        cfg["data"].update(sub)
        return train(cfg, device="cpu")
    full = run(tmp_path / "s_full")
    part = run(tmp_path / "s_part", max_steps=1)
    assert part["status"].startswith("stopped") and a["steps"] > full["steps"]
    resumed = run(tmp_path / "s_part")
    assert resumed["steps"] == full["steps"]
    wa = torch.load(tmp_path / "s_full" / "last.pt", weights_only=False)["model"]
    wb = torch.load(tmp_path / "s_part" / "last.pt", weights_only=False)["model"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k


def test_estimate_time_script(tiny_setup, tmp_path):
    import json
    import subprocess
    cfg = cfg_for(tiny_setup, tmp_path / "est")
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "estimate_time.py"),
                        "--config", str(path), "--device", "cpu", "--steps", "2",
                        "--warmup", "1", "--target-hours", "0.01",
                        "--json", str(tmp_path / "e.json")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "RECOMMENDED: --epochs" in r.stdout and "full set, every epoch" in r.stdout
    e = json.loads((tmp_path / "e.json").read_text(encoding="utf-8"))
    assert e["recommended_epochs"] >= 1 and e["realtime_factor"] > 0
    assert e["train_min_per_epoch"] > 0 and e["val_min_per_epoch"] > 0
    assert not (tmp_path / "est").exists()                            # nothing saved


def test_choose_epochs_measured_manual_and_resume(tiny_setup, tmp_path):
    """The Kaggle notebook's epoch decision: measured on the GPU, manual, or kept on resume."""
    import json
    sys.path.insert(0, str(ROOT / "scripts"))
    from estimate_time import choose_epochs
    est = tmp_path / "estimate.json"
    good = {"device": "cuda", "amp": True, "config": "configs/train_kaggle_fast.yaml",
            "gpu": "Tesla T4", "realtime_factor": 812.3, "epoch_min_with_margin": 7.4,
            "recommended_epochs": 12, "estimated_hours": 1.48, "target_hours": 1.5,
            "steps_per_epoch": 470, "warmup_steps": 500}
    est.write_text(json.dumps(good), encoding="utf-8")
    run = tmp_path / "run"
    n, w, why = choose_epochs(run, "auto", est, "configs/train_kaggle_fast.yaml")
    assert n == 12 and w == 500 and "Tesla T4" in why and "1.48 h" in why
    # slow GPU -> few steps: warmup is capped at 20% so the LR still reaches its peak
    est.write_text(json.dumps({**good, "recommended_epochs": 2}), encoding="utf-8")
    assert choose_epochs(run, "auto", est)[:2] == (2, 188)
    est.write_text(json.dumps(good), encoding="utf-8")
    assert choose_epochs(run, 7, est)[:2] == (7, None)                # manual number
    with pytest.raises(RuntimeError, match="no speed measurement"):
        choose_epochs(run, "auto", tmp_path / "missing.json")
    with pytest.raises(RuntimeError, match="measured with"):
        choose_epochs(run, "auto", est, "configs/train_kaggle.yaml")
    est.write_text(json.dumps({**good, "device": "cpu", "amp": False}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not on the training GPU"):
        choose_epochs(run, "auto", est)                               # never a CPU number
    # resuming: the epoch count comes from last.pt, whatever the setting says
    train(cfg_for(tiny_setup, run, epochs=3, max_steps=1, warmup_steps=4), device="cpu")
    n, w, why = choose_epochs(run, "auto", tmp_path / "missing.json")
    assert (n, w) == (3, 4) and "resuming" in why
    assert choose_epochs(run, 9, est)[:2] == (3, 4)


def test_cli_lr_and_warmup_overrides(tiny_setup, tmp_path):
    import subprocess
    cfg = cfg_for(tiny_setup, tmp_path / "cli", epochs=1)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(path),
                        "--device", "cpu", "--lr", "0.0007", "--warmup-steps", "3"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stderr[-2000:]
    used = yaml.safe_load((tmp_path / "cli" / "config.yaml").read_text(encoding="utf-8"))
    assert used["training"]["lr"] == 0.0007 and used["training"]["warmup_steps"] == 3


def test_time_limit_stops_saves_and_resumes(tiny_setup, tmp_path):
    """max_hours (the Kaggle session budget) stops mid-epoch, saves last.pt, and the
    next session resumes to the same result as an uninterrupted run."""
    a = train(cfg_for(tiny_setup, tmp_path / "a"), device="cpu")
    s1 = train(cfg_for(tiny_setup, tmp_path / "b", max_hours=1e-9), device="cpu")
    assert s1["status"].startswith("stopped") and s1["steps"] == 1
    ck = torch.load(tmp_path / "b" / "last.pt", weights_only=False)
    assert ck["state"]["step"] == 1 and ck["state"]["batch_in_epoch"] == 1
    s2 = train(cfg_for(tiny_setup, tmp_path / "b"), device="cpu")   # next session
    assert s2["status"] == "finished" and s2["steps"] == a["steps"]
    wa = torch.load(tmp_path / "a" / "last.pt", weights_only=False)["model"]
    wb = torch.load(tmp_path / "b" / "last.pt", weights_only=False)["model"]
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU (runs on Kaggle)")
def test_gpu_amp_training(tiny_setup, tmp_path):
    s = train(cfg_for(tiny_setup, tmp_path / "gpu", amp=True), device="cuda")
    assert s["status"] == "finished" and s["skipped_batches"] == 0
