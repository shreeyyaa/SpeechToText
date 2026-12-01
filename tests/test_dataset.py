"""Tests for the dataset, collation and duration-based batching.

The last test uses the real dev-clean manifests from Phase 3 (skipped if
they have not been generated on this machine).
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import DurationBatchSampler, SpeechDataset, collate_batch  # noqa: E402
from src.features import LogMelFeatures  # noqa: E402
from src.tokenizer import CharTokenizer  # noqa: E402

tok = CharTokenizer.english()
REAL_TRAIN = ROOT / "data" / "manifests" / "train.csv"


def make_manifest(tmp_path, durations):
    rows = []
    for i, d in enumerate(durations):
        p = tmp_path / f"u{i}.flac"
        sf.write(p, (0.1 * np.random.randn(int(d * 16000))).astype(np.float32), 16000)
        rows.append({"utt_id": f"u{i}", "audio_path": p.as_posix(), "duration": d,
                     "text": "hello world"[: 3 + i], "speaker_id": "1"})
    m = tmp_path / "m.csv"
    with open(m, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return m


def test_dataset_item_and_collate(tmp_path):
    ds = SpeechDataset(make_manifest(tmp_path, [1.0, 2.5, 0.6]), tok)
    wav, ids = ds[1]
    assert wav.shape == (40000,) and abs(wav.abs().max().item() - 1.0) < 1e-5
    assert tok.decode(ids) == "hell"
    batch = collate_batch([ds[i] for i in range(3)])
    assert batch["audio"].shape == (3, 40000)
    assert batch["audio_lengths"].tolist() == [16000, 40000, 9600]
    assert batch["target_lengths"].tolist() == [3, 4, 5]
    assert batch["audio"][2, 9600:].abs().sum() == 0


def test_max_duration_filter(tmp_path):
    ds = SpeechDataset(make_manifest(tmp_path, [1.0, 2.5, 0.6]), tok, max_duration=2.0)
    assert len(ds) == 2


def test_duration_batch_sampler():
    rng = np.random.default_rng(0)
    durs = rng.uniform(1, 20, size=500).tolist()
    s = DurationBatchSampler(durs, max_batch_seconds=120, max_batch_size=16, seed=3)
    batches = list(s)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(500))                    # every clip exactly once
    for b in batches:
        assert len(b) <= 16
        assert max(durs[i] for i in b) * len(b) <= 120 + 1e-9
    s.set_epoch(1)
    assert list(s) != batches                          # reshuffled per epoch
    with pytest.raises(ValueError):
        DurationBatchSampler([5, 300], max_batch_seconds=200)


@pytest.mark.skipif(not REAL_TRAIN.is_file(), reason="dev-clean manifests not generated")
def test_real_devclean_batch_to_ctc_loss():
    ds = SpeechDataset(REAL_TRAIN, tok)
    sampler = DurationBatchSampler(ds.durations, max_batch_seconds=100, seed=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_batch)
    batch = next(iter(loader))
    feats, flen = LogMelFeatures()(batch["audio"], batch["audio_lengths"])
    assert feats.shape[:2] == (batch["audio"].size(0), 80)
    assert torch.isfinite(feats).all()
    # Uniform predictions at 4x subsampled rate -> CTC loss must be finite.
    t_out = (flen + 3) // 4
    lp = torch.full((int(t_out.max()), feats.size(0), tok.vocab_size),
                    -float(np.log(tok.vocab_size)))
    loss = torch.nn.CTCLoss(blank=0, reduction="mean")(
        lp, batch["targets"], t_out, batch["target_lengths"])
    assert torch.isfinite(loss)
