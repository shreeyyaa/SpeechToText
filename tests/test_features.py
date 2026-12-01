"""Unit tests for waveform normalization, log-Mel features and SpecAugment."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import (LogMelFeatures, SpecAugment, frame_lengths,  # noqa: E402
                          normalize_waveform)

SR = 16000


def tone(seconds, freq=440.0, amp=0.3):
    t = torch.arange(int(seconds * SR)) / SR
    return amp * torch.sin(2 * torch.pi * freq * t)


# ---- waveform normalization --------------------------------------------
def test_normalize_waveform_dc_and_peak():
    w = normalize_waveform(tone(1.0) + 0.2)            # add DC offset
    assert abs(w.mean().item()) < 1e-4
    assert abs(w.abs().max().item() - 1.0) < 1e-5


def test_normalize_waveform_silence_not_amplified():
    w = normalize_waveform(torch.full((SR,), 1e-6) + 1e-6 * torch.randn(SR))
    assert w.abs().max().item() < 1e-4
    assert torch.isfinite(normalize_waveform(torch.zeros(SR))).all()


# ---- log-Mel -----------------------------------------------------------
def test_shape_and_frame_count():
    fe = LogMelFeatures()
    for n in (1, 159, 160, 16000, 16123):
        feats, flen = fe(torch.randn(n))
        assert feats.shape == (1, 80, frame_lengths(n))
        assert flen.tolist() == [frame_lengths(n)]
    assert frame_lengths(16000) == 101                 # 100 frames/s + 1


def test_normalized_stats():
    feats, _ = LogMelFeatures()(tone(2.0) + 0.05 * torch.randn(2 * SR))
    assert torch.allclose(feats.mean(-1), torch.zeros(80), atol=1e-4)
    assert torch.allclose(feats.std(-1, unbiased=False), torch.ones(80), atol=1e-2)


def test_unnormalized_tone_peak_in_right_band():
    feats, _ = LogMelFeatures(normalize=False)(tone(1.0, freq=1000.0))
    hz_per_band_peak = feats[0].mean(-1).argmax().item()
    assert 15 < hz_per_band_peak < 35                  # 1 kHz is ~ band 23 of 80 (HTK)


def test_silence_is_finite():
    feats, _ = LogMelFeatures()(torch.zeros(SR))
    assert torch.isfinite(feats).all()


def test_padded_batch_matches_single_and_masks_padding():
    fe = LogMelFeatures()
    a, b = tone(1.5) + 0.01 * torch.randn(int(1.5 * SR)), tone(0.7, 300.0)
    batch = torch.zeros(2, a.numel())
    batch[0], batch[1, :b.numel()] = a, b
    feats, flen = fe(batch, torch.tensor([a.numel(), b.numel()]))
    single_b, _ = fe(b)
    nb = flen[1].item()
    assert nb == frame_lengths(b.numel())
    assert torch.all(feats[1, :, nb:] == 0)            # padded frames zeroed
    # Zero edge padding -> identical to processing the clip alone, every frame.
    diff = (feats[1, :, :nb] - single_b[0]).abs().max().item()
    assert diff < 1e-4, diff


def test_dtype_and_autocast():
    fe = LogMelFeatures()
    feats, _ = fe(torch.randn(SR, dtype=torch.float64))
    assert feats.dtype == torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        feats2, _ = fe(torch.randn(SR))
    assert feats2.dtype == torch.float32 and torch.isfinite(feats2).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU (runs on Kaggle)")
def test_gpu():
    fe = LogMelFeatures().cuda()
    feats, flen = fe(torch.randn(2, SR, device="cuda"))
    assert feats.is_cuda and flen.is_cuda


# ---- SpecAugment -------------------------------------------------------
def test_specaugment_eval_is_identity():
    x = torch.randn(2, 80, 300)
    aug = SpecAugment().eval()
    assert torch.equal(aug(x, torch.tensor([300, 200])), x)


def test_specaugment_masks_only_real_frames():
    torch.manual_seed(0)
    aug = SpecAugment(freq_masks=0, time_masks=2, time_width=40).train()
    lengths = torch.tensor([300, 120])
    x = torch.randn(2, 80, 300).abs() + 1.0            # no natural zeros
    x[1, :, 120:] = 0.0                                # padding
    masked_any = False
    for _ in range(20):
        out = aug(x, lengths)
        zero_cols = (out == 0).all(dim=1)              # (B, T) fully masked frames
        assert not zero_cols[1, :120].sum() > int(120 * 0.05) * 2   # within ratio cap
        assert torch.equal(out[1, :, 120:], x[1, :, 120:])
        masked_any |= bool(zero_cols[0].any())
    assert masked_any


def test_specaugment_freq_mask_width():
    torch.manual_seed(1)
    aug = SpecAugment(freq_masks=1, freq_width=10, time_masks=0).train()
    x = torch.ones(8, 80, 50)
    out = aug(x, torch.full((8,), 50))
    zero_bands = (out == 0).all(dim=-1).sum(-1)        # bands masked per item
    assert (zero_bands <= 10).all() and out.shape == x.shape
