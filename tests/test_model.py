"""Unit tests for the CNN + BiGRU + CTC model."""

import io
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import frame_lengths  # noqa: E402
from src.model import (ConvSubsampler, ModelConfig, SpeechRecognizer,  # noqa: E402
                       build_model)
from src.tokenizer import CharTokenizer  # noqa: E402

SR = 16000
tok = CharTokenizer.english()


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m, _ = build_model()
    return m.eval()


def tiny_model(**kw):
    """Small config for fast learning tests."""
    cfg = ModelConfig(conv_channels=8, proj_dim=64, rnn_hidden=64, rnn_layers=2,
                      dropout=0.0, freq_masks=0, time_masks=0, **kw)
    return SpeechRecognizer(cfg)


# ---- configuration / size ----------------------------------------------
def test_config_matches_vocab_and_features():
    m, t = build_model()
    assert m.cfg.vocab_size == t.vocab_size == 29
    assert m.cfg.n_mels == m.features.n_mels == 80


def test_parameter_count_in_target_range(model):
    n = model.num_parameters()
    assert 1_000_000 <= n <= 5_000_000, n
    assert n == 3_371_005                       # update deliberately if the config changes
    assert model.num_parameters(trainable_only=False) == n


def test_unknown_config_key_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("model:\n  rnn_hiden: 10\n")
    with pytest.raises(ValueError, match="unknown"):
        ModelConfig.from_yaml(p)


# ---- random initialization (no pretrained weights) ---------------------
def test_random_init_differs_by_seed():
    torch.manual_seed(1)
    a = SpeechRecognizer(ModelConfig()).state_dict()
    torch.manual_seed(2)
    b = SpeechRecognizer(ModelConfig()).state_dict()
    w = "encoder.grus.0.weight_hh_l0"
    assert not torch.equal(a[w], b[w])
    assert torch.equal(a["features.mel.mel_scale.fb"], b["features.mel.mel_scale.fb"])  # fixed filterbank, not learned


def test_gru_recurrent_weights_orthogonal(model):
    w = model.encoder.grus[0].weight_hh_l0.detach()
    h = model.cfg.rnn_hidden
    for g in range(3):
        q = w[g * h:(g + 1) * h]
        assert torch.allclose(q @ q.T, torch.eye(h), atol=1e-4)


# ---- 4x time reduction -------------------------------------------------
@pytest.mark.parametrize("t", list(range(1, 40)) + [101, 400, 1999, 2001])
def test_exactly_4x_time_reduction(t):
    assert ConvSubsampler.output_lengths(torch.tensor(t)).item() == -(-t // 4)  # ceil(t/4)


def test_subsampler_output_matches_formula(model):
    feats = torch.randn(3, 80, 203)
    lengths = torch.tensor([203, 150, 37])
    x, out_len = model.subsample(feats, lengths)
    assert x.shape == (3, 51, 32 * 20)
    assert out_len.tolist() == [51, 38, 10]
    assert torch.all(x[2, 10:] == 0)            # padding stays zero


# ---- forward pass ------------------------------------------------------
def test_forward_shapes_and_log_probs(model):
    secs = [3.0, 1.2]
    audio = torch.zeros(2, int(max(secs) * SR))
    lens = torch.tensor([int(s * SR) for s in secs])
    for i, n in enumerate(lens):
        audio[i, :n] = 0.1 * torch.randn(int(n))
    lp, out_len = model(audio, lens)
    exp = [-(-frame_lengths(int(n)) // 4) for n in lens]
    assert lp.shape == (2, max(exp), 29) and out_len.tolist() == exp
    assert lp.dtype == torch.float32
    assert torch.allclose(lp.exp().sum(-1), torch.ones(2, max(exp)), atol=1e-4)


def test_single_clip_matches_padded_batch(model):
    torch.manual_seed(3)
    a, b = 0.1 * torch.randn(SR * 2), 0.1 * torch.randn(int(SR * 0.9))
    batch = torch.zeros(2, a.numel())
    batch[0], batch[1, :b.numel()] = a, b
    lp_batch, lens = model(batch, torch.tensor([a.numel(), b.numel()]))
    lp_single, _ = model(b)
    n = lens[1].item()
    assert torch.allclose(lp_batch[1, :n], lp_single[0], atol=1e-4)


def test_eval_deterministic_train_stochastic(model):
    x = 0.1 * torch.randn(1, SR)
    assert torch.equal(model(x)[0], model(x)[0])
    model.train()
    torch.manual_seed(0)
    a = model(x)[0]
    b = model(x)[0]
    model.eval()
    assert not torch.equal(a, b)                # dropout + SpecAugment active


# ---- CTC loss and gradients --------------------------------------------
def test_ctc_loss_and_backward():
    torch.manual_seed(0)
    m = SpeechRecognizer(ModelConfig()).train()
    audio = 0.1 * torch.randn(2, SR * 2)
    lens = torch.tensor([SR * 2, SR])
    targets = [tok.encode("hello world"), tok.encode("ok")]
    tgt = torch.zeros(2, 11, dtype=torch.long)
    for i, t in enumerate(targets):
        tgt[i, :len(t)] = torch.tensor(t)
    lp, out_len = m(audio, lens)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
        lp.transpose(0, 1), tgt, out_len, torch.tensor([len(t) for t in targets]))
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f"no gradient reaches {name}"


def test_tiny_model_can_learn():
    """A few optimizer steps on one fixed example must reduce the CTC loss
    (checks the whole graph learns; this is not training)."""
    torch.manual_seed(0)
    m = tiny_model().train()
    audio = 0.1 * torch.randn(1, SR)
    tgt = torch.tensor([tok.encode("hi")])
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    ctc = torch.nn.CTCLoss(blank=0)
    losses = []
    for _ in range(60):
        lp, ol = m(audio)
        loss = ctc(lp.transpose(0, 1), tgt, ol, torch.tensor([2]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0], (losses[0], losses[-1])
    assert m.transcribe(audio, tok) == ["hi"]


# ---- persistence / precision / device ----------------------------------
def test_save_load_roundtrip(model, tmp_path):
    p = tmp_path / "m.pt"
    model.save(p, note="test")
    m2 = SpeechRecognizer.load(p).eval()
    x = 0.1 * torch.randn(1, SR)
    assert torch.equal(model(x)[0], m2(x)[0])
    size_mb = p.stat().st_size / 2**20
    assert 12 < size_mb < 14, size_mb           # ~3.37M float32 params


def test_cpu_autocast_bfloat16(model):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        lp, _ = model(0.1 * torch.randn(1, SR))
    assert lp.dtype == torch.float32 and torch.isfinite(lp).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU (runs on Kaggle)")
def test_gpu_fp16_forward_backward():
    m = SpeechRecognizer(ModelConfig()).cuda().train()
    audio = 0.1 * torch.randn(2, SR * 2, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        lp, ol = m(audio)
    tgt = torch.tensor([tok.encode("hello"), tok.encode("world")], device="cuda")
    loss = torch.nn.CTCLoss()(lp.transpose(0, 1), tgt, ol, torch.tensor([5, 5]))
    loss.backward()
    assert torch.isfinite(loss)
