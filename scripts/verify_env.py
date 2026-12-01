"""Phase 2 environment check.

Verifies Python, installed packages, PyTorch (CPU), and the full audio
preprocessing chain the model will use. No training, no pretrained weights.

Run from the project root:
    .\\.venv\\Scripts\\python.exe scripts\\verify_env.py
"""

import importlib
import sys
import tempfile
import time
from pathlib import Path

results = []


def check(name):
    """Decorator: run a check, record PASS/FAIL, never stop the script."""
    def wrap(fn):
        try:
            detail = fn()
            results.append((name, True, detail or ""))
        except Exception as e:  # noqa: BLE001 - we want to report every failure
            results.append((name, False, f"{type(e).__name__}: {e}"))
        return fn
    return wrap


# 1. Python ---------------------------------------------------------------
@check("Python 3.12")
def _():
    v = sys.version_info
    assert (v.major, v.minor) == (3, 12), f"found {v.major}.{v.minor}"
    assert ".venv" in sys.prefix, f"not running inside .venv ({sys.prefix})"
    return f"{sys.version.split()[0]} in {sys.prefix}"


# 2. Packages -------------------------------------------------------------
PACKAGES = ["torch", "torchaudio", "numpy", "soundfile", "yaml", "tqdm",
            "pandas", "jiwer", "pytest"]


@check("Packages import")
def _():
    versions = []
    for p in PACKAGES:
        m = importlib.import_module(p)
        versions.append(f"{p}={getattr(m, '__version__', '?')}")
    return ", ".join(versions)


import numpy as np  # noqa: E402  (imported after the package check on purpose)
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


# 3. PyTorch --------------------------------------------------------------
@check("torch/torchaudio versions match")
def _():
    import torchaudio
    t = torch.__version__.split("+")[0].rsplit(".", 1)[0]
    a = torchaudio.__version__.split("+")[0].rsplit(".", 1)[0]
    assert t == a, f"torch {t} vs torchaudio {a}"
    return f"torch {torch.__version__}, torchaudio {torchaudio.__version__}"


@check("PyTorch CPU build")
def _():
    return (f"cuda_available={torch.cuda.is_available()} (expected False locally), "
            f"threads={torch.get_num_threads()}")


@check("Tensor math + NumPy bridge")
def _():
    a = torch.randn(256, 256)
    b = a @ a.T
    assert torch.allclose(b, b.T, atol=1e-4)
    n = b.numpy()
    assert isinstance(n, np.ndarray) and torch.from_numpy(n).shape == (256, 256)
    return "matmul and numpy round-trip OK"


@check("Autograd + optimizer step")
def _():
    torch.manual_seed(0)
    w = torch.randn(10, requires_grad=True)
    opt = torch.optim.AdamW([w], lr=0.1)
    first = None
    for _ in range(50):
        loss = (w ** 2).sum()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first
    return f"loss {first:.2f} -> {loss.item():.2f}"


@check("Mini model (Conv2D + BiGRU + CTC), random init")
def _():
    # Small version of the planned architecture. Weights are random
    # (PyTorch default init) - nothing pretrained is loaded.
    torch.manual_seed(0)
    n_mels, vocab = 80, 30  # vocab includes CTC blank at index 0

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU())
            self.gru = nn.GRU(16 * (n_mels // 4), 64, num_layers=2,
                              batch_first=True, bidirectional=True)
            self.out = nn.Linear(128, vocab)

        def forward(self, x):                    # x: (B, n_mels, T)
            x = self.conv(x.unsqueeze(1))        # (B, C, n_mels/4, T/4)
            b, c, f, t = x.shape
            x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
            x, _ = self.gru(x)
            return self.out(x).log_softmax(-1)   # (B, T/4, vocab)

    model = Tiny()
    feats = torch.randn(2, n_mels, 200)
    logp = model(feats)
    T = logp.shape[1]
    targets = torch.randint(1, vocab, (2, 20))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    loss = ctc(logp.transpose(0, 1), targets,
               torch.full((2,), T), torch.full((2,), 20))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())
    params = sum(p.numel() for p in model.parameters())
    return f"out={tuple(logp.shape)}, ctc_loss={loss.item():.2f}, params={params:,}"


# 4. Audio preprocessing --------------------------------------------------
SR = 16000


@check("Audio write/read (soundfile WAV + FLAC)")
def _():
    import soundfile as sf
    t = np.arange(SR, dtype=np.float32) / SR
    wave = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        for ext in ("wav", "flac"):
            p = Path(d) / f"tone.{ext}"
            sf.write(p, wave, SR)
            data, sr = sf.read(p, dtype="float32")
            assert sr == SR and data.shape == wave.shape
            assert np.abs(data - wave).max() < 1e-3
    return "1 s 440 Hz tone, WAV and FLAC round-trip OK"


@check("Resample 44.1 kHz stereo -> 16 kHz mono")
def _():
    import torchaudio.functional as F
    x = torch.randn(2, 44100)                       # 1 s stereo
    mono = x.mean(0, keepdim=True)
    y = F.resample(mono, 44100, SR)
    assert y.shape == (1, SR), y.shape
    return f"{tuple(x.shape)} -> {tuple(y.shape)}"


@check("Log-Mel spectrogram (80 bins, 25 ms / 10 ms)")
def _():
    import torchaudio.transforms as T
    mel = T.MelSpectrogram(sample_rate=SR, n_fft=400, win_length=400,
                           hop_length=160, n_mels=80)
    t = torch.arange(SR) / SR
    wave = (0.5 * torch.sin(2 * torch.pi * 440 * t)).unsqueeze(0)
    spec = torch.log(mel(wave) + 1e-6)              # (1, 80, frames)
    assert spec.shape == (1, 80, 101), spec.shape
    assert torch.isfinite(spec).all()
    # The 440 Hz tone should land in the low mel bins, not the top ones.
    peak_bin = spec[0].mean(-1).argmax().item()
    assert peak_bin < 40, f"peak at bin {peak_bin}"
    norm = (spec - spec.mean()) / (spec.std() + 1e-5)
    return f"shape={tuple(spec.shape)}, peak mel bin={peak_bin}, normalized std={norm.std():.2f}"


@check("SpecAugment (freq + time masking)")
def _():
    import torchaudio.transforms as T
    torch.manual_seed(0)
    spec = torch.rand(1, 80, 300) + 1.0             # all values > 0
    aug = nn.Sequential(T.FrequencyMasking(27), T.TimeMasking(40))
    out = aug(spec)
    masked = (out == 0).float().mean().item()
    assert out.shape == spec.shape and masked > 0
    return f"{masked:.1%} of values masked"


@check("CPU speed (10 s audio -> features)")
def _():
    import torchaudio.transforms as T
    mel = T.MelSpectrogram(sample_rate=SR, n_fft=400, hop_length=160, n_mels=80)
    wave = torch.randn(1, SR * 10)
    start = time.perf_counter()
    for _ in range(10):
        mel(wave)
    ms = (time.perf_counter() - start) / 10 * 1000
    return f"{ms:.1f} ms per 10 s clip"


# Report ------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("SpeechToText - Phase 2 environment verification")
    print("=" * 70)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        if detail:
            print(f"       {detail}")
    failed = sum(not ok for _, ok, _ in results)
    print("-" * 70)
    print(f"{len(results) - failed}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)
