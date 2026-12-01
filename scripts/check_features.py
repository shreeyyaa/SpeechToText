"""Phase 4 check on the real dataset (all of dev-clean, train + val).

    .\\.venv\\Scripts\\python.exe scripts\\check_features.py
    python scripts/check_features.py --device cuda          # on Kaggle

Checks:
  1. Tokenizer covers every character; encode -> decode returns every transcript.
  2. CTC feasibility: after 4x time subsampling every clip still has enough
     frames for its transcript (len + repeated-letter blanks).
  3. Every clip -> finite 80-band log-Mel, correct frame count, normalized.
  4. SpecAugment and a CTC loss on a real batch are finite.
  5. Speed and peak memory.
Also writes configs/vocab_en.json (the vocabulary used for training).
"""

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import DurationBatchSampler, SpeechDataset, collate_batch  # noqa: E402
from src.features import LogMelFeatures, SpecAugment, frame_lengths  # noqa: E402
from src.tokenizer import CharTokenizer  # noqa: E402

results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n       {detail}" if detail else ""))


def peak_rss_mb():
    """Peak resident memory of this process (Windows and Linux)."""
    if os.name == "nt":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        # Explicit 64-bit handle types; with ctypes' default int types the
        # call silently fails and returns 0.
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC),
                                               ctypes.c_ulong]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return 0.0
        return c.PeakWorkingSetSize / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # KB on Linux


def subsampled(frames):
    """Frames after two Conv2d(kernel 3, stride 2, padding 1) layers (Phase 5)."""
    for _ in range(2):
        frames = (frames - 1) // 2 + 1
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-dir", type=Path, default=PROJECT_ROOT / "data" / "manifests")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-batch-seconds", type=float, default=200.0)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device)
    print(f"Device: {device}\n")

    tok = CharTokenizer.english()
    vocab_path = PROJECT_ROOT / "configs" / "vocab_en.json"
    tok.save(vocab_path)
    report("Vocabulary saved and reloads identically",
           CharTokenizer.load(vocab_path).id_to_char == tok.id_to_char,
           f"{vocab_path.relative_to(PROJECT_ROOT)}: {tok.vocab_size} tokens "
           f"(0=<blank>, 1=space, 2=', 3-28=a-z)")

    datasets = {s: SpeechDataset(args.manifest_dir / f"{s}.csv", tok) for s in ("train", "val")}
    texts = [t for ds in datasets.values() for t in ds.texts]
    durs = [d for ds in datasets.values() for d in ds.durations]

    # 1. tokenizer ---------------------------------------------------------
    unknown = sorted({c for t in texts for c in t} - set(tok.char_to_id))
    report("Tokenizer covers all characters", not unknown,
           f"{len(texts)} transcripts, unknown chars: {unknown or 'none'}")
    bad_rt = [t for t in texts if tok.decode(tok.encode(t)) != t]
    report("encode -> decode round-trip on every transcript", not bad_rt,
           f"{len(texts) - len(bad_rt)}/{len(texts)} identical")
    # CTC decode of the targets with blanks inserted between repeats = original
    def with_blanks(ids):
        out = []
        for i in ids:
            if out and out[-1] == i:
                out.append(0)
            out.append(i)
        return out
    bad_ctc = [t for t in texts if tok.ctc_decode(with_blanks(tok.encode(t))) != t]
    n_rep = sum(any(a == b for a, b in zip(t, t[1:])) for t in texts)
    report("CTC decode of blank-separated targets on every transcript", not bad_ctc,
           f"{n_rep} transcripts contain repeated letters (e.g. 'll', 'ee')")

    # 2. CTC feasibility ---------------------------------------------------
    ratios = []
    for t, d in zip(texts, durs):
        frames = subsampled(frame_lengths(round(d * 16000)))
        ratios.append(frames / tok.min_ctc_frames(tok.encode(t)))
    report("CTC length feasible after 4x subsampling (all clips)", min(ratios) >= 1.0,
           f"output frames / needed frames: min {min(ratios):.2f}, "
           f"median {sorted(ratios)[len(ratios) // 2]:.2f}")

    # 3. features over every clip -----------------------------------------
    fe = LogMelFeatures().to(device)
    n_clips = n_frames = n_bad = n_shape = 0
    max_batch_mb = 0.0
    max_mean = max_std_err = 0.0
    start = time.perf_counter()
    for split, ds in datasets.items():
        sampler = DurationBatchSampler(ds.durations, args.max_batch_seconds, shuffle=False)
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_batch,
                            num_workers=args.workers)
        for batch in loader:
            audio = batch["audio"].to(device)
            alen = batch["audio_lengths"].to(device)
            feats, flen = fe(audio, alen)
            max_batch_mb = max(max_batch_mb, (audio.numel() + feats.numel()) * 4 / 2**20)
            n_bad += int((~torch.isfinite(feats)).any(dim=(1, 2)).sum())
            n_shape += int((flen != frame_lengths(alen)).sum())
            for i in range(feats.size(0)):
                f = feats[i, :, :flen[i]]
                max_mean = max(max_mean, f.mean(-1).abs().max().item())
                max_std_err = max(max_std_err, (f.std(-1, unbiased=False) - 1).abs().max().item())
            n_clips += feats.size(0)
            n_frames += int(flen.sum())
    elapsed = time.perf_counter() - start
    hours = sum(durs) / 3600
    report("Log-Mel for every clip is finite", n_bad == 0 and n_clips == len(texts),
           f"{n_clips} clips, {n_frames:,} frames x 80 bands, {n_bad} non-finite")
    report("Frame counts match audio lengths", n_shape == 0,
           f"100 frames/s (25 ms window, 10 ms hop), {n_shape} mismatches")
    # A few bands can be nearly constant in a clip; allow small deviation.
    report("Per-utterance normalization (mean 0, std 1 per band)",
           max_mean < 1e-3 and max_std_err < 0.05,
           f"max |mean| {max_mean:.1e}, max |std-1| {max_std_err:.1e}")

    # 4. SpecAugment + CTC loss on a real batch ----------------------------
    batch = next(iter(DataLoader(datasets["train"], collate_fn=collate_batch,
                                 batch_sampler=DurationBatchSampler(
                                     datasets["train"].durations, 100, seed=1))))
    feats, flen = fe(batch["audio"].to(device), batch["audio_lengths"].to(device))
    aug = SpecAugment().train().to(device)
    masked = aug(feats, flen)
    frac = ((masked == 0) & (feats != 0)).float().sum() / flen.sum() / 80
    t_out = subsampled(flen)
    lp = torch.randn(int(t_out.max()), feats.size(0), tok.vocab_size,
                     device=device).log_softmax(-1)
    loss = torch.nn.CTCLoss(blank=0)(lp, batch["targets"].to(device), t_out,
                                     batch["target_lengths"].to(device))
    report("SpecAugment + CTC loss on a real batch",
           bool(torch.isfinite(masked).all()) and bool(torch.isfinite(loss)),
           f"batch {tuple(feats.shape)}, {frac.item():.1%} of values masked, "
           f"CTC loss with random scores = {loss.item():.2f}")

    # 5. performance ------------------------------------------------------
    peak = peak_rss_mb()
    report("Speed and memory", 0 < peak < 4096,      # 0 = measurement failed
           f"{hours:.2f} h audio in {elapsed:.1f} s ({hours * 3600 / elapsed:.0f}x real time, "
           f"incl. FLAC decoding); largest batch tensors {max_batch_mb:.1f} MB; "
           f"process peak RAM {peak:.0f} MB")

    print("-" * 70)
    print(f"{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
