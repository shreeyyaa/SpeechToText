"""Phase 5 check of the real model on real dev-clean batches (no training).

    .\\.venv\\Scripts\\python.exe scripts\\check_model.py
    python scripts/check_model.py --device cuda        # on Kaggle

Reports parameter count, model size, output shapes, CTC loss at random init,
forward/backward time and memory on the worst-case (longest-clip) batch,
inference speed, and a short overfit sanity check on 2 clips (proves the
model + loss + decoder can learn; this is NOT training).
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from check_features import peak_rss_mb  # noqa: E402
from src.dataset import DurationBatchSampler, SpeechDataset, collate_batch  # noqa: E402
from src.model import SpeechRecognizer, build_model  # noqa: E402

results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n       {detail}" if detail else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model_small.yaml")
    ap.add_argument("--manifest", type=Path,
                    default=PROJECT_ROOT / "data" / "manifests" / "train.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-batch-seconds", type=float, default=200.0)
    ap.add_argument("--overfit-steps", type=int, default=150)
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)

    model, tok = build_model(args.config)
    model.to(device)
    print(f"Device: {device}\n")

    # 1. size -------------------------------------------------------------
    n = model.num_parameters()
    print("Parameters by block:")
    for name, child in model.named_children():
        print(f"  {name:10s} {sum(p.numel() for p in child.parameters()):>10,}")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.pt"
        model.save(p)
        ckpt_mb = p.stat().st_size / 2**20
    report("Parameter count within 1-5 M", 1e6 <= n <= 5e6,
           f"{n:,} parameters | float32 {n * 4 / 2**20:.1f} MB, float16 {n * 2 / 2**20:.1f} MB, "
           f"checkpoint file {ckpt_mb:.1f} MB")

    # 2. worst-case real batch: longest clips ------------------------------
    ds = SpeechDataset(args.manifest, tok)
    batches = list(DurationBatchSampler(ds.durations, args.max_batch_seconds, shuffle=False))
    worst = max(batches, key=lambda b: max(ds.durations[i] for i in b))
    batch = collate_batch([ds[i] for i in worst])
    audio, alen = batch["audio"].to(device), batch["audio_lengths"].to(device)
    tgt, tlen = batch["targets"].to(device), batch["target_lengths"].to(device)

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ram_before = peak_rss_mb()
    t0 = time.perf_counter()
    lp, olen = model(audio, alen)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(lp.transpose(0, 1), tgt, olen, tlen)
    t1 = time.perf_counter()
    loss.backward()
    t2 = time.perf_counter()
    feat_frames = model.features.frame_lengths(alen)
    exact_4x = torch.equal(olen, (feat_frames + 3) // 4)
    report("Forward on real batch: shapes and exact 4x reduction",
           lp.shape == (len(worst), int(olen.max()), 29) and exact_4x,
           f"{len(worst)} clips x up to {max(ds.durations[i] for i in worst):.1f} s -> "
           f"log_probs {tuple(lp.shape)}; {int(feat_frames.max())} feature frames -> "
           f"{int(olen.max())} output frames (25 per second)")
    grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters())
    report("CTC loss at random init + backward", bool(torch.isfinite(loss)) and grads_ok,
           f"loss {loss.item():.2f} (random weights), gradients finite for all "
           f"{sum(1 for _ in model.parameters())} tensors")
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / 2**20
        mem = f"GPU peak {peak_mb:.0f} MB"
    else:
        peak_mb = peak_rss_mb()
        mem = f"process peak RAM {peak_mb:.0f} MB (was {ram_before:.0f} MB before)"
    report("Time and memory, worst-case training batch (limit 4 GB)", 0 < peak_mb < 4096,
           f"{args.max_batch_seconds:.0f} s padded audio: forward {t1 - t0:.2f} s, "
           f"backward {t2 - t1:.2f} s, {mem}")
    model.zero_grad(set_to_none=True)

    # 3. inference speed -------------------------------------------------
    model.eval()
    clip = torch.randn(1, 10 * 16000, device=device) * 0.1
    with torch.no_grad():
        model(clip)                                  # warm-up
        t0 = time.perf_counter()
        for _ in range(5):
            model(clip)
        dt = (time.perf_counter() - t0) / 5
    report("Inference speed (10 s clip)", dt < 10,
           f"{dt * 1000:.0f} ms -> {10 / dt:.0f}x faster than real time")

    # 4. overfit sanity on 2 short real clips ----------------------------
    if args.overfit_steps:
        torch.manual_seed(0)
        m = SpeechRecognizer(model.cfg).to(device).train()
        m.specaug.freq_masks = m.specaug.time_masks = 0      # plain memorization
        # Two ~3 s clips with full sentences (not one-word clips).
        short = sorted(range(len(ds)), key=lambda i: abs(ds.durations[i] - 3.0))[:2]
        b = collate_batch([ds[i] for i in short])
        a, al = b["audio"].to(device), b["audio_lengths"].to(device)
        t, tl = b["targets"].to(device), b["target_lengths"].to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
        first = last = None
        t0 = time.perf_counter()
        for _ in range(args.overfit_steps):
            lp, ol = m(a, al)
            loss = ctc(lp.transpose(0, 1), t, ol, tl)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
            first = first if first is not None else loss.item()
            last = loss.item()
        hyps = m.transcribe(a, tok, al)
        refs = [ds.texts[i] for i in short]
        exact = sum(h == r for h, r in zip(hyps, refs))
        report(f"Overfit sanity: 2 clips, {args.overfit_steps} steps (not training)",
               last < 0.2 * first,
               f"loss {first:.2f} -> {last:.3f} in {time.perf_counter() - t0:.0f} s; "
               f"{exact}/2 transcribed exactly\n       ref: {refs[0]!r}\n       hyp: {hyps[0]!r}")

    print("-" * 70)
    print(f"{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
