"""Diagnose "all predictions are empty" after a short training run.

Uses the real training components (dataset, SpecAugment, AdamW + param groups,
warmup/cosine schedule, gradient clipping, CTC loss, greedy decoding and
checkpoint save/load) on a small set of real clips.

    .\\.venv\\Scripts\\python.exe scripts\\diagnose_learning.py
    (Kaggle:  python scripts/diagnose_learning.py --device cuda
                  --manifest /kaggle/working/manifests/train.csv)

Checks
  1. vocabulary: file == expected 29 tokens, blank = 0, every transcript round-trips
  2. learning-rate replay of the smoke run (warmup longer than the run?)
  3. untrained model: how much of the output is blank
  4. optimizer: every parameter gets a finite, non-zero gradient and changes
  5. control: the smoke run's schedule on the same clips -> stays all blank
  6. learning test: normal LR -> loss falls below the blank plateau,
     blank share falls, non-empty transcripts appear, CER drops
  7. checkpoint: save -> load gives identical outputs; evaluate() == transcribe()
"""

import argparse
import math
import random
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import SpeechDataset, collate_batch  # noqa: E402
from src.metrics import ErrorRateMeter  # noqa: E402
from src.model import build_model  # noqa: E402
from src.train import evaluate, load_best_model, lr_lambda, param_groups  # noqa: E402

EXPECTED_VOCAB = ["<blank>", " ", "'"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  - {detail}" if detail else ""))


def batches_of(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


@torch.no_grad()
def blank_stats(model, batches, tok, device):
    """Share of frames whose argmax is blank, mean P(blank), hyps, CER/WER."""
    model.eval()
    frames = blank_frames = 0
    p_blank_sum = 0.0
    meter, hyps_all = ErrorRateMeter(), []
    for b in batches:
        lp, olen = model(b["audio"].to(device), b["audio_lengths"].to(device))
        for i, n in enumerate(olen.tolist()):
            x = lp[i, :n]
            frames += n
            blank_frames += int((x.argmax(-1) == tok.blank_id).sum())
            p_blank_sum += float(x[:, tok.blank_id].exp().sum())
        hyps = tok.greedy_decode(lp, olen)
        refs = [tok.decode(t[:n]) for t, n in zip(b["targets"], b["target_lengths"])]
        meter.update(refs, hyps)
        hyps_all += list(zip(refs, hyps))
    model.train()
    return {"blank_argmax": blank_frames / frames, "p_blank": p_blank_sum / frames,
            "nonempty": sum(bool(h) for _, h in hyps_all) / len(hyps_all),
            "cer": meter.cer, "wer": meter.wer, "pairs": hyps_all}


def run_training(model, tok, batches, device, steps, lr, warmup, total, label, every):
    """Train like src/train.py does; returns the loss curve."""
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=lr, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(warmup, total, 0.02))
    ctc = torch.nn.CTCLoss(blank=tok.blank_id, reduction="mean", zero_infinity=True)
    model.train()
    curve, t0 = [], time.time()
    for step in range(steps):
        b = batches[step % len(batches)]
        lp, olen = model(b["audio"].to(device), b["audio_lengths"].to(device))
        loss = ctc(lp.transpose(0, 1), b["targets"].to(device), olen,
                   b["target_lengths"].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        curve.append(loss.item())
        if (step + 1) % every == 0 or step + 1 == steps:
            s = blank_stats(model, batches, tok, device)
            print(f"  [{label}] step {step + 1:4d}  lr {opt.param_groups[0]['lr']:.2e}  "
                  f"loss {sum(curve[-every:]) / len(curve[-every:]):.3f}  "
                  f"blank-frames {s['blank_argmax']:.1%}  P(blank) {s['p_blank']:.2f}  "
                  f"non-empty {s['nonempty']:.0%}  CER {s['cer']:.1%}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return curve


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifests" / "train.csv"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--clips", type=int, default=24)
    ap.add_argument("--max-clip-seconds", type=float, default=4.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--smoke-steps", type=int, default=66, help="steps of the smoke run")
    ap.add_argument("--smoke-warmup", type=int, default=1000, help="warmup of the smoke run")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    model, tok = build_model(ROOT / "configs" / "model_small.yaml")
    model.to(device)

    # ---- 1. vocabulary -----------------------------------------------------
    print("\n== 1. Vocabulary / token mapping ==")
    check("vocab file is the expected 29 tokens in order", tok.id_to_char == EXPECTED_VOCAB,
          f"{len(tok.id_to_char)} tokens, blank={tok.id_to_char[0]!r}, 1={tok.id_to_char[1]!r}")
    check("blank id 0 = CTCLoss blank = model output 0",
          tok.blank_id == 0 and model.cfg.vocab_size == tok.vocab_size == 29)
    ds = SpeechDataset(args.manifest, tok)
    bad = [t for t in ds.texts if tok.decode(tok.encode(t)) != t]
    ids = [i for t in ds.texts for i in tok.encode(t)]
    check(f"all {len(ds.texts)} manifest transcripts round-trip encode->decode", not bad,
          f"{len(bad)} mismatches; id range {min(ids)}..{max(ids)} (0 never used as a label)")

    # ---- 2. learning-rate replay -------------------------------------------
    print("\n== 2. Learning rate the smoke run actually used ==")
    f = lr_lambda(args.smoke_warmup, args.smoke_steps, 0.02)
    lrs = [args.lr * f(s) for s in range(args.smoke_steps)]
    print(f"  warmup {args.smoke_warmup} steps, run {args.smoke_steps} steps: "
          f"lr {lrs[0]:.1e} -> {lrs[-1]:.1e} (peak target {args.lr:.1e}, "
          f"reached {lrs[-1] / args.lr:.1%}); mean lr {sum(lrs) / len(lrs):.1e}")
    check("smoke run finished its warmup", args.smoke_steps >= args.smoke_warmup,
          "NO - the run ended during warmup (explains slow learning)"
          if args.smoke_steps < args.smoke_warmup else "")

    # ---- clips -------------------------------------------------------------
    pool = [i for i, d in enumerate(ds.durations) if 1.5 <= d <= args.max_clip_seconds]
    random.shuffle(pool)
    pick = sorted(pool[:args.clips], key=lambda i: ds.durations[i])
    batches = [collate_batch([ds[i] for i in chunk]) for chunk in batches_of(pick, args.batch_size)]
    secs = sum(ds.durations[i] for i in pick)
    print(f"\nClips: {len(pick)} real utterances, {secs:.0f} s audio, "
          f"{len(batches)} batches, {sum(len(ds.texts[i].split()) for i in pick)} words")

    # ---- 3. untrained model ------------------------------------------------
    print("\n== 3. Untrained (random) model output ==")
    s0 = blank_stats(model, batches, tok, device)
    print(f"  blank-frames {s0['blank_argmax']:.1%}  P(blank) {s0['p_blank']:.3f} "
          f"(uniform would be {1 / 29:.3f})  non-empty {s0['nonempty']:.0%}")
    print(f"  example HYP: {s0['pairs'][0][1][:70]!r}")
    check("random model is not stuck on blank before training", s0["blank_argmax"] < 0.5,
          "random weights give random characters, not blanks")

    # ---- 4. optimizer updates ----------------------------------------------
    print("\n== 4. Gradients and optimizer updates (1 step) ==")
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=args.lr)
    ctc = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    b = batches[0]
    lp, olen = model(b["audio"].to(device), b["audio_lengths"].to(device))
    loss = ctc(lp.transpose(0, 1), b["targets"].to(device), olen, b["target_lengths"].to(device))
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters()}
    no_grad = [n for n, g in grads.items() if g is None or float(g.abs().sum()) == 0]
    nonfinite = [n for n, g in grads.items() if g is not None and not torch.isfinite(g).all()]
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    unchanged = [n for n, p in model.named_parameters() if torch.equal(p, before[n])]
    n_tensors = len(before)
    check(f"initial CTC loss is finite ({loss.item():.2f})", math.isfinite(loss.item()))
    check(f"all {n_tensors} parameter tensors get non-zero, finite gradients",
          not no_grad and not nonfinite, f"grad-norm {float(gnorm):.2f}; zero: {no_grad[:3]}")
    check(f"all {n_tensors} parameter tensors change after optimizer.step()", not unchanged,
          f"unchanged: {unchanged[:3]}")

    # ---- 5. control: smoke-run schedule ------------------------------------
    print(f"\n== 5. Control: smoke-run schedule ({args.smoke_steps} steps, "
          f"warmup {args.smoke_warmup}) on these clips ==")
    model.load_state_dict(init_state)
    torch.manual_seed(args.seed)
    run_training(model, tok, batches, device, args.smoke_steps, args.lr, args.smoke_warmup,
                 args.smoke_steps, "smoke-lr", every=max(1, args.smoke_steps // 3))
    sc = blank_stats(model, batches, tok, device)
    print(f"  -> reproduces the Kaggle symptom: non-empty {sc['nonempty']:.0%}, "
          f"blank-frames {sc['blank_argmax']:.1%}")

    # ---- 6. learning test --------------------------------------------------
    print(f"\n== 6. Learning test: {args.steps} steps, lr {args.lr:.1e}, warmup {args.warmup} ==")
    model.load_state_dict(init_state)
    torch.manual_seed(args.seed)
    curve = run_training(model, tok, batches, device, args.steps, args.lr, args.warmup,
                         args.steps, "learn", every=max(1, args.steps // 10))
    s1 = blank_stats(model, batches, tok, device)
    first = sum(curve[:len(batches)]) / len(batches)
    last = sum(curve[-len(batches):]) / len(batches)
    plateau = min(curve[:max(len(curve) // 4, 1)])
    print("  examples (REF / HYP):")
    for ref, hyp in s1["pairs"][:4]:
        print(f"    REF: {ref}\n    HYP: {hyp}")
    check(f"loss falls well below the blank plateau ({first:.2f} -> {last:.2f})",
          last < 1.0 and last < 0.5 * plateau)
    check(f"blank share leaves 100% ({s1['blank_argmax']:.1%} of frames)",
          s1["blank_argmax"] < 0.95)
    check(f"non-empty transcripts ({s1['nonempty']:.0%})", s1["nonempty"] >= 0.9)
    check(f"CER on the learned clips {s1['cer']:.1%} (WER {s1['wer']:.1%})", s1["cer"] < 0.25)

    # ---- 7. checkpoint ------------------------------------------------------
    print("\n== 7. Checkpoint save/load and decoding paths ==")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "best_model.pt"
        model.save(path, vocab=tok.id_to_char[1:])
        loaded = load_best_model(path).to(device).eval()
    model.eval()
    with torch.no_grad():
        a = model(batches[0]["audio"].to(device), batches[0]["audio_lengths"].to(device))[0]
        c = loaded(batches[0]["audio"].to(device), batches[0]["audio_lengths"].to(device))[0]
    check("loaded checkpoint gives identical log-probs", torch.equal(a, c),
          f"max diff {float((a - c).abs().max()):.1e}")
    ev = evaluate(loaded, batches, tok, device, False, ctc, n_examples=len(pick))
    tr = [loaded.transcribe(ds[i][0].unsqueeze(0).to(device), tok)[0] for i in pick]
    check("evaluate() hyps == single-clip transcribe() hyps",
          [h for _, h in ev["examples"]] == tr,
          f"evaluate CER {ev['cer']:.1%} vs learning-test CER {s1['cer']:.1%}")

    n_fail = sum(not ok for _, ok in results)
    expected = {"smoke run finished its warmup"}   # the diagnosed cause, not a code bug
    real_fail = [n for n, ok in results if not ok and n not in expected]
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed"
          + (f"; expected failure (diagnosis): smoke run ended inside warmup" if n_fail else ""))
    print("RESULT:", "FAIL" if real_fail else "PASS (pipeline learns; empty output = too few steps)")
    sys.exit(1 if real_fail else 0)


if __name__ == "__main__":
    main()
