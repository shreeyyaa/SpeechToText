"""Measure training speed on this machine and estimate how long a run takes.

Runs a few real training steps (same data loading, model, AMP, optimizer as
src/train.py) and part of a validation pass, then projects the time for a whole
epoch and recommends how many epochs fit a time budget. Nothing is saved; the
weights used for the measurement are thrown away.

Kaggle T4:
    python scripts/estimate_time.py --config configs/train_kaggle_fast.yaml --target-hours 1.5
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.dataset import DurationBatchSampler  # noqa: E402
from src.model import build_model  # noqa: E402
from src.train import (build_datasets, evaluate, load_config, make_loader,  # noqa: E402
                       param_groups, resolve, speakers)


def padded_seconds(batch, durations):
    return len(batch) * max(durations[i] for i in batch)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure_train(model, ds, batches, device, use_amp, t, warmup, tok, workers):
    """Seconds for the timed batches (after `warmup` untimed ones)."""
    optimizer = torch.optim.AdamW(param_groups(model, t["weight_decay"]), lr=t["lr"],
                                  betas=tuple(t["betas"]))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    ctc = torch.nn.CTCLoss(blank=tok.blank_id, reduction="mean", zero_infinity=True)
    model.train()
    start = None
    for i, batch in enumerate(make_loader(ds, batches, device, workers)):
        if i == warmup:
            sync(device)
            start = time.perf_counter()
        audio = batch["audio"].to(device, non_blocking=True)
        alen = batch["audio_lengths"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            log_probs, olen = model(audio, alen)
        loss = ctc(log_probs.transpose(0, 1), batch["targets"].to(device), olen,
                   batch["target_lengths"].to(device))
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
    sync(device)
    return time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    ap.add_argument("--train-hours", type=float, help="override data.train_hours")
    ap.add_argument("--target-hours", type=float, default=1.5,
                    help="training time budget used for the epoch recommendation")
    ap.add_argument("--steps", type=int, default=60, help="timed training steps")
    ap.add_argument("--warmup", type=int, default=10, help="untimed steps first (GPU warm-up)")
    ap.add_argument("--val-fraction", type=float, default=0.25,
                    help="share of validation batches timed (then scaled up)")
    ap.add_argument("--margin", type=float, default=0.10, help="safety margin on the estimate")
    ap.add_argument("--json", help="also write the result to this file")
    a = ap.parse_args()

    over = {"data": {"train_hours": a.train_hours}} if a.train_hours else None
    cfg = load_config(a.config, over)
    d, t = cfg["data"], cfg["training"]
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(t["amp"]) and device.type == "cuda"

    torch.manual_seed(t["seed"])
    model, tok = build_model(resolve(cfg["model_config"]))
    model.to(device)
    train_ds, val_ds = build_datasets(cfg, tok)
    train_h = sum(train_ds.durations) / 3600
    val_h = sum(val_ds.durations) / 3600
    print(f"Device {device} | AMP {use_amp} | "
          f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    print(f"Train subset: {len(train_ds)} utts, {train_h:.1f} h, {speakers(train_ds)} speakers")
    scope = ("(LIMITED by limit_val - quick check only)" if d["limit_val"]
             else "(full set, every epoch)")
    print(f"Validation : {len(val_ds)} utts, {val_h:.1f} h, {speakers(val_ds)} speakers {scope}")

    # ---- training speed (shuffled epoch -> representative mix of clip lengths) ----
    batches = DurationBatchSampler(train_ds.durations, d["max_batch_seconds"],
                                   d["max_batch_size"], shuffle=True,
                                   seed=t["seed"]).batches_for_epoch(1)
    steps_per_epoch = len(batches)
    n = min(len(batches), a.warmup + a.steps)
    warmup = min(a.warmup, n - 1)
    sample = batches[:n]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    secs = measure_train(model, train_ds, sample, device, use_amp, t, warmup, tok,
                         d["num_workers"])
    timed_pad = sum(padded_seconds(b, train_ds.durations) for b in sample[warmup:])
    epoch_pad = sum(padded_seconds(b, train_ds.durations) for b in batches)
    train_min = secs * epoch_pad / timed_pad / 60
    speed = sum(train_ds.durations[i] for b in sample[warmup:] for i in b) / secs

    # ---- validation speed (every k-th batch, scaled by padded audio) ----
    vbatches = DurationBatchSampler(
        val_ds.durations, max(d["val_batch_seconds"], max(val_ds.durations)),
        d["max_batch_size"] * 2, shuffle=False).batches_for_epoch(0)
    k = max(1, round(1 / max(a.val_fraction, 1e-3)))
    vsample = vbatches[::k]
    ctc = torch.nn.CTCLoss(blank=tok.blank_id, reduction="mean", zero_infinity=True)
    sync(device)
    v0 = time.perf_counter()
    evaluate(model, make_loader(val_ds, vsample, device, d["num_workers"]), tok, device,
             use_amp, ctc, 0)
    sync(device)
    val_min = (time.perf_counter() - v0) * (
        sum(padded_seconds(b, val_ds.durations) for b in vbatches)
        / sum(padded_seconds(b, val_ds.durations) for b in vsample)) / 60

    epoch_min = (train_min + val_min) * (1 + a.margin)
    rec = max(1, math.floor(a.target_hours * 60 / epoch_min))
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None

    print(f"\nMeasured: {speed:.0f}x realtime training ({n - warmup} timed steps"
          f"{f', peak GPU memory {peak_gb:.1f} GB' if peak_gb else ''})")
    print(f"Per epoch: {steps_per_epoch} steps, training {train_min:.1f} min + "
          f"validation {val_min:.1f} min (+{a.margin:.0%} margin) = {epoch_min:.1f} min")
    print("\n  epochs   est. training time")
    for e in sorted({max(1, rec - 4), max(1, rec - 2), rec, rec + 2, rec + 4}):
        mark = "  <- recommended" if e == rec else ""
        print(f"  {e:6d}   {e * epoch_min / 60:5.2f} h{mark}")
    print(f"\nRECOMMENDED: --epochs {rec}  (~{rec * epoch_min / 60:.2f} h, budget "
          f"{a.target_hours} h, {rec * steps_per_epoch} steps, warmup {t['warmup_steps']})")
    if t["warmup_steps"] > 0.3 * rec * steps_per_epoch:
        print("NOTE: warmup is more than 30% of the run - lower it with --warmup-steps.")
    if rec > 20 and train_h < 99:
        print(f"NOTE: this device is fast enough for more data - consider --train-hours "
              f"{min(100, round(train_h * rec / 12))} (more speakers/sentences help more "
              f"than many repeated epochs).")
    if rec < 4:
        print("NOTE: fewer than 4 epochs fit - consider a smaller --train-hours "
              "or a larger time budget.")
    print("(These are estimates from a short measurement, not a guarantee; the run "
          "itself stops safely at --max-hours.)")

    result = {"device": str(device), "amp": use_amp, "config": a.config,
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "train_hours_data": round(train_h, 2),
              "val_hours": round(val_h, 2), "steps_per_epoch": steps_per_epoch,
              "realtime_factor": round(speed, 1), "train_min_per_epoch": round(train_min, 4),
              "val_min_per_epoch": round(val_min, 4), "epoch_min_with_margin": round(epoch_min, 2),
              "target_hours": a.target_hours, "recommended_epochs": rec,
              "warmup_steps": t["warmup_steps"],
              "estimated_hours": round(rec * epoch_min / 60, 2), "peak_gpu_gb": peak_gb}
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def choose_epochs(run_dir, setting="auto", estimate_path=None, config=None):
    """(epochs, warmup_steps or None, reason) for the training run (Kaggle notebook).

    1. A run to resume exists (run_dir/last.pt): keep its epochs and warmup - the
       LR schedule was built from them, so changing them would break exact resume.
    2. setting is a number: use it (warmup from the config: None).
    3. setting == "auto": use the speed measurement in estimate_path, which must
       come from a GPU with AMP and (if given) the same training config. Warmup is
       capped at 20% of the measured run so the LR always reaches its peak.
    Never guesses: without a valid measurement it raises.
    """
    last = Path(run_dir) / "last.pt"
    if last.is_file():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        t = ck["train_config"]["training"]
        n, w = int(t["epochs"]), int(t["warmup_steps"])
        return n, w, (f"resuming {last} ({ck['state']['epoch']}/{n} epochs done): keeping "
                      f"{n} epochs and warmup {w} so the learning-rate schedule stays the same")
    if setting != "auto":
        n = int(setting)
        if n < 1:
            raise ValueError("EPOCHS must be >= 1")
        return n, None, "set manually"
    if not estimate_path or not Path(estimate_path).is_file():
        raise RuntimeError("EPOCHS='auto' but there is no speed measurement "
                           f"({estimate_path}) - run the estimate step first")
    est = json.loads(Path(estimate_path).read_text(encoding="utf-8"))
    if not (str(est.get("device", "")).startswith("cuda") and est.get("amp")):
        raise RuntimeError(f"speed was measured on {est.get('device')} without AMP, "
                           "not on the training GPU - refusing to use it")
    if config and Path(est["config"]).as_posix() != Path(config).as_posix():
        raise RuntimeError(f"speed was measured with {est['config']}, training uses {config}")
    n = int(est["recommended_epochs"])
    total = n * int(est["steps_per_epoch"])
    w = min(int(est["warmup_steps"]), max(1, int(0.2 * total)))
    return n, w, (f"measured on {est['gpu']}: {est['realtime_factor']:.0f}x realtime, "
                  f"{est['epoch_min_with_margin']:.1f} min per epoch (incl. full validation + "
                  f"10% margin) -> {n} epochs = {total} steps, ~{est['estimated_hours']:.2f} h "
                  f"of the {est['target_hours']} h budget; warmup {w} steps")


if __name__ == "__main__":
    main()
