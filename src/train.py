"""Training loop for the CNN + BiGRU + CTC model (from scratch, random init).

Features:
  * GPU mixed precision (fp16 + GradScaler) when CUDA is available
  * AdamW, linear warmup + cosine learning-rate decay, gradient clipping
  * SortaGrad: first epoch goes shortest clips -> longest (helps CTC start)
  * Validation every epoch: CTC loss, WER, CER, example transcripts
  * best_model.pt (lowest validation WER) + last.pt (full training state)
  * Exact resume, also mid-epoch: model, optimizer, scheduler, scaler,
    RNG states and position inside the epoch are all restored
  * Time-based checkpoints and a time budget (Kaggle sessions end at 12 h)
  * Early stopping on validation WER
  * history.csv + train.log in the output directory

Use scripts/train.py to run it.
"""

import copy
import csv
import json
import logging
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.dataset import DurationBatchSampler, SpeechDataset, collate_batch
from src.metrics import ErrorRateMeter
from src.model import SpeechRecognizer, build_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("train")

DEFAULTS = {
    "model_config": "configs/model_small.yaml",
    "data": {
        "train_manifest": "data/manifests/train.csv",
        "val_manifest": "data/manifests/val.csv",
        "max_duration": 20.0,          # training clips longer than this are skipped
        "max_batch_seconds": 400.0,    # padded audio seconds per training batch
        "max_batch_size": 64,
        "val_batch_seconds": 800.0,    # no gradients in validation -> bigger batches
        "num_workers": 4,
        "train_hours": None,           # random subset of the training data (all speakers)
        "subset_seed": 0,              # fixed -> same subset in every session (exact resume)
        "limit_train": None,           # use only the first N utterances (smoke tests)
        "limit_val": None,
    },
    "training": {
        "output_dir": "checkpoints/run",
        "epochs": 60,
        "lr": 1.5e-3,
        "weight_decay": 0.01,
        "betas": [0.9, 0.98],
        "warmup_steps": 1000,
        "min_lr_ratio": 0.02,          # final LR = lr * min_lr_ratio
        "grad_clip": 5.0,
        "amp": True,                   # used only on CUDA
        "sortagrad_epochs": 1,
        "early_stopping_patience": 8,  # epochs without WER improvement
        "early_stopping_min_delta": 0.001,
        "log_every": 50,
        "checkpoint_every_minutes": 20,
        "max_hours": None,             # stop + save before this (Kaggle: 11.5)
        "max_steps": None,             # stop after this many steps (smoke tests)
        "val_examples": 5,
        "seed": 42,
    },
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def deep_update(base, new):
    for k, v in (new or {}).items():
        if k not in base:
            raise ValueError(f"unknown config key: {k}")
        if isinstance(base[k], dict):
            if not isinstance(v, dict):
                raise ValueError(f"config key {k} must be a mapping")
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path=None, overrides=None):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        deep_update(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    deep_update(cfg, overrides or {})
    return cfg


def resolve(path):
    """Relative paths are relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_rng_state():
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # map_location may have moved these to the GPU; RNG states must be CPU tensors
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def param_groups(model, weight_decay):
    """No weight decay on biases and LayerNorm weights."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.dim() < 2 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def lr_lambda(warmup_steps, total_steps, min_ratio):
    """Linear warmup to 1.0, then cosine decay to min_ratio."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return f


class EarlyStopper:
    """Stops when the metric (lower is better) has not improved by
    min_delta for `patience` consecutive evaluations."""

    def __init__(self, patience, min_delta=0.0, best=math.inf, bad_epochs=0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.bad_epochs = best, bad_epochs

    def step(self, value):
        """Returns True if value is a new best."""
        if value < self.best - self.min_delta:
            self.best, self.bad_epochs = value, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self):
        return self.patience is not None and self.bad_epochs >= self.patience


class ListBatchSampler:
    """Yields a fixed list of batches (lets us skip batches when resuming)."""

    def __init__(self, batches):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def atomic_save(obj, path):
    """Write to a temp file then rename, so an interrupted save never
    corrupts the previous checkpoint."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def make_loader(dataset, batches, device, num_workers, seed=0):
    # Own generator: creating a DataLoader iterator draws a base seed from its
    # generator. With the default (global) RNG that draw would shift the
    # SpecAugment/dropout random stream after a mid-epoch resume, so the resumed
    # run would no longer match an uninterrupted one.
    return DataLoader(dataset, batch_sampler=ListBatchSampler(batches),
                      collate_fn=collate_batch, num_workers=num_workers,
                      pin_memory=device.type == "cuda",
                      persistent_workers=False,
                      generator=torch.Generator().manual_seed(seed))


DATASET_ATTRS = ("paths", "durations", "texts", "utt_ids")


def select_hours(durations, hours, seed=0):
    """Indices of a random subset with about `hours` of audio.

    Random over the whole manifest (not the first N rows, which would be only a
    few speakers), so every speaker keeps roughly the same share. Deterministic
    for a given seed; returned in manifest order."""
    order = list(range(len(durations)))
    random.Random(seed).shuffle(order)
    keep, total, limit = [], 0.0, hours * 3600
    for i in order:
        if total >= limit:
            break
        keep.append(i)
        total += durations[i]
    return sorted(keep)


def keep_rows(ds, idx):
    for attr in DATASET_ATTRS:
        values = getattr(ds, attr)
        setattr(ds, attr, [values[i] for i in idx])


def build_datasets(cfg, tok):
    """Training + validation datasets as configured. Validation is never subsampled
    unless limit_val is set explicitly (quick checks only)."""
    d = cfg["data"]
    train_ds = SpeechDataset(resolve(d["train_manifest"]), tok, max_duration=d["max_duration"])
    val_ds = SpeechDataset(resolve(d["val_manifest"]), tok)
    if d["train_hours"]:
        keep_rows(train_ds, select_hours(train_ds.durations, d["train_hours"], d["subset_seed"]))
    for ds, limit in ((train_ds, d["limit_train"]), (val_ds, d["limit_val"])):
        if limit:
            keep_rows(ds, range(min(limit, len(ds))))
    return train_ds, val_ds


def speakers(ds):
    return len({u.split("-")[0] for u in ds.utt_ids})


def setup_logging(output_dir):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(output_dir / "train.log",
                                                           encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.propagate = False


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, tokenizer, device, use_amp, ctc, n_examples=5):
    model.eval()
    meter = ErrorRateMeter()
    loss_sum, n_utts = 0.0, 0
    examples = []
    for batch in loader:
        audio = batch["audio"].to(device, non_blocking=True)
        alen = batch["audio_lengths"].to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            log_probs, olen = model(audio, alen)
        loss = ctc(log_probs.transpose(0, 1), batch["targets"].to(device), olen,
                   batch["target_lengths"].to(device))
        b = audio.size(0)
        loss_sum += loss.item() * b
        n_utts += b
        hyps = tokenizer.greedy_decode(log_probs, olen)
        refs = [tokenizer.decode(t[:n]) for t, n in
                zip(batch["targets"], batch["target_lengths"])]
        meter.update(refs, hyps)
        if len(examples) < n_examples:
            examples += list(zip(refs, hyps))[:n_examples - len(examples)]
    model.train()
    return {"val_loss": loss_sum / max(n_utts, 1), "wer": meter.wer, "cer": meter.cer,
            "exact": meter.exact / max(meter.utterances, 1), "examples": examples}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(cfg, resume=None, device=None):
    """Run training. Returns a summary dict. `cfg` comes from load_config()."""
    d, t = cfg["data"], cfg["training"]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(t["amp"]) and device.type == "cuda"
    out = resolve(t["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    set_seed(t["seed"])
    model, tok = build_model(resolve(cfg["model_config"]))
    model.to(device)

    train_ds, val_ds = build_datasets(cfg, tok)

    train_sampler = DurationBatchSampler(train_ds.durations, d["max_batch_seconds"],
                                         d["max_batch_size"], shuffle=True, seed=t["seed"])
    val_batches = DurationBatchSampler(
        val_ds.durations, max(d["val_batch_seconds"], max(val_ds.durations)),
        d["max_batch_size"] * 2, shuffle=False).batches_for_epoch(0)
    val_loader = make_loader(val_ds, val_batches, device, d["num_workers"])

    steps_per_epoch = len(train_sampler.batches_for_epoch(0))
    total_steps = steps_per_epoch * t["epochs"]
    optimizer = torch.optim.AdamW(param_groups(model, t["weight_decay"]), lr=t["lr"],
                                  betas=tuple(t["betas"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(t["warmup_steps"], total_steps, t["min_lr_ratio"]))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    ctc = torch.nn.CTCLoss(blank=tok.blank_id, reduction="mean", zero_infinity=True)
    stopper = EarlyStopper(t["early_stopping_patience"], t["early_stopping_min_delta"])
    state = {"epoch": 0, "batch_in_epoch": 0, "step": 0, "history": [],
             "skipped_batches": 0, "train_hours": 0.0}

    # ---- resume ------------------------------------------------------------
    if resume is None and (out / "last.pt").is_file():
        resume = out / "last.pt"                 # auto-resume in the same folder
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        if ckpt["model_config"] != model.cfg.to_dict():
            raise ValueError("checkpoint was trained with a different model config")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        state.update(ckpt["state"])
        stopper = EarlyStopper(t["early_stopping_patience"], t["early_stopping_min_delta"],
                               ckpt["best_wer"], ckpt["bad_epochs"])
        set_rng_state(ckpt["rng"])
        log.info(f"Resumed from {resume}: epoch {state['epoch'] + 1}, batch "
                 f"{state['batch_in_epoch']}, step {state['step']}, best WER {stopper.best:.4f}")

    n_params = model.num_parameters()
    log.info(f"Device {device} | AMP {use_amp} | parameters {n_params:,} (random init)")
    log.info(f"Train {len(train_ds)} utts ({sum(train_ds.durations) / 3600:.1f} h, "
             f"{speakers(train_ds)} speakers), "
             f"val {len(val_ds)} utts ({sum(val_ds.durations) / 3600:.1f} h, "
             f"{speakers(val_ds)} speakers), "
             f"{steps_per_epoch} steps/epoch, {total_steps} total")
    if t["warmup_steps"] >= total_steps:
        log.warning(f"WARNING: warmup_steps {t['warmup_steps']} >= total steps {total_steps}: "
                    f"the LR never reaches its peak ({t['lr']:g}); it ends at "
                    f"{t['lr'] * total_steps / t['warmup_steps']:.1e}. Use --warmup-steps.")

    def save_last():
        atomic_save({"model": model.state_dict(), "model_config": model.cfg.to_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "scaler": scaler.state_dict(), "state": state, "best_wer": stopper.best,
                     "bad_epochs": stopper.bad_epochs, "rng": get_rng_state(),
                     "train_config": cfg, "vocab": tok.id_to_char[1:]}, out / "last.pt")

    session_start = time.time()
    last_ckpt_time = time.time()
    hours_at_start = state["train_hours"]
    status = "finished"

    # ---- epochs ------------------------------------------------------------
    while state["epoch"] < t["epochs"]:
        epoch = state["epoch"]
        batches = train_sampler.batches_for_epoch(
            epoch, sort_ascending=epoch < t["sortagrad_epochs"])
        start_batch = state["batch_in_epoch"]
        loader = make_loader(train_ds, batches[start_batch:], device, d["num_workers"],
                             seed=t["seed"] + epoch)
        model.train()
        epoch_start = time.time()
        run_loss, run_n, run_audio, win_start = 0.0, 0, 0.0, time.time()
        ep_loss, ep_n = 0.0, 0
        stop_now = False

        for batch in loader:
            audio = batch["audio"].to(device, non_blocking=True)
            alen = batch["audio_lengths"].to(device, non_blocking=True)
            tgt = batch["targets"].to(device, non_blocking=True)
            tlen = batch["target_lengths"].to(device, non_blocking=True)

            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                log_probs, olen = model(audio, alen)
            loss = ctc(log_probs.transpose(0, 1), tgt, olen, tlen)

            optimizer.zero_grad(set_to_none=True)
            stepped = False
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                scale_before = scaler.get_scale()
                scaler.step(optimizer)          # skips optimizer.step() on inf/NaN grads
                scaler.update()                 # ...and then lowers the scale
                stepped = scaler.get_scale() >= scale_before
                run_loss += loss.item()
                run_n += 1
                ep_loss += loss.item()
                ep_n += 1
            else:
                state["skipped_batches"] += 1
            if stepped:                         # LR schedule follows real optimizer updates
                scheduler.step()                # (avoids "lr_scheduler.step() before optimizer.step()")
            state["step"] += 1
            state["batch_in_epoch"] += 1
            run_audio += float(alen.sum()) / 16000

            if state["step"] % t["log_every"] == 0 and run_n:
                dt = time.time() - win_start
                log.info(f"epoch {epoch + 1} step {state['step']} "
                         f"[{state['batch_in_epoch']}/{len(batches)}] "
                         f"loss {run_loss / run_n:.4f} lr {scheduler.get_last_lr()[0]:.2e} "
                         f"{run_audio / dt:.0f}x realtime")
                run_loss, run_n, run_audio, win_start = 0.0, 0, 0.0, time.time()

            elapsed_h = (time.time() - session_start) / 3600
            state["train_hours"] = hours_at_start + elapsed_h
            if (t["max_steps"] and state["step"] >= t["max_steps"]) or \
               (t["max_hours"] and elapsed_h >= t["max_hours"]):
                stop_now = True
                break
            if (time.time() - last_ckpt_time) / 60 >= t["checkpoint_every_minutes"]:
                save_last()
                last_ckpt_time = time.time()
                log.info(f"checkpoint saved (step {state['step']})")

        if stop_now and state["batch_in_epoch"] < len(batches):
            save_last()
            status = "stopped (step/time limit) - resume to continue"
            log.info(f"Stopped at step {state['step']} mid-epoch; saved {out / 'last.pt'}")
            break

        # ---- end of epoch: validate ----------------------------------------
        epoch_loss = ep_loss / ep_n if ep_n else None
        res = evaluate(model, val_loader, tok, device, use_amp, ctc, t["val_examples"])
        improved = stopper.step(res["wer"])
        if improved:
            model.save(out / "best_model.pt", vocab=tok.id_to_char[1:], epoch=epoch + 1,
                       step=state["step"], wer=res["wer"], cer=res["cer"])
        row = {"epoch": epoch + 1, "step": state["step"],
               "train_loss": round(epoch_loss, 4) if epoch_loss is not None else "",
               "val_loss": round(res["val_loss"], 4), "wer": round(res["wer"], 4),
               "cer": round(res["cer"], 4), "lr": scheduler.get_last_lr()[0],
               "epoch_minutes": round((time.time() - epoch_start) / 60, 2),
               "best": improved}
        state["history"].append(row)
        log.info(f"== epoch {epoch + 1}: val_loss {res['val_loss']:.4f} WER {res['wer']:.2%} "
                 f"CER {res['cer']:.2%}{'  (new best, saved)' if improved else ''}")
        for ref, hyp in res["examples"]:
            log.info(f"   REF: {ref}\n            HYP: {hyp}")
        write_history(out / "history.csv", state["history"])

        state["epoch"] += 1
        state["batch_in_epoch"] = 0
        save_last()
        last_ckpt_time = time.time()

        if stopper.should_stop:
            status = f"early stopped (no WER improvement for {stopper.patience} epochs)"
            log.info(status)
            break
        if stop_now:
            status = "stopped (step/time limit) - resume to continue"
            break

    best = None if math.isinf(stopper.best) else stopper.best   # inf = never validated
    summary = {"status": status, "epochs_done": state["epoch"], "steps": state["step"],
               "best_wer": best, "skipped_batches": state["skipped_batches"],
               "train_hours": round(state["train_hours"], 3), "output_dir": str(out),
               "history": state["history"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                      encoding="utf-8")
    log.info(f"Done: {status}. Best WER "
             f"{'n/a (no validation yet)' if best is None else f'{best:.2%}'}. Output: {out}")
    return summary


def write_history(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_best_model(path, map_location="cpu"):
    return SpeechRecognizer.load(path, map_location=map_location)
