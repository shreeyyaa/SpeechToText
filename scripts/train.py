"""Train the speech recognizer from scratch.

Kaggle (full training):
    python scripts/train.py --config configs/train_kaggle.yaml

Kaggle quick pipeline check (a few minutes: 1 short epoch + validation).
--warmup-steps 20: the default 1000-step warmup is longer than this 66-step
run, so the learning rate would never get above ~1e-4.
    python scripts/train.py --config configs/train_kaggle.yaml --epochs 1 \\
        --limit-train 2000 --limit-val 300 --warmup-steps 20 \\
        --output-dir /kaggle/working/runs/smoke

Kaggle FAST training (1-2 h on a T4; measure speed first, then pick --epochs):
    python scripts/estimate_time.py --config configs/train_kaggle_fast.yaml --target-hours 1.5
    python scripts/train.py --config configs/train_kaggle_fast.yaml --epochs N

Local CPU smoke test on dev-clean (no real training):
    .\\.venv\\Scripts\\python.exe scripts\\train.py --config configs\\train_local_smoke.yaml

Resuming: re-running with the same --output-dir continues from its last.pt
automatically; or point --resume at any last.pt (e.g. from a previous Kaggle
session attached under /kaggle/input).
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.train import load_config, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="path to a last.pt checkpoint")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    ap.add_argument("--output-dir")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--lr", type=float, help="peak learning rate")
    ap.add_argument("--warmup-steps", type=int,
                    help="LR warmup steps (keep it well below the run length)")
    ap.add_argument("--train-manifest")
    ap.add_argument("--val-manifest")
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--train-hours", type=float,
                    help="random subset of the training data with about this many hours")
    ap.add_argument("--limit-train", type=int, help="use only N training utterances (quick checks)")
    ap.add_argument("--limit-val", type=int, help="use only N validation utterances")
    ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args()

    training = {k: v for k, v in {
        "output_dir": a.output_dir, "epochs": a.epochs, "max_steps": a.max_steps,
        "max_hours": a.max_hours, "lr": a.lr, "warmup_steps": a.warmup_steps,
        "amp": False if a.no_amp else None}.items() if v is not None}
    data = {k: v for k, v in {
        "train_manifest": a.train_manifest, "val_manifest": a.val_manifest,
        "num_workers": a.num_workers, "train_hours": a.train_hours,
        "limit_train": a.limit_train,
        "limit_val": a.limit_val}.items() if v is not None}
    cfg = load_config(a.config, {"training": training, "data": data})

    summary = train(cfg, resume=a.resume, device=a.device)
    summary.pop("history")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
