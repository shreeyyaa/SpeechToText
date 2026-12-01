"""Dataset, batching and collation for CTC training.

Memory-friendly by design:
  * Only paths, durations and texts are kept in RAM (not audio or features).
  * __getitem__ returns the raw 16 kHz waveform + target ids; log-Mel features
    are computed later on the whole batch, on GPU when available
    (see src/features.py).
  * DurationBatchSampler groups clips of similar length and caps the padded
    audio seconds per batch, so a batch of long clips cannot run out of GPU
    memory and short clips are not padded to 20 s.
"""

import csv
import random

import torch
from torch.utils.data import Dataset, Sampler

from src.audio_utils import load_audio
from src.features import normalize_waveform


def read_manifest(path, max_duration=None):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if max_duration is not None:
        rows = [r for r in rows if float(r["duration"]) <= max_duration]
    return rows


class SpeechDataset(Dataset):
    def __init__(self, manifest_path, tokenizer, max_duration=None,
                 normalize_audio=True):
        rows = read_manifest(manifest_path, max_duration)
        if not rows:
            raise ValueError(f"no usable rows in {manifest_path}")
        self.paths = [r["audio_path"] for r in rows]
        self.durations = [float(r["duration"]) for r in rows]
        self.texts = [r["text"] for r in rows]
        self.utt_ids = [r["utt_id"] for r in rows]
        self.tokenizer = tokenizer
        self.normalize_audio = normalize_audio

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        wav = load_audio(self.paths[idx])                 # (T,) float32, 16 kHz mono
        if self.normalize_audio:
            wav = normalize_waveform(wav)
        ids = torch.tensor(self.tokenizer.encode(self.texts[idx]), dtype=torch.long)
        return wav, ids


def collate_batch(batch):
    """List of (wav, ids) -> padded batch dict (padding value 0)."""
    wavs, targets = zip(*batch)
    audio_lengths = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
    target_lengths = torch.tensor([t.numel() for t in targets], dtype=torch.long)
    audio = torch.zeros(len(wavs), int(audio_lengths.max()))
    tgt = torch.zeros(len(targets), int(target_lengths.max()), dtype=torch.long)
    for i, (w, t) in enumerate(zip(wavs, targets)):
        audio[i, :w.numel()] = w
        tgt[i, :t.numel()] = t
    return {"audio": audio, "audio_lengths": audio_lengths,
            "targets": tgt, "target_lengths": target_lengths}


class DurationBatchSampler(Sampler):
    """Batches of similar-length clips, capped by padded seconds per batch.

    Cost of a batch = len(batch) * longest clip (that is what padding costs).
    Batch order is shuffled each epoch (call set_epoch); with shuffle=True
    clips are also lightly shuffled within similar-length neighbourhoods so
    batches differ between epochs.
    """

    def __init__(self, durations, max_batch_seconds=200.0, max_batch_size=64,
                 shuffle=True, seed=0):
        self.durations = list(durations)
        self.max_batch_seconds = max_batch_seconds
        self.max_batch_size = max_batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        too_long = [d for d in self.durations if d > max_batch_seconds]
        if too_long:
            raise ValueError(f"{len(too_long)} clips longer than max_batch_seconds")

    def set_epoch(self, epoch):
        self.epoch = epoch

    def batches_for_epoch(self, epoch, sort_ascending=False):
        """Deterministic batch list for an epoch (same epoch -> same batches,
        which is what makes mid-epoch resume exact). sort_ascending=True gives
        shortest-first order without shuffling (SortaGrad, first epoch)."""
        self.epoch = epoch
        batches = self._batches()
        if sort_ascending:
            batches.sort(key=lambda b: max(self.durations[i] for i in b))
        return batches

    def _batches(self):
        rng = random.Random(self.seed + self.epoch)
        # Sort by duration with a small random jitter -> different batches each epoch.
        jitter = (lambda: rng.uniform(0, 0.5)) if self.shuffle else (lambda: 0.0)
        order = sorted(range(len(self.durations)),
                       key=lambda i: self.durations[i] + jitter())
        batches, cur, cur_max = [], [], 0.0
        for i in order:
            d = self.durations[i]
            new_max = max(cur_max, d)
            if cur and (new_max * (len(cur) + 1) > self.max_batch_seconds
                        or len(cur) >= self.max_batch_size):
                batches.append(cur)
                cur, new_max = [], d
            cur.append(i)
            cur_max = new_max
        if cur:
            batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return len(self._batches())
