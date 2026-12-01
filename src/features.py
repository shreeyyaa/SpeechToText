"""Audio features: waveform normalization, 80-band log-Mel, SpecAugment.

Design for low memory and Kaggle GPU training:
  * The DataLoader only loads raw waveforms (small, no feature cache on disk).
  * LogMelFeatures is an nn.Module that runs on a whole padded batch on the
    same device as the model (GPU on Kaggle, CPU locally) - `.to(device)`.
  * Features are always computed in float32 (autocast disabled inside), so
    mixed-precision training cannot overflow the power spectrogram.
  * Padding is handled with lengths: normalization statistics use only real
    frames, and padded frames are set to 0.

Frame settings: 25 ms window (400 samples), 10 ms hop (160 samples) at 16 kHz.
"""

import torch
import torch.nn as nn
import torchaudio.transforms as T

SAMPLE_RATE = 16000
N_MELS = 80
N_FFT = 400        # 25 ms
WIN_LENGTH = 400   # 25 ms
HOP_LENGTH = 160   # 10 ms -> 100 frames per second
SILENCE_PEAK = 1e-4


def normalize_waveform(wav):
    """Remove DC offset and scale the peak to 1.0.

    Works on a single unpadded clip of shape (T,) or a batch of equal-length
    clips (..., T). Near-silent clips are not amplified (that would only boost
    noise).
    """
    wav = wav - wav.mean(dim=-1, keepdim=True)
    peak = wav.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak > SILENCE_PEAK, 1.0 / peak.clamp_min(SILENCE_PEAK),
                        torch.ones_like(peak))
    return wav * scale


def frame_lengths(num_samples, hop_length=HOP_LENGTH):
    """Number of STFT frames for a clip of num_samples (center=True)."""
    return num_samples // hop_length + 1


def lengths_to_mask(lengths, max_len):
    """(B,) lengths -> (B, max_len) bool mask, True on real frames."""
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


class LogMelFeatures(nn.Module):
    """Batch waveform (B, T) -> normalized log-Mel (B, n_mels, frames).

    Per-utterance mean/variance normalization is done per Mel band over the
    real (non-padded) frames of each clip, so loudness and channel differences
    between recordings are removed.
    """

    def __init__(self, sample_rate=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT,
                 win_length=WIN_LENGTH, hop_length=HOP_LENGTH,
                 normalize=True, log_eps=1e-6):
        super().__init__()
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.normalize = normalize
        self.log_eps = log_eps
        self.mel = T.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, win_length=win_length,
            hop_length=hop_length, n_mels=n_mels, f_min=0.0,
            f_max=sample_rate / 2, power=2.0, center=True,
            # Zero padding at the clip edges (not reflect): a clip then gives
            # exactly the same features alone (inference) as inside a
            # zero-padded batch (training), and very short inputs are allowed.
            pad_mode="constant")

    def frame_lengths(self, num_samples):
        return frame_lengths(num_samples, self.hop_length)

    def forward(self, wav, lengths=None):
        """wav: (B, T) or (T,) float. lengths: (B,) samples per clip or None.

        Returns (features (B, n_mels, F) float32, frame_lengths (B,) long).
        """
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if lengths is None:
            lengths = torch.full((wav.size(0),), wav.size(1), dtype=torch.long,
                                 device=wav.device)
        with torch.autocast(device_type=wav.device.type, enabled=False):
            spec = self.mel(wav.float())                     # (B, n_mels, F)
            spec = torch.log(spec + self.log_eps)
            flen = self.frame_lengths(lengths.to(spec.device)).clamp(max=spec.size(-1))
            mask = lengths_to_mask(flen, spec.size(-1)).unsqueeze(1)   # (B, 1, F)
            if self.normalize:
                m = mask.float()
                n = m.sum(-1, keepdim=True).clamp_min(1.0)
                mean = (spec * m).sum(-1, keepdim=True) / n
                var = (((spec - mean) * m) ** 2).sum(-1, keepdim=True) / n
                spec = (spec - mean) / (var.sqrt() + 1e-5)
            spec = spec.masked_fill(~mask, 0.0)
        return spec, flen


class SpecAugment(nn.Module):
    """Frequency and time masking (training only; identity in eval mode).

    Masks are filled with 0 (the mean after normalization) and time masks are
    placed only inside each clip's real frames. Fully vectorized - no Python
    loop over the batch, so it is cheap on GPU.
    """

    def __init__(self, freq_masks=2, freq_width=27, time_masks=2,
                 time_width=40, max_time_ratio=0.05):
        super().__init__()
        self.freq_masks, self.freq_width = freq_masks, freq_width
        self.time_masks, self.time_width = time_masks, time_width
        self.max_time_ratio = max_time_ratio

    @staticmethod
    def _band(starts, widths, size):
        ar = torch.arange(size, device=starts.device)[None, :]
        return (ar >= starts[:, None]) & (ar < (starts + widths)[:, None])

    def forward(self, x, lengths):
        if not self.training:
            return x
        b, n_freq, n_time = x.shape
        dev = x.device
        mask = torch.zeros(b, n_freq, n_time, dtype=torch.bool, device=dev)
        for _ in range(self.freq_masks):
            w = torch.randint(0, self.freq_width + 1, (b,), device=dev)
            f0 = (torch.rand(b, device=dev) * (n_freq - w + 1)).long()
            mask |= self._band(f0, w, n_freq)[:, :, None]
        max_w = torch.clamp((lengths.to(dev) * self.max_time_ratio).long(),
                            max=self.time_width)
        for _ in range(self.time_masks):
            w = (torch.rand(b, device=dev) * (max_w + 1)).long()
            t0 = (torch.rand(b, device=dev) * (lengths.to(dev) - w + 1).clamp_min(1)).long()
            mask |= self._band(t0, w, n_time)[:, None, :]
        return x.masked_fill(mask, 0.0)
