"""Small CNN + BiGRU + CTC speech recognizer, built from scratch.

    audio (B, samples) 16 kHz
      -> LogMelFeatures            (B, 80, T)        100 frames/s, normalized
      -> SpecAugment               training only
      -> ConvSubsampler            (B, T/4, 640)     2 x Conv2d stride 2 = exactly 4x
      -> Linear + LayerNorm        (B, T/4, 256)
      -> BiGRUEncoder x5           (B, T/4, 384)     packed sequences, residual
      -> Linear                    (B, T/4, 29)      log-probabilities for CTC

All weights are randomly initialized (reset_parameters). Nothing is loaded
from any pretrained model.

Padding is handled everywhere with lengths, so a clip gives the same output
alone or inside a padded batch (in eval mode).
"""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.features import LogMelFeatures, SpecAugment


@dataclass
class ModelConfig:
    sample_rate: int = 16000
    n_mels: int = 80
    vocab_size: int = 29
    vocab_path: str = "configs/vocab_en.json"
    conv_channels: int = 32
    proj_dim: int = 256
    rnn_hidden: int = 192
    rnn_layers: int = 5
    dropout: float = 0.1
    freq_masks: int = 2
    freq_width: int = 27
    time_masks: int = 2
    time_width: int = 40
    time_ratio: float = 0.05

    @classmethod
    def from_yaml(cls, path):
        import yaml
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["model"]
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self):
        return asdict(self)


def conv_out_length(length):
    """Length after Conv(kernel 3, stride 2, padding 1)."""
    return (length - 1) // 2 + 1


def mask_time(x, lengths, time_dim):
    """Zero all positions at or beyond `lengths` along `time_dim`."""
    t = torch.arange(x.size(time_dim), device=x.device)
    mask = t[None, :] < lengths[:, None]                     # (B, T)
    shape = [x.size(0)] + [1] * (x.dim() - 1)
    shape[time_dim] = x.size(time_dim)
    return x * mask.view(shape).to(x.dtype)


class ConvSubsampler(nn.Module):
    """Two Conv2d(3x3, stride 2) layers over (time, frequency).

    Time:      T -> ceil(T/2) -> ceil(T/4)   (exactly 4x)
    Frequency: 80 -> 40 -> 20
    Positions beyond each clip's length are zeroed after every conv so
    padding never leaks into real frames.
    """

    def __init__(self, n_mels, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
        self.act = nn.GELU()
        self.out_freq = conv_out_length(conv_out_length(n_mels))
        self.out_dim = channels * self.out_freq

    @staticmethod
    def output_lengths(lengths):
        return conv_out_length(conv_out_length(lengths))

    def forward(self, feats, lengths):
        x = feats.transpose(1, 2).unsqueeze(1)               # (B, 1, T, F)
        l1 = conv_out_length(lengths)
        x = mask_time(self.act(self.conv1(x)), l1, time_dim=2)
        l2 = conv_out_length(l1)
        x = mask_time(self.act(self.conv2(x)), l2, time_dim=2)
        b, c, t, f = x.shape
        return x.permute(0, 2, 1, 3).reshape(b, t, c * f), l2   # (B, T/4, C*F)


class BiGRUEncoder(nn.Module):
    """Stack of single-layer bidirectional GRUs.

    Each layer: packed BiGRU -> (+ residual from layer 2 on) -> LayerNorm -> Dropout.
    Packing makes the backward direction start at each clip's real end, not
    at the padding.
    """

    def __init__(self, input_dim, hidden, num_layers, dropout):
        super().__init__()
        self.grus = nn.ModuleList(
            nn.GRU(input_dim if i == 0 else 2 * hidden, hidden,
                   batch_first=True, bidirectional=True)
            for i in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(2 * hidden) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.out_dim = 2 * hidden

    def forward(self, x, lengths):
        cpu_lengths = lengths.cpu()
        for i, (gru, norm) in enumerate(zip(self.grus, self.norms)):
            packed = pack_padded_sequence(x, cpu_lengths, batch_first=True,
                                          enforce_sorted=False)
            out, _ = gru(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
            if i > 0:
                out = out + x
            x = self.dropout(norm(out))
        return x


class SpeechRecognizer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.features = LogMelFeatures(sample_rate=cfg.sample_rate, n_mels=cfg.n_mels)
        self.specaug = SpecAugment(cfg.freq_masks, cfg.freq_width, cfg.time_masks,
                                   cfg.time_width, cfg.time_ratio)
        self.subsample = ConvSubsampler(cfg.n_mels, cfg.conv_channels)
        self.proj = nn.Sequential(
            nn.Linear(self.subsample.out_dim, cfg.proj_dim),
            nn.LayerNorm(cfg.proj_dim),
            nn.Dropout(cfg.dropout))
        self.encoder = BiGRUEncoder(cfg.proj_dim, cfg.rnn_hidden, cfg.rnn_layers,
                                    cfg.dropout)
        self.head = nn.Linear(self.encoder.out_dim, cfg.vocab_size)
        self.reset_parameters()

    # ---- initialization ---------------------------------------------------
    def reset_parameters(self):
        """Random initialization of every trainable weight."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRU):
                h = m.hidden_size
                for name, p in m.named_parameters():
                    if "bias" in name:
                        nn.init.zeros_(p)
                    else:                     # init each of the 3 gates separately
                        init = nn.init.orthogonal_ if "weight_hh" in name else nn.init.xavier_uniform_
                        for g in range(3):
                            init(p.data[g * h:(g + 1) * h])

    # ---- forward ------------------------------------------------------------
    def output_lengths(self, feat_lengths):
        return ConvSubsampler.output_lengths(feat_lengths)

    def forward_features(self, feats, feat_lengths):
        """feats (B, n_mels, T) normalized log-Mel -> (log_probs (B, T/4, V), lengths)."""
        if self.training:
            feats = self.specaug(feats, feat_lengths)
        x, lengths = self.subsample(feats, feat_lengths)
        x = self.proj(x)
        x = self.encoder(x, lengths)
        logits = self.head(x)
        # float32 log_softmax: stable for CTC even under mixed precision
        return logits.float().log_softmax(dim=-1), lengths

    def forward(self, audio, audio_lengths=None):
        """audio (B, samples) or (samples,) at 16 kHz -> (log_probs, lengths)."""
        feats, feat_lengths = self.features(audio, audio_lengths)
        return self.forward_features(feats, feat_lengths)

    # ---- utilities ----------------------------------------------------------
    def num_parameters(self, trainable_only=True):
        return sum(p.numel() for p in self.parameters()
                   if p.requires_grad or not trainable_only)

    @torch.no_grad()
    def transcribe(self, audio, tokenizer, audio_lengths=None):
        """Greedy CTC transcription of one clip or a batch."""
        was_training = self.training
        self.eval()
        log_probs, lengths = self(audio, audio_lengths)
        self.train(was_training)
        return tokenizer.greedy_decode(log_probs, lengths)

    def save(self, path, **extra):
        torch.save({"config": self.cfg.to_dict(), "state_dict": self.state_dict(),
                    **extra}, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(ModelConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
        return model


def build_model(config_path="configs/model_small.yaml", project_root=None):
    """Build a randomly initialized model and check it against the vocabulary."""
    from src.tokenizer import CharTokenizer
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    cfg = ModelConfig.from_yaml(root / config_path)
    tok = CharTokenizer.load(root / cfg.vocab_path)
    if tok.vocab_size != cfg.vocab_size:
        raise ValueError(f"vocab_size {cfg.vocab_size} != tokenizer size {tok.vocab_size}")
    return SpeechRecognizer(cfg), tok
