"""MLX WeSpeaker ResNet34 speaker embeddings.

Ports the WeSpeaker ResNet34 / temporal-statistics-pooling speaker embedding
model (https://github.com/wenet-e2e/wespeaker, Apache-2.0) to MLX.


The architecture follows pyannote.audio's ``WeSpeakerResNet34`` reference
(``pyannote/audio/models/embedding/wespeaker``, MIT), which is what
``pyannote/wespeaker-voxceleb-resnet34-LM`` ships. Only the converted
``weights.npz`` from ``mlx-community/wespeaker-voxceleb-resnet34-LM`` is used —
the Python file published in that repo computes temporal statistics pooling in
the wrong layout (it interleaves mean/std per frequency and uses the population
standard deviation), which produces embeddings with ~0 cosine similarity to the
reference model.

The vectors produced here are comparable to pyannote's (cosine ~0.99 for the
shipped fbank features) but not byte-identical.
"""

from __future__ import annotations

import re

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import hf_hub_download
from mlx_audio.dsp import get_mel_banks_kaldi

from whispermlx.audio import SAMPLE_RATE
from whispermlx.audio import _as_mono_float32
from whispermlx.log_utils import get_logger

logger = get_logger(__name__)

DEFAULT_WEIGHTS_REPO = "mlx-community/wespeaker-voxceleb-resnet34-LM"
DEFAULT_WEIGHTS_FILE = "weights.npz"

NUM_MELS = 80
EMBED_DIM = 256
M_CHANNELS = 32
NUM_BLOCKS = (3, 4, 6, 3)

_WIN_LEN = 400  # 25 ms at 16 kHz
_WIN_INC = 160  # 10 ms at 16 kHz
# pyannote scales waveforms by 1 << 15 before extracting Kaldi fbank features.
_WAVEFORM_SCALE = float(1 << 15)
# Skip speakers with less usable audio than this; a single short frame produces
# a meaningless embedding and can make the pooling variance collapse.
MIN_SPEAKER_SECONDS = 0.25
DEFAULT_MAX_SECONDS = 30.0


class BasicBlock(nn.Module):
    """Two 3x3 convolutions plus a residual shortcut."""

    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm(out_channels)

        self.use_shortcut = stride != 1 or in_channels != out_channels * self.expansion
        if self.use_shortcut:
            self.shortcut_conv = nn.Conv2d(
                in_channels,
                out_channels * self.expansion,
                kernel_size=1,
                stride=stride,
                bias=False,
            )
            self.shortcut_bn = nn.BatchNorm(out_channels * self.expansion)

    def __call__(self, x: mx.array) -> mx.array:
        identity = x
        out = nn.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_shortcut:
            identity = self.shortcut_bn(self.shortcut_conv(identity))
        return nn.relu(out + identity)


class TemporalStatisticsPooling(nn.Module):
    """Mean + unbiased standard deviation over time.

    Input is ``(batch, freq, time, channels)`` (MLX NHWC layout after layer4).
    WeSpeaker's ``StatsPool`` flattens ``(channel, freq)`` and concatenates all
    means followed by all standard deviations, using the unbiased estimator.
    Preserving that order matters: a different flatten order yields vectors
    that do not correlate with the reference model at all.
    """

    def __call__(self, x: mx.array) -> mx.array:
        batch = x.shape[0]
        n = x.shape[2]
        mean = mx.mean(x, axis=2).transpose(0, 2, 1)  # (B, C, F)
        var = mx.var(x, axis=2) * n / (n - 1)  # unbiased (correction=1)
        std = mx.sqrt(var + 1e-7).transpose(0, 2, 1)  # (B, C, F)
        return mx.concatenate([mean.reshape(batch, -1), std.reshape(batch, -1)], axis=-1)


def _make_layer(in_channels: int, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
    layers = [BasicBlock(in_channels, out_channels, stride)]
    layers += [BasicBlock(out_channels, out_channels, 1) for _ in range(num_blocks - 1)]
    return nn.Sequential(*layers)


class ResNet34Embedding(nn.Module):
    """WeSpeaker ResNet34 with temporal statistics pooling and a linear head."""

    def __init__(self, feat_dim: int = NUM_MELS, embed_dim: int = EMBED_DIM):
        super().__init__()
        # MLX conv weights are (out, kh, kw, in) and activations are NHWC.
        self.conv1 = nn.Conv2d(1, M_CHANNELS, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm(M_CHANNELS)

        channels = [M_CHANNELS, M_CHANNELS * 2, M_CHANNELS * 4, M_CHANNELS * 8]
        in_channels = M_CHANNELS
        for idx, (out, blocks) in enumerate(zip(channels, NUM_BLOCKS, strict=True), start=1):
            stride = 1 if idx == 1 else 2
            setattr(self, f"layer{idx}", _make_layer(in_channels, out, blocks, stride))
            in_channels = out

        stats_dim = (feat_dim // 8) * M_CHANNELS * 8
        self.pool = TemporalStatisticsPooling()
        self.fc = nn.Linear(stats_dim * 2, embed_dim)

    def __call__(self, fbank: mx.array) -> mx.array:
        # (batch, time, freq) -> (batch, freq, time, channels)
        x = fbank.transpose(0, 2, 1)[..., None]
        x = nn.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(self.pool(x))

    @property
    def embed_dim(self) -> int:
        return self.fc.weight.shape[0]


def _strided_frames(waveform: mx.array, window_size: int, window_shift: int) -> mx.array:
    """Kaldi ``snip_edges=True`` framing: full frames only."""
    num_samples = waveform.shape[0]
    if num_samples < window_size:
        return mx.zeros((0, window_size), dtype=waveform.dtype)
    num_frames = 1 + (num_samples - window_size) // window_shift
    return mx.as_strided(waveform, shape=(num_frames, window_size), strides=(window_shift, 1))


def _kaldi_fbank(waveform: mx.array) -> mx.array:
    """Exact port of ``torchaudio.compliance.kaldi.fbank`` used by pyannote.

    ``mlx_audio.dsp.compute_fbank_kaldi`` differs in two details that change the
    log-mel values — it keeps the first sample of each frame during preemphasis
    instead of scaling it by ``1 - preemphasis``, and it floors at ``1e-8``
    instead of float32 epsilon. With those fixed the features match torchaudio
    to float32 precision.
    """
    window_size = _WIN_LEN
    padded_size = 1 << (window_size - 1).bit_length()

    frames = _strided_frames(waveform, window_size, _WIN_INC)
    if frames.shape[0] == 0:
        return mx.zeros((0, NUM_MELS), dtype=mx.float32)

    # remove_dc_offset: subtract each frame's mean
    frames = frames - mx.mean(frames, axis=1, keepdims=True)
    # preemphasis with replicate padding: x[j] - a*x[max(0, j-1)]
    shifted = mx.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - 0.97 * shifted
    # hamming window (periodic=False)
    n = mx.arange(window_size, dtype=mx.float32)
    window = 0.54 - 0.46 * mx.cos(2 * mx.pi * n / (window_size - 1))
    frames = frames * window
    if padded_size != window_size:
        frames = mx.pad(frames, [(0, 0), (0, padded_size - window_size)])

    spectrum = mx.abs(mx.fft.rfft(frames, n=padded_size, axis=1)) ** 2
    bins, _ = get_mel_banks_kaldi(
        num_bins=NUM_MELS,
        window_length_padded=padded_size,
        sample_freq=float(SAMPLE_RATE),
        low_freq=20.0,
        high_freq=0.0,
    )
    bins = mx.pad(bins, [(0, 0), (0, 1)])
    mel = mx.matmul(spectrum, bins.T)
    epsilon = float(np.finfo(np.float32).eps)
    return mx.log(mx.maximum(mel, epsilon))


_SHORTCUT_RE = re.compile(r"^(layer\d+)\.(\d+)\.")
_SHORTCUTS = {
    "shortcut.0.": "shortcut_conv.",
    "shortcut.1.": "shortcut_bn.",
}


def _remap_key(key: str) -> str:
    """Map converted ``weights.npz`` names onto this module's parameter names."""
    if not key.startswith("resnet."):
        return key
    key = key[len("resnet.") :]
    key = key.replace("seg_1.", "fc.")
    for old, new in _SHORTCUTS.items():
        key = key.replace(old, new)
    return _SHORTCUT_RE.sub(r"\1.layers.\2.", key)


class SpeakerEmbeddingModel:
    """256-d WeSpeaker speaker embedding extractor running on MLX.

    Weights are downloaded from Hugging Face on first use (about 25 MB) and
    cached like any other model. Pass ``weights_path`` to load a local
    ``weights.npz`` instead.
    """

    def __init__(self, weights_path: str | None = None):
        self.resnet = ResNet34Embedding()
        path = weights_path or hf_hub_download(
            repo_id=DEFAULT_WEIGHTS_REPO,
            filename=DEFAULT_WEIGHTS_FILE,
        )
        weights = mx.load(str(path))
        remapped = {_remap_key(key): value for key, value in weights.items()}
        # strict=True validates that every parameter is present and shaped right.
        self.resnet.load_weights(list(remapped.items()), strict=True)
        mx.eval(self.resnet.parameters())
        self.resnet.eval()
        self.weights_path = path

    def compute_fbank(self, wav: np.ndarray) -> mx.array:
        """Kaldi fbank + per-utterance mean centering, matching pyannote."""
        waveform = mx.array(_as_mono_float32(wav) * _WAVEFORM_SCALE, dtype=mx.float32)
        fbank = _kaldi_fbank(waveform)
        if fbank.shape[0] == 0:
            return fbank
        return fbank - fbank.mean(axis=0, keepdims=True)

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        """Return an L2-normalized 256-d embedding for a mono 16 kHz waveform."""
        fbank = self.compute_fbank(wav)
        if fbank.shape[0] == 0:
            raise ValueError("Audio is too short to extract speaker embeddings")
        emb = self.resnet(fbank[None])[0]
        emb = emb / mx.linalg.norm(emb)
        return np.asarray(emb, dtype=np.float32)


def get_speaker_embeddings(
    wav: np.ndarray,
    diarize_df,
    model: SpeakerEmbeddingModel | None = None,
    max_seconds: float = DEFAULT_MAX_SECONDS,
) -> dict[str, list[float]]:
    """Compute one embedding per speaker from diarization segments.

    For each speaker the longest segments are concatenated (in descending
    duration order) until ``max_seconds`` of audio is collected. Speakers with
    less than ``MIN_SPEAKER_SECONDS`` of usable audio are skipped.

    The embedding model is only instantiated when at least one speaker has
    enough audio, so requesting embeddings is what triggers the weight download.
    """
    wav = _as_mono_float32(wav)
    embeddings: dict[str, list[float]] = {}
    if diarize_df is None or len(diarize_df) == 0 or wav.size == 0:
        return embeddings

    for label, rows in diarize_df.groupby("speaker"):
        spans = [(float(row["start"]), float(row["end"])) for _, row in rows.iterrows()]
        spans.sort(key=lambda span: span[1] - span[0], reverse=True)

        chunks: list[np.ndarray] = []
        total = 0.0
        for start, end in spans:
            if total >= max_seconds:
                break
            f1 = max(0, int(start * SAMPLE_RATE))
            f2 = min(len(wav), int(end * SAMPLE_RATE))
            if f2 <= f1:
                continue
            take = min(f2 - f1, int((max_seconds - total) * SAMPLE_RATE))
            if take <= 0:
                continue
            chunks.append(wav[f1 : f1 + take])
            total += take / SAMPLE_RATE

        if total < MIN_SPEAKER_SECONDS or not chunks:
            logger.debug("Skipping speaker %s: only %.2fs of usable audio", label, total)
            continue

        if model is None:
            model = SpeakerEmbeddingModel()

        clip = np.concatenate(chunks)
        embeddings[str(label)] = model(clip).astype(np.float32).tolist()

    return embeddings
