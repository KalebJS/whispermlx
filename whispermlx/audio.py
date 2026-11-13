import subprocess  # nosec B404
from typing import Any

import numpy as np

from whispermlx.utils import exact_div

# hard-coded audio hyperparameters
SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_LENGTH = 30
N_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE  # 480000 samples in a 30-second chunk
N_FRAMES = exact_div(N_SAMPLES, HOP_LENGTH)  # 3000 frames in a mel spectrogram input

N_SAMPLES_PER_TOKEN = HOP_LENGTH * 2  # the initial convolutions has stride 2
FRAMES_PER_SECOND = exact_div(SAMPLE_RATE, HOP_LENGTH)  # 10ms per audio frame
TOKENS_PER_SECOND = exact_div(SAMPLE_RATE, N_SAMPLES_PER_TOKEN)  # 20ms per audio token

# Symbols that now live in the optional torch module but are re-exported here for
# backwards compatibility. Importing them on demand keeps torch out of the
# default (torch-free) install.
_TORCH_EXPORTS = frozenset({"mel_filters", "pad_or_trim", "log_mel_spectrogram"})

_TORCH_HINT = (
    "This function requires PyTorch. Install the optional extra with:\n"
    "    pip install 'whispermlx[torch]'"
)


def load_audio(file: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Open an audio file and read as mono waveform, resampling as necessary

    Parameters
    ----------
    file: str
        The audio file to open

    sr: int
        The sample rate to resample the audio if necessary

    Returns
    -------
    A NumPy array containing the audio waveform, in float32 dtype.
    """
    try:
        # Launches a subprocess to decode audio while down-mixing and resampling as necessary.
        # Requires the ffmpeg CLI to be installed.
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-threads",
            "0",
            "-i",
            file,
            "-f",
            "s16le",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sr),
            "-",
        ]
        out = subprocess.run(cmd, capture_output=True, check=True).stdout  # nosec B603
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to load audio: {e.stderr.decode()}") from e

    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0


def _as_mono_float32(audio: Any) -> np.ndarray:
    """Coerce numpy arrays, MLX arrays or torch tensors to mono float32 numpy.

    Duck-typed so the default install never has to import torch.
    """
    if hasattr(audio, "detach") and hasattr(audio, "cpu") and hasattr(audio, "numpy"):
        # torch.Tensor
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def __getattr__(name: str):
    if name in _TORCH_EXPORTS:
        try:
            from whispermlx import _audio_torch
        except ImportError as e:  # pragma: no cover - depends on installed extras
            raise ImportError(_TORCH_HINT) from e
        return getattr(_audio_torch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
