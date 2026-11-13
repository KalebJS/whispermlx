from typing import Any

import numpy as np

SAMPLE_RATE: int
N_FFT: int
HOP_LENGTH: int
CHUNK_LENGTH: int
N_SAMPLES: int
N_FRAMES: int
N_SAMPLES_PER_TOKEN: int
FRAMES_PER_SECOND: int
TOKENS_PER_SECOND: int

def load_audio(file: str, sr: int = ...) -> np.ndarray: ...
def _as_mono_float32(audio: Any) -> np.ndarray: ...
def pad_or_trim(array: Any, length: int = ..., *, axis: int = ...) -> Any: ...
def mel_filters(device: Any, n_mels: int) -> Any: ...
def log_mel_spectrogram(
    audio: Any,
    n_mels: int,
    padding: int = ...,
    device: Any = ...,
) -> Any: ...
