from typing import Any

def pad_or_trim(array: Any, length: int = ..., *, axis: int = ...) -> Any: ...
def mel_filters(device: Any, n_mels: int) -> Any: ...
def log_mel_spectrogram(
    audio: Any,
    n_mels: int,
    padding: int = ...,
    device: Any = ...,
) -> Any: ...
