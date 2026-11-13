from collections.abc import Mapping
from io import IOBase
from pathlib import Path
from typing import Any

import numpy as np

from whispermlx.diarize import Segment
from whispermlx.vads.vad import Vad

DEFAULT_VAD_MODEL: str

class MLXSilero(Vad):
    vad_onset: float
    chunk_size: int
    model_name: str
    model: Any

    def __init__(
        self,
        vad_onset: float,
        chunk_size: int = ...,
        model_name: str | None = ...,
        **kwargs: Any,
    ) -> None: ...
    def __call__(self, audio: Mapping[str, Any], **kwargs: Any) -> list[Segment]: ...
    @staticmethod
    def preprocess_audio(audio: Any) -> np.ndarray: ...
    @staticmethod
    def merge_chunks(
        segments_list: list[Segment],
        chunk_size: int,
        onset: float = ...,
        offset: float | None = ...,
    ) -> list[dict]: ...

AudioFile = str | Path | IOBase | Mapping
