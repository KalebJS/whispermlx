from typing import Any

import numpy as np
import pandas as pd

from whispermlx.schema import ProgressCallback

DEFAULT_DIARIZE_MODEL: str
STREAM_MERGE_GAP: float

class MLXDiarizationPipeline:
    model_name: str
    threshold: float
    device: str | None
    model: Any

    def __init__(
        self,
        model_name: str | None = ...,
        token: str | None = ...,
        device: str | None = ...,
        cache_dir: str | None = ...,
        threshold: float = ...,
    ) -> None: ...
    def __call__(
        self,
        audio: str | np.ndarray,
        num_speakers: int | None = ...,
        min_speakers: int | None = ...,
        max_speakers: int | None = ...,
        return_embeddings: bool = ...,
        progress_callback: ProgressCallback = ...,
    ) -> tuple[pd.DataFrame, dict[str, list[float]]] | pd.DataFrame: ...
