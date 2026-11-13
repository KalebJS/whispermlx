import numpy as np
import pandas as pd
import torch

from whispermlx.schema import ProgressCallback

class DiarizationPipeline:
    model: object

    def __init__(
        self,
        model_name: str | None = ...,
        token: str | None = ...,
        device: str | torch.device | None = ...,
        cache_dir: str | None = ...,
    ) -> None: ...
    def __call__(
        self,
        audio: str | np.ndarray,
        num_speakers: int | None = ...,
        min_speakers: int | None = ...,
        max_speakers: int | None = ...,
        return_embeddings: bool = ...,
        progress_callback: ProgressCallback = ...,
    ) -> tuple[pd.DataFrame, dict[str, list[float]] | None] | pd.DataFrame: ...
