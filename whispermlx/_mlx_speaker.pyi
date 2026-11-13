from typing import Any

import numpy as np

class SpeakerEmbeddingModel:
    resnet: Any
    weights_path: str

    def __init__(self, weights_path: str | None = ...) -> None: ...
    def compute_fbank(self, wav: np.ndarray) -> Any: ...
    def __call__(self, wav: np.ndarray) -> np.ndarray: ...

def get_speaker_embeddings(
    wav: np.ndarray,
    diarize_df: Any,
    model: SpeakerEmbeddingModel | None = ...,
    max_seconds: float = ...,
) -> dict[str, list[float]]: ...
