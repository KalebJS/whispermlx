from typing import Any

import numpy as np

def load_torch_align_model(
    model_name: str,
    hf_model_name: str,
    device: str,
    model_dir: str | None = ...,
    model_cache_only: bool = ...,
) -> tuple[Any, dict, str]: ...
def compute_emission(
    model: Any,
    model_type: str,
    waveform_segment: np.ndarray,
    device: str,
    original_length: int | None = ...,
) -> np.ndarray: ...
