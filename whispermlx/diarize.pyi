from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from whispermlx.schema import AlignedTranscriptionResult
from whispermlx.schema import TranscriptionResult

if TYPE_CHECKING:
    from whispermlx.diarize_pyannote import DiarizationPipeline as DiarizationPipeline

class IntervalTree:
    starts: np.ndarray
    ends: np.ndarray
    speakers: list[str]

    def __init__(self, intervals: list[tuple[float, float, str]]) -> None: ...
    def query(self, start: float, end: float) -> list[tuple[str, float]]: ...
    def find_nearest(self, time: float) -> str | None: ...

def assign_word_speakers(
    diarize_df: pd.DataFrame,
    transcript_result: AlignedTranscriptionResult | TranscriptionResult,
    speaker_embeddings: dict[str, list[float]] | None = ...,
    fill_nearest: bool = ...,
) -> AlignedTranscriptionResult | TranscriptionResult: ...

class Segment:
    start: int
    end: int
    speaker: str | None

    def __init__(self, start: int, end: int, speaker: str | None = ...) -> None: ...
