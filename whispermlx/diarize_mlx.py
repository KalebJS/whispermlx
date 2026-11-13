"""MLX-native speaker diarization.

Defaults to ``mlx-community/Nemotron-3-Diarization`` (up to 8 speakers, 10 ms
resolution) and accepts any ``mlx-audio`` diarization model, including the
Sortformer variants. The returned DataFrame matches the pyannote backend
(``segment``, ``label``, ``speaker``, ``start``, ``end``), so
``assign_word_speakers`` needs no special casing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from mlx_audio.vad import load as _load_vad

from whispermlx.audio import SAMPLE_RATE
from whispermlx.audio import _as_mono_float32
from whispermlx.audio import load_audio
from whispermlx.diarize import Segment as SegmentX
from whispermlx.log_utils import get_logger
from whispermlx.schema import ProgressCallback

logger = get_logger(__name__)

DEFAULT_DIARIZE_MODEL = "mlx-community/Nemotron-3-Diarization"
# Merge neighbouring same-speaker turns separated by a shorter gap than this
# when streaming, so per-chunk segments look like one continuous turn.
STREAM_MERGE_GAP = 0.1


@dataclass
class _DiarizationSegment:
    start: float
    end: float
    speaker: int


def _merge_adjacent(segments, gap: float = STREAM_MERGE_GAP):
    """Merge adjacent same-speaker segments separated by less than ``gap``."""
    merged: list[_DiarizationSegment] = []
    for seg in sorted(segments, key=lambda s: (s.start, s.end)):
        if merged and seg.speaker == merged[-1].speaker and seg.start - merged[-1].end < gap:
            merged[-1].end = max(merged[-1].end, seg.end)
        else:
            merged.append(_DiarizationSegment(seg.start, seg.end, seg.speaker))
    return merged


class MLXDiarizationPipeline:
    """Speaker diarization on MLX through ``mlx-audio``."""

    def __init__(
        self,
        model_name: str | None = None,
        token: str | None = None,
        device: str | None = None,
        cache_dir: str | None = None,
        threshold: float = 0.5,
    ):
        self.model_name = model_name or DEFAULT_DIARIZE_MODEL
        self.threshold = threshold
        self.device = device

        if token is not None:
            logger.debug("The MLX diarization backend does not use Hugging Face tokens")
        if cache_dir is not None:
            logger.info(
                "The MLX diarization backend ignores cache_dir; set HF_HOME to "
                "change the Hugging Face cache location"
            )
        logger.info(f"Loading MLX diarization model: {self.model_name}")
        self.model = _load_vad(self.model_name)

    def _processed_seconds(self, result) -> float:
        state = getattr(result, "state", None)
        samples = getattr(state, "samples_received", None) if state is not None else None
        if samples is None:
            return 0.0
        return samples / SAMPLE_RATE

    def _generate_streaming(self, wav: np.ndarray, progress_callback: ProgressCallback):
        total_seconds = len(wav) / SAMPLE_RATE
        segments = []
        last_pct = 0.0
        for chunk in self.model.generate_stream(wav, threshold=self.threshold):
            segments.extend(chunk.segments)
            if total_seconds > 0:
                pct = min(99.0, 100.0 * self._processed_seconds(chunk) / total_seconds)
            else:
                pct = 99.0
            if pct > last_pct:
                last_pct = pct
                progress_callback(pct)
        progress_callback(100.0)
        return _merge_adjacent(segments)

    @staticmethod
    def _build_dataframe(segments) -> pd.DataFrame:
        rows = [
            SegmentX(segment.start, segment.end, f"SPEAKER_{segment.speaker:02d}")
            for segment in segments
        ]
        diarize_df = pd.DataFrame(rows, columns=["segment"])
        diarize_df["label"] = diarize_df["segment"].apply(lambda x: x.speaker)
        diarize_df["speaker"] = diarize_df["label"]
        diarize_df["start"] = diarize_df["segment"].apply(lambda x: x.start)
        diarize_df["end"] = diarize_df["segment"].apply(lambda x: x.end)
        return diarize_df

    @staticmethod
    def _limit_speakers(diarize_df: pd.DataFrame, max_speakers: int | None) -> pd.DataFrame:
        if max_speakers is None or len(diarize_df) == 0:
            return diarize_df
        durations = (
            diarize_df.assign(_duration=diarize_df["end"] - diarize_df["start"])
            .groupby("speaker")["_duration"]
            .sum()
            .sort_values(ascending=False)
        )
        keep = set(durations.index[:max_speakers])
        if len(keep) < len(durations):
            logger.info("Keeping the %d most active speakers out of %d", len(keep), len(durations))
        return diarize_df[diarize_df["speaker"].isin(keep)].reset_index(drop=True)

    def __call__(
        self,
        audio: str | np.ndarray,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        return_embeddings: bool = False,
        progress_callback: ProgressCallback = None,
    ) -> tuple[pd.DataFrame, dict[str, list[float]]] | pd.DataFrame:
        """Perform speaker diarization on audio.

        Args:
            audio: Path to audio file or a 16 kHz mono float32 array.
            num_speakers: Exact number of speakers. The MLX model has no speaker
                count hint, so this is ignored with a warning.
            min_speakers: Minimum number of speakers. Ignored with a warning.
            max_speakers: Keep only the N most active speakers.
            return_embeddings: Also return 256-d MLX WeSpeaker embeddings.
            progress_callback: Optional callable receiving a float (0-100).

        Returns:
            If return_embeddings is True:
                Tuple of (diarization dataframe, speaker embeddings dictionary)
            Otherwise:
                Just the diarization dataframe
        """
        if num_speakers is not None or min_speakers is not None:
            logger.warning(
                "The MLX diarization backend has no speaker-count hint; "
                "ignoring num_speakers/min_speakers. Use --max_speakers to cap the result."
            )

        if isinstance(audio, str):
            wav = load_audio(audio)
        else:
            wav = _as_mono_float32(audio)

        if progress_callback is not None:
            segments = self._generate_streaming(wav, progress_callback)
        else:
            output = self.model.generate(wav, threshold=self.threshold)
            segments = output.segments

        diarize_df = self._build_dataframe(segments)
        diarize_df = self._limit_speakers(diarize_df, max_speakers)

        if not return_embeddings:
            return diarize_df

        if len(diarize_df) == 0:
            return diarize_df, {}

        from whispermlx import _mlx_speaker

        speaker_embeddings = _mlx_speaker.get_speaker_embeddings(wav, diarize_df)
        return diarize_df, speaker_embeddings
