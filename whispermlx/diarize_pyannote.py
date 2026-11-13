"""pyannote-audio speaker diarization backend (requires the ``[torch]`` extra)."""

import numpy as np
import pandas as pd
import torch
from pyannote.audio import Pipeline

from whispermlx.audio import SAMPLE_RATE
from whispermlx.audio import load_audio
from whispermlx.log_utils import get_logger
from whispermlx.schema import ProgressCallback

logger = get_logger(__name__)


class DiarizationPipeline:
    def __init__(
        self,
        model_name=None,
        token=None,
        device: str | torch.device | None = "mps",
        cache_dir=None,
    ):
        if isinstance(device, str):
            device = torch.device(device)
        model_config = model_name or "pyannote/speaker-diarization-community-1"
        logger.info(f"Loading diarization model: {model_config}")
        self.model = Pipeline.from_pretrained(model_config, token=token, cache_dir=cache_dir).to(
            device
        )

    def __call__(
        self,
        audio: str | np.ndarray,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        return_embeddings: bool = False,
        progress_callback: ProgressCallback = None,
    ) -> tuple[pd.DataFrame, dict[str, list[float]] | None] | pd.DataFrame:
        """
        Perform speaker diarization on audio.

        Args:
            audio: Path to audio file or audio array
            num_speakers: Exact number of speakers (if known)
            min_speakers: Minimum number of speakers to detect
            max_speakers: Maximum number of speakers to detect
            return_embeddings: Whether to return speaker embeddings
            progress_callback: Optional callable receiving a float (0-100) with progress percentage

        Returns:
            If return_embeddings is True:
                Tuple of (diarization dataframe, speaker embeddings dictionary)
            Otherwise:
                Just the diarization dataframe
        """
        if isinstance(audio, str):
            audio = load_audio(audio)
        audio_data = {"waveform": torch.from_numpy(audio[None, :]), "sample_rate": SAMPLE_RATE}

        hook = None
        if progress_callback is not None:
            # pyannote's diarization has two progress-trackable steps, each with
            # its own completed/total counter that resets between steps. Map each
            # step into a sub-range so progress is monotonic and meaningful.
            _STEP_RANGES = {
                "segmentation": (0.0, 50.0),
                "embeddings": (50.0, 99.0),
            }
            last_pct = [0.0]

            def hook(step_name, step_artifact, file=None, total=None, completed=None):
                if total is not None and completed is not None and total > 0:
                    offset, end = _STEP_RANGES.get(step_name, (0.0, 99.0))
                    pct = offset + min(completed / total, 1.0) * (end - offset)
                    if pct > last_pct[0]:
                        last_pct[0] = pct
                        progress_callback(pct)

        output = self.model(
            audio_data,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            **({"hook": hook} if hook is not None else {}),
        )

        if progress_callback is not None:
            progress_callback(100.0)

        diarization = output.speaker_diarization
        embeddings = output.speaker_embeddings if return_embeddings else None

        diarize_df = pd.DataFrame(
            diarization.itertracks(yield_label=True), columns=["segment", "label", "speaker"]
        )
        diarize_df["start"] = diarize_df["segment"].apply(lambda x: x.start)
        diarize_df["end"] = diarize_df["segment"].apply(lambda x: x.end)

        if return_embeddings and embeddings is not None:
            speaker_embeddings = {
                speaker: embeddings[s].tolist() for s, speaker in enumerate(diarization.labels())
            }
            return diarize_df, speaker_embeddings

        # For backwards compatibility
        if return_embeddings:
            return diarize_df, None
        else:
            return diarize_df
