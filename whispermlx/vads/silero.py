from collections.abc import Mapping
from io import IOBase
from pathlib import Path

import torch

from whispermlx.diarize import Segment as SegmentX
from whispermlx.log_utils import get_logger
from whispermlx.platform_utils import require_supported_platform
from whispermlx.vads.vad import Vad

logger = get_logger(__name__)

AudioFile = str | Path | IOBase | Mapping


class Silero(Vad):
    # check again default values
    def __init__(self, **kwargs):
        require_supported_platform()
        logger.info("Performing voice activity detection using Silero...")
        super().__init__(kwargs["vad_onset"])

        self.vad_onset = kwargs["vad_onset"]
        self.chunk_size = kwargs["chunk_size"]
        self.device = torch.device(kwargs.get("device", "mps"))
        self.vad_pipeline, vad_utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
            trust_repo=True,
        )
        self.vad_pipeline = self.vad_pipeline.to(self.device)
        (self.get_speech_timestamps, _, self.read_audio, _, _) = vad_utils

    def __call__(self, audio: AudioFile, **kwargs):
        """use silero to get segments of speech"""
        # Only accept 16000 Hz for now.
        # Note: Silero models support both 8000 and 16000 Hz. Although other values are not directly supported,
        # multiples of 16000 (e.g. 32000 or 48000) are cast to 16000 inside of the JIT model!
        sample_rate = audio["sample_rate"]
        if sample_rate != 16000:
            raise ValueError("Only 16000Hz sample rate is allowed")

        waveform = audio["waveform"]
        if not torch.is_tensor(waveform):
            waveform = torch.as_tensor(waveform, dtype=torch.float32)

        timestamps = self.get_speech_timestamps(
            waveform.to(self.device),
            model=self.vad_pipeline,
            sampling_rate=sample_rate,
            max_speech_duration_s=self.chunk_size,
            threshold=self.vad_onset,
            # min_silence_duration_ms = self.min_duration_off/1000
            # min_speech_duration_ms = self.min_duration_on/1000
            # ...
            # See silero documentation for full option list
        )
        return [
            SegmentX(i["start"] / sample_rate, i["end"] / sample_rate, "UNKNOWN")
            for i in timestamps
        ]

    @staticmethod
    def preprocess_audio(audio):
        if torch.is_tensor(audio):
            return audio.to(dtype=torch.float32)
        return torch.as_tensor(audio, dtype=torch.float32)

    @staticmethod
    def merge_chunks(
        segments_list,
        chunk_size,
        onset: float = 0.5,
        offset: float | None = None,
    ):
        assert chunk_size > 0
        if len(segments_list) == 0:
            logger.warning("No active speech found in audio")
            return []
        assert segments_list, "segments_list is empty."
        return Vad.merge_chunks(segments_list, chunk_size, onset, offset)
