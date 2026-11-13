from mlx_audio.vad import load as _load_vad

from whispermlx.audio import SAMPLE_RATE
from whispermlx.audio import _as_mono_float32
from whispermlx.diarize import Segment as SegmentX
from whispermlx.log_utils import get_logger
from whispermlx.vads.vad import Vad

logger = get_logger(__name__)

DEFAULT_VAD_MODEL = "mlx-community/silero-vad-v6"


class MLXSilero(Vad):
    """Silero VAD v6 running on MLX via ``mlx-audio``."""

    def __init__(self, vad_onset, chunk_size=30, model_name=None, **kwargs):
        super().__init__(vad_onset)
        self.vad_onset = vad_onset
        self.chunk_size = chunk_size
        self.model_name = model_name or DEFAULT_VAD_MODEL
        logger.info("Performing voice activity detection using MLX Silero...")
        self.model = _load_vad(self.model_name)

    def __call__(self, audio, **kwargs):
        if audio["sample_rate"] != SAMPLE_RATE:
            raise ValueError("Only 16000Hz sample rate is allowed")
        wav = _as_mono_float32(audio["waveform"])
        timestamps = self.model.get_speech_timestamps(
            wav,
            sample_rate=SAMPLE_RATE,
            threshold=self.vad_onset,
            return_seconds=True,
        )
        return [SegmentX(ts["start"], ts["end"], "UNKNOWN") for ts in timestamps]

    @staticmethod
    def preprocess_audio(audio):
        return _as_mono_float32(audio)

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
        return Vad.merge_chunks(segments_list, chunk_size, onset, offset)
