from typing import TYPE_CHECKING

from whispermlx.vads.mlx_silero import MLXSilero as MLXSilero
from whispermlx.vads.vad import Vad as Vad

if TYPE_CHECKING:
    from whispermlx.vads.pyannote import Pyannote as Pyannote
    from whispermlx.vads.silero import Silero as Silero
