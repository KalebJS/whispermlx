from whispermlx.vads.pyannote import Pyannote as _Pyannote
from whispermlx.vads.silero import Silero as Silero
from whispermlx.vads.vad import Vad as Vad

PYANNOTE_IMPORT_ERROR: ImportError | OSError | None
Pyannote: type[_Pyannote] | None
