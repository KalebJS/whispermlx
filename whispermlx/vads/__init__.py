from whispermlx.log_utils import get_logger

# pyannote-audio is optional at runtime: it can be missing or broken (e.g. ABI
# mismatch), and Silero VAD needs no pyannote.
try:
    from whispermlx.vads.pyannote import Pyannote as Pyannote

    PYANNOTE_IMPORT_ERROR = None
except (ImportError, OSError) as e:
    Pyannote = None
    PYANNOTE_IMPORT_ERROR = e
    if not (isinstance(e, ModuleNotFoundError) and (e.name or "").startswith("pyannote")):
        # Installed but failed to load: surface the real error instead of hiding it.
        get_logger(__name__).warning(f"pyannote-audio is installed but failed to import: {e!r}")

from whispermlx.vads.silero import Silero as Silero
from whispermlx.vads.vad import Vad as Vad
