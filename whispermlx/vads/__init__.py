import importlib

from whispermlx.vads.mlx_silero import MLXSilero as MLXSilero
from whispermlx.vads.vad import Vad as Vad

_TORCH_VADS = {
    "Pyannote": "whispermlx.vads.pyannote",
    "Silero": "whispermlx.vads.silero",
}

_TORCH_HINT = (
    "The pyannote and torch Silero VAD backends require PyTorch and pyannote-audio. "
    "Install the optional extra with:\n"
    "    pip install 'whispermlx[torch]'"
)


def __getattr__(name: str):
    """Lazily import the torch-based VAD backends."""
    if name in _TORCH_VADS:
        try:
            module = importlib.import_module(_TORCH_VADS[name])
        except ImportError as e:
            raise ImportError(_TORCH_HINT) from e
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
