"""Verify the default install imports and runs without torch/pyannote/transformers.

Every check runs in a subprocess because the rest of the test suite (and
``tests/conftest.py``) imports torch eagerly, which would make an in-process
``sys.modules`` assertion meaningless.
"""

import subprocess  # nosec B404
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

SCRIPT = r"""
import importlib
import sys

BLOCKED = {"torch", "torchaudio", "torchvision", "pyannote", "transformers"}


class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked for test: {fullname}")
        return None


sys.meta_path.insert(0, Blocker())

DEFAULT_MODULES = [
    "whispermlx",
    "whispermlx.asr",
    "whispermlx.transcribe",
    "whispermlx.diarize",
    "whispermlx.diarize_mlx",
    "whispermlx.vads",
    "whispermlx._mlx_speaker",
    "whispermlx.alignment",
    "whispermlx.audio",
]

for name in DEFAULT_MODULES:
    importlib.import_module(name)

loaded = {name.split(".")[0] for name in sys.modules}
assert not (loaded & BLOCKED), loaded & BLOCKED

import whispermlx
import whispermlx.vads
from whispermlx.alignment import load_align_model

# Torch VAD backend: documented ImportError naming the extra.
try:
    getattr(whispermlx.vads, "Pyannote")
except ImportError as exc:
    assert "whispermlx[torch]" in str(exc), exc
else:
    raise AssertionError("Pyannote imported without torch")

# Pyannote diarization backend: same contract.
import whispermlx.diarize

try:
    whispermlx.diarize.DiarizationPipeline
except ImportError as exc:
    assert "whispermlx[torch]" in str(exc), exc
else:
    raise AssertionError("DiarizationPipeline imported without torch")

# Torch alignment backend: same contract.
try:
    load_align_model("en", "cpu", backend="torch")
except ImportError as exc:
    assert "whispermlx[torch]" in str(exc), exc
else:
    raise AssertionError("torch alignment loaded without torch")

# Torch audio helpers: same contract.
try:
    whispermlx.audio.pad_or_trim
except ImportError as exc:
    assert "whispermlx[torch]" in str(exc), exc
else:
    raise AssertionError("pad_or_trim loaded without torch")

print("ok")
"""


@pytest.mark.integration
def test_default_modules_import_without_torch():
    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", SCRIPT],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "ok" in result.stdout
