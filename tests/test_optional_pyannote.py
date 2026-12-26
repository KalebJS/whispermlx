"""whispermlx must keep working when pyannote-audio is not installed.

Upstream WhisperX skips pyannote-audio on Linux aarch64 (see its pyproject.toml).
whispermlx is Apple-Silicon-only so pyannote-audio stays a required dependency
here, but the runtime guards are shared: importing the package, using Silero
VAD, and falling back to Silero in load_model must all work when pyannote fails
to import (missing or broken install). Each check runs in a subprocess that
hides pyannote and its companions from the import system.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[1]

_HIDE_PACKAGES = textwrap.dedent(
    """
    import importlib.machinery
    import sys
    from unittest.mock import MagicMock

    _HIDDEN = {"pyannote", "torchcodec", "torchaudio"}
    _orig_find_spec = importlib.machinery.PathFinder.find_spec

    def _find_spec(cls, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in _HIDDEN:
            return None  # behave exactly like an uninstalled package
        return _orig_find_spec(fullname, path, target)

    importlib.machinery.PathFinder.find_spec = classmethod(_find_spec)

    try:
        import mlx.core  # noqa: F401
    except (ImportError, OSError):
        for _mod in (
            "mlx",
            "mlx.core",
            "mlx_whisper",
            "mlx_whisper.audio",
            "mlx_whisper.decoding",
            "mlx_whisper.load_models",
        ):
            sys.modules.setdefault(_mod, MagicMock())
    """
)


def _run_without_pyannote(code: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [sys.executable, "-c", _HIDE_PACKAGES + textwrap.dedent(code)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return proc


def test_package_hiding_works():
    _run_without_pyannote(
        """
        import importlib.util
        for name in ("pyannote", "torchcodec", "torchaudio"):
            assert importlib.util.find_spec(name) is None, name
        """
    )


def test_cli_and_asr_modules_import_without_pyannote():
    _run_without_pyannote(
        """
        import whispermlx.asr
        from whispermlx.transcribe import transcribe_task
        from whispermlx.vads import Pyannote, Silero, Vad
        assert Pyannote is None
        """
    )


def test_silero_vad_runs_without_pyannote():
    _run_without_pyannote(
        """
        from unittest import mock
        import numpy as np
        import torch
        from whispermlx.vads import Silero

        get_ts = lambda waveform, **kw: [{"start": 0, "end": 16000}]
        fake_model = torch.nn.Module()
        with mock.patch("torch.hub.load", return_value=(fake_model, (get_ts, None, None, None, None))):
            vad = Silero(device="cpu", vad_onset=0.5, chunk_size=30)
            segs = vad({"waveform": np.zeros(16000, dtype=np.float32), "sample_rate": 16000})
            merged = Silero.merge_chunks(segs, chunk_size=30, onset=0.5, offset=0.363)
        assert [(m["start"], m["end"]) for m in merged] == [(0.0, 1.0)]
        """
    )


@pytest.mark.parametrize("vad_kwargs", [{"vad_method": "silero"}, {}], ids=["silero", "default"])
def test_load_model_uses_silero_without_pyannote(vad_kwargs):
    _run_without_pyannote(
        f"""
        from unittest import mock
        import torch
        import whispermlx.asr as asr
        from whispermlx.vads import Silero

        get_ts = lambda waveform, **kw: []
        fake_model = torch.nn.Module()
        with mock.patch("torch.hub.load", return_value=(fake_model, (get_ts, None, None, None, None))):
            pipe = asr.load_model("tiny", device="cpu", **{vad_kwargs!r})
        assert isinstance(pipe.vad_model, Silero)
        """
    )


def test_custom_vad_requiring_pyannote_raises_clear_error():
    _run_without_pyannote(
        """
        import numpy as np
        from whispermlx.asr import MLXWhisperPipeline

        class CustomVad:
            pass

        pipe = MLXWhisperPipeline(
            "tiny", CustomVad(), {"vad_onset": 0.5, "vad_offset": 0.363}
        )
        try:
            pipe.transcribe(np.zeros(16000, dtype=np.float32))
        except ImportError as e:
            assert "pyannote-audio" in str(e)
        else:
            raise AssertionError("expected ImportError")
        """
    )


def test_assign_word_speakers_works_without_pyannote():
    _run_without_pyannote(
        """
        import pandas as pd
        import whispermlx

        diarize_df = pd.DataFrame([{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}])
        result = whispermlx.assign_word_speakers(
            diarize_df,
            {"segments": [{"start": 0.2, "end": 1.8, "text": "hi",
                           "words": [{"word": "hi", "start": 0.2, "end": 1.8}]}]},
        )
        assert result["segments"][0]["speaker"] == "SPEAKER_00"
        assert result["segments"][0]["words"][0]["speaker"] == "SPEAKER_00"
        """
    )


def test_diarization_pipeline_raises_clear_error_without_pyannote():
    _run_without_pyannote(
        """
        from whispermlx.diarize import DiarizationPipeline
        try:
            DiarizationPipeline()
        except ImportError as e:
            assert "pyannote-audio" in str(e)
        else:
            raise AssertionError("expected ImportError")
        """
    )


# --- dependency metadata -------------------------------------------------------


def _base_requirements():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10; tomli is a pytest dependency there
        import tomli as tomllib
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        deps = tomllib.load(f)["project"]["dependencies"]
    return {r.name: r for r in map(Requirement, deps)}


def test_pyannote_stays_a_direct_dependency():
    """Unlike upstream (which skips pyannote-audio on Linux aarch64), whispermlx
    targets macOS only and keeps pyannote-audio required on every platform."""
    reqs = _base_requirements()
    for name in ("pyannote-audio", "torchaudio", "torchcodec"):
        assert reqs[name].marker is None, name


def test_torchaudio_pinned_alongside_pyannote():
    """pyannote-audio requires torchaudio unconstrained; without a pin next to
    torch~=2.15.0, resolvers can pick an ABI-incompatible torchaudio."""
    reqs = _base_requirements()
    assert Version("2.11.1") in reqs["torchaudio"].specifier
    assert Version("2.15.0") not in reqs["torchaudio"].specifier


def test_scipy_is_a_direct_dependency():
    """interpolate_nans(method="nearest") (the alignment default) needs SciPy,
    which previously only arrived through pyannote-audio."""
    reqs = _base_requirements()
    assert "scipy" in reqs
    assert reqs["scipy"].marker is None
