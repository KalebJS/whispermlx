# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
uv sync

# Run CLI
uv run whispermlx audio.mp3 --model large-v3

# Lint + format (via prek — Rust-based pre-commit, same .pre-commit-config.yaml format)
prek run --all-files

# Individual tools
uv run ruff check whispermlx/
uv run ruff format whispermlx/
uv run bandit -c pyproject.toml -r whispermlx/

# Build package
uv build

# Bump version (uses commitizen + uv version provider)
uv run cz bump
```

## Architecture

Three-stage pipeline: **VAD + ASR → Alignment → Diarization**

```
Audio → load_audio() (16kHz) → MLX Silero VAD → MLX Whisper → [wav2vec2 alignment] → [MLX diarization] → output
```

Every default model runs on MLX: MLX Silero VAD (`mlx-community/silero-vad-v6`), `mlx-whisper` for ASR, MLX wav2vec2 for alignment where safetensors exist, `mlx-community/Nemotron-3-Diarization` for diarization, and MLX WeSpeaker ResNet34 for speaker embeddings. The torch/pyannote stack is the optional `[torch]` extra.

### Key modules

- **`asr.py`** — `MLXWhisperPipeline` + `load_model()`. Iterates VAD segments, calls `mlx_whisper.transcribe()` per chunk. Short model names (e.g. `large-v3`) are mapped to `mlx-community/whisper-*` HF repos via `MLX_MODEL_MAP`.
- **`transcribe.py`** — `transcribe_task()` orchestrates all three stages; explicit `gc.collect()` between stages for memory. `_resolve_diarize_backend()` implements `--diarize_backend auto`.
- **`alignment.py`** — `load_align_model()` / `align()`: wav2vec2-based forced alignment for word-level timestamps. Supports 30+ languages. `_mlx_align.py` holds the MLX wav2vec2 CTC encoder used by the default `auto` backend; `_align_torch.py` holds the torchaudio / Hugging Face fallback for checkpoints without safetensors (requires `[torch]`).
- **`diarize_mlx.py`** — `MLXDiarizationPipeline` (default): `mlx-audio` diarization (Nemotron-3 / Sortformer), optional MLX WeSpeaker embeddings, same DataFrame contract as pyannote.
- **`diarize.py`** — torch-free: `IntervalTree`, `assign_word_speakers()`, `Segment`. `DiarizationPipeline` is lazily re-exported from `diarize_pyannote.py` (requires `[torch]`).
- **`_mlx_speaker.py`** — MLX WeSpeaker ResNet34 + temporal statistics pooling; downloads only `weights.npz` from `mlx-community/wespeaker-voxceleb-resnet34-LM`.
- **`vads/`** — `Vad` base class, `MLXSilero` (default, torch-free), and lazily imported `Pyannote` / torch `Silero` (require `[torch]`).
- **`audio.py`** — `load_audio()` + constants (torch-free). `_audio_torch.py` holds `pad_or_trim`, `mel_filters`, `log_mel_spectrogram`, lazily re-exported for compatibility.
- **`schema.py`** — TypedDict definitions for all data structures (`TranscriptionResult`, `SingleSegment`, `AlignedTranscriptionResult`, etc.).
- **`__init__.py`** — Lazy imports via `importlib` to avoid expensive startup cost.
- **`__main__.py`** — CLI with `argparse`; maps to `transcribe_task()`.

### MLX inference

`mlx-whisper` runs on Apple Silicon GPU automatically — the `device` parameter only controls the legacy torch backends (pyannote VAD/diarization, torch alignment fallback). `compute_type`, `device_index`, `threads` are accepted for API compatibility but ignored.

### Dependencies

- `mlx-whisper` — ASR inference (Apple Silicon only)
- `mlx-audio` — MLX Silero VAD, diarization, WeSpeaker embeddings, and the MLX wav2vec2 encoder for forced alignment (`>=0.6.0` is required for Nemotron VAD support)
- `[torch]` extra — `pyannote-audio`, `torch`, `torchaudio`, `torchvision`, `transformers`; only needed for pyannote VAD/diarization, torch Silero, and the alignment fallback

Importing `whispermlx`, `asr`, `transcribe`, `diarize`, `diarize_mlx`, `vads`, `_mlx_speaker`, `alignment`, and `audio` must never import torch/pyannote/transformers. `tests/test_torch_free_imports.py` enforces this in a subprocess with a `sys.meta_path` blocker.

### Future phase: remove torch

Not implemented yet. When the `.bin`-only alignment checkpoints have safetensors mirrors (see the alignment plan Appendix A: 26 languages including `fr`, `de`, `es`, `it`), remove:

- [ ] Delete `diarize_pyannote.py`, `vads/pyannote.py`, `vads/silero.py`, `_align_torch.py`, `_audio_torch.py`, `whispermlx/assets/pytorch_model.bin` (17 MB), and the `[torch]` extra + pytorch index/sources/override in `pyproject.toml`.
- [ ] Remove the `--vad_method pyannote|silero`, `--diarize_backend pyannote`, and `--align_backend torch` choices.
- [ ] Solve alignment for the 26 `.bin`-only languages: convert + mirror `model.safetensors`, or document "no word timestamps".
- [ ] Remove `--device` or document it as ignored.
- [ ] Drop `transformers` from whispermlx's own dependencies (note: `mlx-audio` currently pulls it in transitively).

## Tooling

- **Package manager**: `uv` (always use `uv run`, `uv sync`, `uv build`)
- **Pre-commit runner**: `prek` (https://github.com/j178/prek — Rust drop-in for pre-commit, same `.pre-commit-config.yaml`)
- **Linter/formatter**: `ruff` (isort with `force-single-line`, rules E/F/W/I/B/UP)
- **Security**: `bandit` (skips B101)
- **Versioning**: `commitizen` with conventional commits, `tag_format = "v$version"`
- **CI**: GitHub Actions — `python-compatibility.yml` (macos-latest, Python 3.10–3.14), `build-and-release.yml` (PyPI trusted publishing via OIDC on tag push)
