<h1 align="center">whisper(ml)x</h1>

<p align="center">
  Fast, accurate speech recognition on Apple Silicon — powered by <a href="https://github.com/ml-explore/mlx">MLX</a>.
</p>

<p align="center">
  <a href="https://whispermlx.docs.kalebjs.dev">Documentation</a>
</p>

A fork of [WhisperX](https://github.com/m-bain/whisperX) with the inference backend replaced by [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper), running natively on Apple Silicon via MLX. Word-level timestamps, speaker diarization, and VAD are all retained.

- ⚡️ MLX inference — runs on Apple Silicon GPU via unified memory
- 🎯 Word-level timestamps via wav2vec2 forced alignment
- 👥 Speaker diarization via MLX ([Nemotron-3](https://huggingface.co/mlx-community/Nemotron-3-Diarization) / Sortformer) — no Hugging Face token required
- 🗣️ VAD via MLX Silero (`mlx-community/silero-vad-v6`)
- 🎙️ 256-d speaker embeddings via MLX WeSpeaker
- 🧩 Pyannote VAD/diarization and the torch alignment fallback stay available through the optional `[torch]` extra

## Installation

```bash
pip install whispermlx
```

Or with uv:

```bash
uv add whispermlx
```

## Usage

### CLI

```bash
# Auto-downloads mlx-community/whisper-large-v3-mlx on first run
whispermlx audio.mp3 --model large-v3

# With speaker diarization (no token needed — runs on MLX)
whispermlx audio.mp3 --model large-v3 --diarize

# Include 256-d speaker embeddings in the JSON output
whispermlx audio.mp3 --model large-v3 --diarize --speaker_embeddings

# Legacy pyannote backend (requires the [torch] extra and an HF token)
whispermlx audio.mp3 --model large-v3 --diarize \
  --diarize_backend pyannote --hf_token YOUR_TOKEN

# Use any mlx-community model directly
whispermlx audio.mp3 --model mlx-community/whisper-large-v3-turbo

# Carry transcript context across VAD chunks (better punctuation / proper nouns)
whispermlx audio.mp3 --model large-v3 --interleaved_context
```

## Accelerated forced alignment (optional)

```bash
pip install "whispermlx[fast]"
# or: pip install numba
```

Alignment uses dynamic programming over the wav2vec2 emissions, a Python loop that dominates
long-audio alignment time. With [Numba](https://numba.pydata.org/) installed, whispermlx
automatically JIT-compiles the trellis and backtrack loops (up to ~100× faster in our
testing, with bit-identical results). Without Numba it silently falls back to pure
NumPy — zero configuration either way.

### Python

```python
import whispermlx

# Short name — auto-maps to mlx-community/whisper-large-v3-mlx
model = whispermlx.load_model("large-v3", device="cpu")
result = model.transcribe("audio.mp3")
print(result["segments"])

# With alignment
model_a, metadata = whispermlx.load_align_model(language_code=result["language"], device="cpu")
result = whispermlx.align(result["segments"], model_a, metadata, "audio.mp3", device="cpu")

# With diarization (no token needed on the default MLX backend)
from whispermlx.diarize_mlx import MLXDiarizationPipeline
diarize_model = MLXDiarizationPipeline()
diarize_segments = diarize_model("audio.mp3")
result = whispermlx.assign_word_speakers(diarize_segments, result)

# Legacy pyannote backend (requires whispermlx[torch])
from whispermlx.diarize import DiarizationPipeline
diarize_model = DiarizationPipeline(token="YOUR_HF_TOKEN", device="cpu")
```

## Model Names

Short names are automatically mapped to their `mlx-community` equivalents. Full HF repo IDs also work.

| Short name | HF repo |
|---|---|
| `tiny`, `base`, `small`, `medium` | `mlx-community/whisper-{name}-mlx` |
| `large-v3` | `mlx-community/whisper-large-v3-mlx` |
| `large-v3-turbo` / `turbo` | `mlx-community/whisper-large-v3-turbo` |

Other stages default to:

| Stage | HF repo |
|---|---|
| VAD | `mlx-community/silero-vad-v6` |
| Diarization | `mlx-community/Nemotron-3-Diarization` |
| Speaker embeddings | `mlx-community/wespeaker-voxceleb-resnet34-LM` |

## Comparison with WhisperX

whispermlx tracks upstream [WhisperX](https://github.com/m-bain/whisperX)'s pipeline and API, with the inference backend swapped to MLX and every default stage (VAD, alignment, diarization, embeddings) running on MLX.

### Feature parity

| Feature | WhisperX | whispermlx | Notes |
|---|---|---|---|
| VAD preprocessing | ✅ pyannote / silero | ✅ MLX Silero (default) / pyannote / silero | Default is MLX; torch backends via `[torch]` |
| Word-level timestamps | ✅ wav2vec2 alignment | ✅ wav2vec2 alignment | Identical; adds Indonesian (`id`) model |
| Speaker diarization | ✅ pyannote-audio | ✅ MLX Nemotron-3 / Sortformer (default) / pyannote | No token on the default backend |
| Speaker embeddings | ✅ pyannote WeSpeaker | ✅ MLX WeSpeaker ResNet34 | 256-d, L2-normalized |
| Output formats | srt, vtt, txt, tsv, json, aud | srt, vtt, txt, tsv, json, aud | Identical |
| CLI flags | Full set | Full set | Identical; adds `--log-level` |
| Python API | `load_model`, `transcribe`, `align`, `assign_word_speakers` | Same signatures | Drop-in compatible |
| Batched inference | ✅ context-aware batching | ❌ per-segment | `batch_size` accepted but unused; `--interleaved_context` runs as sequential context carry-over instead of batched streams |
| CUDA / NVIDIA GPU | ✅ | ❌ | Apple Silicon only |
| Apple Silicon GPU | ❌ (CPU only) | ✅ MLX unified memory | Native, no CUDA |

### API compatibility

| Parameter | WhisperX | whispermlx |
|---|---|---|
| `device` | Controls ASR + PyTorch models | Controls VAD/alignment/diarization only; MLX inference auto-uses GPU |
| `compute_type` | float16 / float32 / int8 | Accepted, ignored |
| `device_index`, `threads`, `download_root`, `local_files_only`, `use_auth_token` | Used | Accepted for compatibility, ignored |
| `asr_options` | Full faster-whisper options | Only `initial_prompt` and `hotwords` are used |
| `--model` | faster-whisper model names | Short names map to `mlx-community` repos; full HF repo IDs also work |

### Dependencies

| Purpose | WhisperX | whispermlx |
|---|---|---|
| ASR backend | ctranslate2 + faster-whisper | mlx-whisper |
| Alignment | transformers (wav2vec2) | MLX wav2vec2, torch fallback via `[torch]` |
| VAD | pyannote-audio | MLX Silero (`mlx-audio`) |
| Diarization | pyannote-audio | MLX Nemotron-3 / Sortformer (`mlx-audio`) |
| Speaker embeddings | pyannote WeSpeaker (torch) | MLX WeSpeaker ResNet34 |
| Torch | Required | Only for the legacy backends (`whispermlx[torch]`); the default path never imports it |
| Extra | triton, torchcodec | tqdm; optional `numba` via `[fast]`, legacy torch stack via `[torch]` |

## Speaker Diarization

The default backend runs entirely on MLX with `mlx-community/Nemotron-3-Diarization` and needs **no Hugging Face token**. It supports up to 8 speakers per file; `--max_speakers` keeps the N most active speakers.

```bash
whispermlx audio.mp3 --model large-v3 --diarize --speaker_embeddings
```

The legacy pyannote pipeline is still available if you need more than 8 speakers or pyannote's embeddings. Install the extra, accept the [pyannote speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) model agreement, and pass a token:

```bash
pip install "whispermlx[torch]"
whispermlx audio.mp3 --diarize --diarize_backend pyannote --hf_token YOUR_TOKEN
```

## Acknowledgements

Built on top of [WhisperX](https://github.com/m-bain/whisperX) by Max Bain et al., [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper), [mlx-audio](https://github.com/Blaizzy/mlx-audio), [WeSpeaker](https://github.com/wenet-e2e/wespeaker), [pyannote-audio](https://github.com/pyannote/pyannote-audio), and [OpenAI Whisper](https://github.com/openai/whisper).

```bibtex
@article{bain2022whisperx,
  title={WhisperX: Time-Accurate Speech Transcription of Long-Form Audio},
  author={Bain, Max and Huh, Jaesung and Han, Tengda and Zisserman, Andrew},
  journal={INTERSPEECH 2023},
  year={2023}
}
```
