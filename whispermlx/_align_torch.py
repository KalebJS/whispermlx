"""PyTorch alignment backend (torchaudio / Hugging Face wav2vec2).

Requires the optional ``[torch]`` extra. :mod:`whispermlx.alignment` keeps the
model tables, the numpy CTC dynamic program and the MLX backend; everything that
touches ``torch``, ``torchaudio`` or ``transformers`` lives here.
"""

from __future__ import annotations

import numpy as np
import torch

try:
    import torchaudio
except Exception:  # broken installs (missing native libs, ABI mismatch) should
    torchaudio = None  # degrade to the HuggingFace path, not crash the import

from transformers import Wav2Vec2ForCTC
from transformers import Wav2Vec2Processor

from whispermlx.log_utils import get_logger

logger = get_logger(__name__)

# Minimum input length (samples) for wav2vec2 models.
MIN_WAVEFORM_SAMPLES = 400


def load_torch_align_model(
    model_name: str,
    hf_model_name: str,
    device: str,
    model_dir=None,
    model_cache_only: bool = False,
):
    """Load a wav2vec2 CTC model through torchaudio or Hugging Face transformers."""
    if torchaudio is not None and model_name in torchaudio.pipelines.__all__:
        pipeline_type = "torchaudio"
        bundle = torchaudio.pipelines.__dict__[model_name]
        align_model = bundle.get_model(dl_kwargs={"model_dir": model_dir}).to(device)
        labels = bundle.get_labels()
        align_dictionary = {c.lower(): i for i, c in enumerate(labels)}
    else:
        # When torchaudio is unavailable, alignment.py has already rewritten the
        # bundle name into an HF repo id.
        try:
            processor = Wav2Vec2Processor.from_pretrained(
                hf_model_name, cache_dir=model_dir, local_files_only=model_cache_only
            )  # nosec B615
            align_model = Wav2Vec2ForCTC.from_pretrained(
                hf_model_name, cache_dir=model_dir, local_files_only=model_cache_only
            )  # nosec B615
        except Exception as e:
            err_str = str(e).lower()
            is_network_err = any(
                k in err_str
                for k in (
                    "max retries",
                    "connection",
                    "httpsconnectionpool",
                    "nodename nor servname",
                )
            )
            if is_network_err:
                logger.warning(
                    f"{e}\n"
                    "Failed to reach HuggingFace — if you are offline or behind a firewall, "
                    "re-run with --model_cache_only to load from local cache."
                )
            else:
                logger.error(
                    f"Failed to load align_model {hf_model_name!r}: {type(e).__name__}: {e}\n"
                    "If the repo name is correct, this is not necessarily a missing model — "
                    "an interrupted download, a gated repo or a cache permission problem "
                    "raises here too. See https://huggingface.co/models for finetuned "
                    "wav2vec2.0 models."
                )
            raise ValueError(
                f'Could not load align_model "{hf_model_name}" '
                f"({type(e).__name__}: {e}). If the name is correct, check that the model is "
                "reachable on huggingface (https://huggingface.co/models) or is a torchaudio "
                "pipeline (https://pytorch.org/audio/stable/pipelines.html#id14)."
            ) from e
        pipeline_type = "huggingface"
        align_model = align_model.to(device)
        labels = processor.tokenizer.get_vocab()
        align_dictionary = {
            char.lower(): code for char, code in processor.tokenizer.get_vocab().items()
        }

    return align_model, align_dictionary, pipeline_type


def compute_emission(
    model,
    model_type: str,
    waveform_segment: np.ndarray,
    device: str,
    original_length: int | None = None,
) -> np.ndarray:
    """Run a torch wav2vec2 model and return log-softmax emissions as float32."""
    waveform_segment = np.ascontiguousarray(waveform_segment, dtype=np.float32)
    waveform = torch.from_numpy(waveform_segment).to(device)

    lengths = None
    if original_length is not None and original_length < MIN_WAVEFORM_SAMPLES:
        lengths = torch.as_tensor([original_length]).to(device)

    with torch.inference_mode():
        if model_type == "torchaudio":
            emissions, _ = model(waveform, lengths=lengths)
        elif model_type == "huggingface":
            emissions = model(waveform).logits
        else:
            raise NotImplementedError(f"Align model of type {model_type} not supported.")
        emissions = torch.log_softmax(emissions, dim=-1)

    return emissions[0].cpu().detach().numpy().astype(np.float32)
