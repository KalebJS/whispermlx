"""Tests for whispermlx/_mlx_speaker.py — MLX WeSpeaker embeddings."""

import numpy as np
import pandas as pd
import pytest

mx = pytest.importorskip("mlx.core")

from whispermlx._mlx_speaker import MIN_SPEAKER_SECONDS  # noqa: E402
from whispermlx._mlx_speaker import SpeakerEmbeddingModel  # noqa: E402
from whispermlx._mlx_speaker import TemporalStatisticsPooling  # noqa: E402
from whispermlx._mlx_speaker import _remap_key  # noqa: E402
from whispermlx._mlx_speaker import get_speaker_embeddings  # noqa: E402
from whispermlx.audio import SAMPLE_RATE  # noqa: E402


@pytest.mark.unit
class TestTemporalStatisticsPooling:
    """Regression guard for the published MLX port's flatten-order bug."""

    def test_matches_wespeaker_layout(self):
        rng = np.random.RandomState(0)
        x = rng.randn(2, 3, 4, 5).astype(np.float32)  # (B, F, T, C)
        out = np.asarray(TemporalStatisticsPooling()(mx.array(x)))

        mean = x.mean(axis=2).transpose(0, 2, 1).reshape(x.shape[0], -1)
        # StatsPool uses the unbiased estimator (correction=1).
        std = x.std(axis=2, ddof=1).transpose(0, 2, 1).reshape(x.shape[0], -1)
        expected = np.concatenate([mean, std], axis=-1)

        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)

    def test_does_not_interleave_mean_and_std(self):
        x = np.ones((1, 1, 2, 1), dtype=np.float32)
        x[0, 0, :, 0] = [0.0, 2.0]
        out = np.asarray(TemporalStatisticsPooling()(mx.array(x))).reshape(-1)
        # mean = 1.0, unbiased std = sqrt(2)
        np.testing.assert_allclose(out, [1.0, np.sqrt(2.0)], atol=1e-5)

    def test_output_shape(self):
        x = np.zeros((2, 4, 6, 3), dtype=np.float32)
        out = TemporalStatisticsPooling()(mx.array(x))
        assert out.shape == (2, 2 * 3 * 4)


@pytest.mark.unit
class TestKeyRemapping:
    def test_strips_resnet_prefix(self):
        assert _remap_key("resnet.conv1.weight") == "conv1.weight"

    def test_maps_seg_1_to_fc(self):
        assert _remap_key("resnet.seg_1.weight") == "fc.weight"

    def test_maps_layer_and_sequential_index(self):
        assert _remap_key("resnet.layer3.2.conv1.weight") == "layer3.layers.2.conv1.weight"

    def test_maps_shortcut(self):
        assert (
            _remap_key("resnet.layer2.0.shortcut.0.weight")
            == "layer2.layers.0.shortcut_conv.weight"
        )
        assert (
            _remap_key("resnet.layer2.0.shortcut.1.running_mean")
            == "layer2.layers.0.shortcut_bn.running_mean"
        )


class _FakeResNet:
    """Returns a fixed, deliberately non-normalized 256-d vector."""

    embed_dim = 256

    def __call__(self, fbank):
        return mx.array(np.arange(1, 257, dtype=np.float32)[None, :])


def _fake_model():
    model = object.__new__(SpeakerEmbeddingModel)
    model.resnet = _FakeResNet()
    model.weights_path = "fake"
    return model


@pytest.mark.unit
class TestSpeakerEmbeddingModel:
    def test_output_is_l2_normalized(self):
        emb = _fake_model()(np.zeros(SAMPLE_RATE, dtype=np.float32))
        assert emb.shape == (256,)
        assert emb.dtype == np.float32
        assert float(np.linalg.norm(emb)) == pytest.approx(1.0, abs=1e-5)

    def test_embeddings_are_comparable(self):
        model = _fake_model()
        a = model(np.zeros(SAMPLE_RATE, dtype=np.float32))
        b = model(np.zeros(SAMPLE_RATE, dtype=np.float32))
        assert float(np.dot(a, b)) == pytest.approx(1.0, abs=1e-5)


class _RecordingModel:
    def __init__(self):
        self.lengths = []

    def __call__(self, wav):
        self.lengths.append(len(wav))
        return np.full(256, 1.0 / np.sqrt(256), dtype=np.float32)


@pytest.mark.unit
class TestGetSpeakerEmbeddings:
    def test_one_embedding_per_speaker(self):
        df = pd.DataFrame(
            {
                "start": [0.0, 2.0, 4.0],
                "end": [1.0, 3.0, 5.0],
                "speaker": ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01"],
            }
        )
        wav = np.zeros(6 * SAMPLE_RATE, dtype=np.float32)
        embeddings = get_speaker_embeddings(wav, df, model=_RecordingModel())
        assert list(embeddings) == ["SPEAKER_00", "SPEAKER_01"]
        assert len(embeddings["SPEAKER_00"]) == 256
        assert embeddings["SPEAKER_00"] == pytest.approx(embeddings["SPEAKER_01"])

    def test_skips_speakers_with_too_little_audio(self):
        short = MIN_SPEAKER_SECONDS / 2
        df = pd.DataFrame(
            {
                "start": [0.0, 1.0],
                "end": [short, 1.0 + short],
                "speaker": ["SPEAKER_00", "SPEAKER_01"],
            }
        )
        wav = np.zeros(2 * SAMPLE_RATE, dtype=np.float32)
        embeddings = get_speaker_embeddings(wav, df, model=_RecordingModel())
        assert embeddings == {}

    def test_caps_total_audio_per_speaker(self):
        df = pd.DataFrame(
            {
                "start": [0.0, 20.0],
                "end": [20.0, 40.0],
                "speaker": ["SPEAKER_00", "SPEAKER_00"],
            }
        )
        wav = np.zeros(40 * SAMPLE_RATE, dtype=np.float32)
        model = _RecordingModel()
        get_speaker_embeddings(wav, df, model=model, max_seconds=30.0)
        assert model.lengths == [30 * SAMPLE_RATE]

    def test_empty_dataframe_returns_empty(self):
        wav = np.zeros(SAMPLE_RATE, dtype=np.float32)
        assert get_speaker_embeddings(wav, pd.DataFrame(), model=_RecordingModel()) == {}

    def test_empty_audio_returns_empty(self):
        df = pd.DataFrame({"start": [0.0], "end": [1.0], "speaker": ["SPEAKER_00"]})
        assert get_speaker_embeddings(np.zeros(0), df, model=_RecordingModel()) == {}


@pytest.mark.slow
class TestParityWithPyannote:
    def test_cosine_similarity_above_099(self):
        torch = pytest.importorskip("torch")
        pyannote_model = pytest.importorskip("pyannote.audio")

        from whispermlx._mlx_speaker import SpeakerEmbeddingModel as RealModel

        reference = pyannote_model.Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
        # Hugging Face models are exported in training mode; batch-norm stats must
        # come from the running averages to match inference semantics.
        reference.eval()
        model = RealModel()

        rng = np.random.RandomState(1)
        clips = []
        for freq in (180.0, 440.0, 900.0):
            t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
            speech = 0.4 * np.sin(2 * np.pi * freq * t) + 0.05 * rng.randn(t.size)
            clips.append(speech.astype(np.float32))

        for clip in clips:
            mlx_emb = model(clip)
            with torch.inference_mode():
                ref_emb = reference(torch.from_numpy(clip)[None, None]).numpy()[0]
            ref_emb = ref_emb / np.linalg.norm(ref_emb)
            cosine = float(np.dot(mlx_emb, ref_emb))
            assert cosine >= 0.99, cosine
