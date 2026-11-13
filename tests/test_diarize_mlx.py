"""Tests for whispermlx/diarize_mlx.py — the MLX diarization backend."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


class _FakeDiarizationModel:
    def __init__(self, segments=None, stream_segments=None):
        self.segments = segments or []
        self.stream_segments = stream_segments
        self.generate_calls = []

    def generate(self, wav, threshold=0.5):
        self.generate_calls.append((wav, threshold))
        return SimpleNamespace(segments=list(self.segments), num_speakers=2)

    def generate_stream(self, wav, threshold=0.5):
        assert self.stream_segments is not None
        total = len(wav)
        for idx, chunk in enumerate(self.stream_segments, start=1):
            yield SimpleNamespace(
                segments=list(chunk),
                state=SimpleNamespace(samples_received=total * idx // len(self.stream_segments)),
            )


@pytest.fixture
def fake_model(monkeypatch):
    model = _FakeDiarizationModel(segments=[SimpleNamespace(start=0.0, end=2.0, speaker=0)])
    monkeypatch.setattr("whispermlx.diarize_mlx._load_vad", lambda name: model)
    return model


def _pipeline(model_name="mlx-community/Nemotron-3-Diarization"):
    from whispermlx.diarize_mlx import MLXDiarizationPipeline

    return MLXDiarizationPipeline(model_name=model_name)


@pytest.mark.unit
class TestMLXDiarizationDataFrame:
    def test_dataframe_columns(self, fake_model):
        pipeline = _pipeline()
        df = pipeline(np.zeros(16000, dtype=np.float32))
        assert list(df.columns) == ["segment", "label", "speaker", "start", "end"]

    def test_segments_and_labels(self, fake_model):
        fake_model.segments = [
            SimpleNamespace(start=0.0, end=2.0, speaker=0),
            SimpleNamespace(start=2.0, end=4.0, speaker=1),
        ]
        df = _pipeline()(np.zeros(16000, dtype=np.float32))
        assert df["speaker"].tolist() == ["SPEAKER_00", "SPEAKER_01"]
        assert df["label"].tolist() == ["SPEAKER_00", "SPEAKER_01"]
        assert df["start"].tolist() == [0.0, 2.0]
        assert df["end"].tolist() == [2.0, 4.0]

    def test_empty_audio_returns_empty_dataframe(self, fake_model):
        fake_model.segments = []
        df = _pipeline()(np.zeros(0, dtype=np.float32))
        assert len(df) == 0
        assert list(df.columns) == ["segment", "label", "speaker", "start", "end"]

    def test_audio_path_loads_audio(self, fake_model, monkeypatch):
        captured = {}

        def fake_load(path):
            captured["path"] = path
            return np.zeros(16000, dtype=np.float32)

        monkeypatch.setattr("whispermlx.diarize_mlx.load_audio", fake_load)
        _pipeline()("audio.wav")
        assert captured["path"] == "audio.wav"

    def test_default_model_name(self, fake_model):
        from whispermlx.diarize_mlx import DEFAULT_DIARIZE_MODEL

        pipeline = _pipeline()
        assert pipeline.model_name == DEFAULT_DIARIZE_MODEL
        assert DEFAULT_DIARIZE_MODEL == "mlx-community/Nemotron-3-Diarization"

    def test_threshold_forwarded(self, fake_model):
        from whispermlx.diarize_mlx import MLXDiarizationPipeline

        pipeline = MLXDiarizationPipeline(threshold=0.35)
        pipeline(np.zeros(16000, dtype=np.float32))
        assert fake_model.generate_calls[-1][1] == pytest.approx(0.35)


@pytest.mark.unit
class TestSpeakerLimits:
    def test_max_speakers_keeps_most_active(self, fake_model):
        fake_model.segments = [
            SimpleNamespace(start=0.0, end=10.0, speaker=0),
            SimpleNamespace(start=10.0, end=12.0, speaker=1),
            SimpleNamespace(start=12.0, end=13.0, speaker=2),
        ]
        df = _pipeline()(np.zeros(20000, dtype=np.float32), max_speakers=1)
        assert df["speaker"].unique().tolist() == ["SPEAKER_00"]

    def test_max_speakers_larger_than_found_is_noop(self, fake_model):
        fake_model.segments = [SimpleNamespace(start=0.0, end=2.0, speaker=0)]
        df = _pipeline()(np.zeros(16000, dtype=np.float32), max_speakers=4)
        assert len(df) == 1

    def test_min_speakers_warns_once(self, fake_model, monkeypatch):
        messages = []
        monkeypatch.setattr(
            "whispermlx.diarize_mlx.logger",
            SimpleNamespace(
                warning=lambda msg, *a, **k: messages.append(msg), info=lambda *a, **k: None
            ),
        )
        _pipeline()(np.zeros(16000, dtype=np.float32), min_speakers=2)
        assert len([m for m in messages if "speaker-count hint" in m]) == 1

    def test_num_speakers_ignored(self, fake_model, monkeypatch):
        messages = []
        monkeypatch.setattr(
            "whispermlx.diarize_mlx.logger",
            SimpleNamespace(
                warning=lambda msg, *a, **k: messages.append(msg), info=lambda *a, **k: None
            ),
        )
        df = _pipeline()(np.zeros(16000, dtype=np.float32), num_speakers=5)
        assert len(df) == 1
        assert any("speaker-count hint" in m for m in messages)


@pytest.mark.unit
class TestEmbeddings:
    def test_return_embeddings_delegates(self, fake_model, monkeypatch):
        captured = {}

        def fake_get(wav, df, model=None, max_seconds=30.0):
            captured["rows"] = len(df)
            return {"SPEAKER_00": [0.5] * 256}

        monkeypatch.setattr("whispermlx._mlx_speaker.get_speaker_embeddings", fake_get)
        df, embeddings = _pipeline()(np.zeros(16000, dtype=np.float32), return_embeddings=True)
        assert captured["rows"] == 1
        assert list(embeddings) == ["SPEAKER_00"]
        assert len(embeddings["SPEAKER_00"]) == 256

    def test_return_embeddings_empty_audio(self, fake_model):
        fake_model.segments = []
        df, embeddings = _pipeline()(np.zeros(0, dtype=np.float32), return_embeddings=True)
        assert len(df) == 0
        assert embeddings == {}

    def test_default_returns_dataframe_only(self, fake_model):
        result = _pipeline()(np.zeros(16000, dtype=np.float32))
        assert isinstance(result, pd.DataFrame)


@pytest.mark.unit
class TestProgress:
    def test_progress_is_monotonic_and_completes(self, fake_model):
        fake_model.stream_segments = [
            [SimpleNamespace(start=0.0, end=1.0, speaker=0)],
            [SimpleNamespace(start=1.0, end=2.0, speaker=0)],
        ]
        seen = []
        df = _pipeline()(np.zeros(32000, dtype=np.float32), progress_callback=seen.append)
        assert seen == sorted(seen)
        assert seen[-1] == pytest.approx(100.0)
        assert len(df) == 1  # adjacent same-speaker segments merged

    def test_stream_merges_adjacent_same_speaker(self, fake_model):
        fake_model.stream_segments = [
            [SimpleNamespace(start=0.0, end=1.0, speaker=0)],
            [SimpleNamespace(start=1.05, end=2.0, speaker=0)],
            [SimpleNamespace(start=2.5, end=3.0, speaker=1)],
        ]
        df = _pipeline()(np.zeros(48000, dtype=np.float32), progress_callback=lambda p: None)
        assert len(df) == 2
        assert df["start"].tolist() == [0.0, 2.5]
        assert df["end"].tolist() == [2.0, 3.0]
