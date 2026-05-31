"""Tests for the audio separation module."""
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import torch


@pytest.fixture
def mock_model():
    """Mock SAM Audio model and processor."""
    mock_m = MagicMock()
    mock_p = MagicMock()
    mock_p.audio_sampling_rate = 48000
    return mock_m, mock_p


@pytest.fixture
def sample_wav(tmp_path):
    """Create a dummy WAV file for testing."""
    import torchaudio
    sr = 48000
    waveform = torch.randn(2, sr * 5)  # 5 sec stereo
    path = tmp_path / "test_track.wav"
    torchaudio.save(str(path), waveform, sr)
    return str(path)


class TestSeparateInstrument:
    """Tests for separate_instrument."""

    def test_separate_returns_dict(self, sample_wav, mock_model, tmp_path):
        """Separation returns correct dict structure."""
        mock_m, mock_p = mock_model

        mock_result = MagicMock()
        mock_result.target = torch.randn(2, 48000 * 5)
        mock_result.residual = torch.randn(2, 48000 * 5)
        mock_m.separate.return_value = mock_result

        with patch("src.audio.separate.get_model", return_value=mock_model), \
             patch("src.audio.separate.get_device", return_value="cpu"), \
             patch("src.audio.separate.get_sample_rate", return_value=48000):
            from src.audio.separate import separate_instrument
            result = separate_instrument(
                audio_path=sample_wav,
                instrument="conga drum",
                predict_spans=False,
                reranking_candidates=1,
                output_dir=tmp_path / "out",
            )

        assert "target_tensor" in result
        assert "residual_tensor" in result
        assert "sample_rate" in result
        assert result["sample_rate"] == 48000

    def test_separate_saves_wavs(self, sample_wav, mock_model, tmp_path):
        """Separation saves target and residual WAVs to output_dir."""
        mock_m, mock_p = mock_model

        mock_result = MagicMock()
        mock_result.target = torch.randn(2, 48000)
        mock_result.residual = torch.randn(2, 48000)
        mock_m.separate.return_value = mock_result

        with patch("src.audio.separate.get_model", return_value=mock_model), \
             patch("src.audio.separate.get_device", return_value="cpu"), \
             patch("src.audio.separate.get_sample_rate", return_value=48000):
            from src.audio.separate import separate_instrument
            result = separate_instrument(
                audio_path=sample_wav,
                instrument="clave",
                output_dir=tmp_path / "output",
            )

        assert result["target_path"] is not None
        assert Path(result["target_path"]).exists()
        assert Path(result["residual_path"]).exists()


class TestSeparateSpan:
    """Tests for separate_span."""

    def test_span_returns_correct_duration(self, sample_wav, mock_model, tmp_path):
        """Span separation returns the requested time window."""
        mock_m, mock_p = mock_model

        mock_result = MagicMock()
        mock_result.target = torch.randn(2, 48000)
        mock_m.separate.return_value = mock_result

        with patch("src.audio.separate_span.get_model", return_value=mock_model), \
             patch("src.audio.separate_span.get_device", return_value="cpu"), \
             patch("src.audio.separate_span.get_sample_rate", return_value=48000):
            from src.audio.separate_span import separate_span
            result = separate_span(
                audio_path=sample_wav,
                instrument="conga drum",
                start_sec=1.0,
                end_sec=3.0,
                output_dir=tmp_path / "span_out",
            )

        assert result["duration_sec"] == 2.0
        assert result["start_sec"] == 1.0
        assert result["end_sec"] == 3.0
