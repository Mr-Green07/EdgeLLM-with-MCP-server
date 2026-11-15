"""Tests for the offline voice pipeline (Vosk STT + Piper TTS)."""

import io
import wave

import pytest

from voice.stt import SAMPLE_RATE, stt_ready, transcribe_wav
from voice.tts import synthesize_wav, tts_ready


def _make_wav(samples: bytes, rate: int = SAMPLE_RATE, channels: int = 1, width: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(samples)
    return buf.getvalue()


def test_engines_ready():
    assert stt_ready(), "Vosk model missing - run scripts/download_voice_models.py"
    assert tts_ready(), "Piper voice missing - run scripts/download_voice_models.py"


def test_synthesize_returns_wav_bytes():
    wav = synthesize_wav("Test phrase")
    assert wav.startswith(b"RIFF")
    assert len(wav) > 1000


def test_synthesize_empty_returns_empty():
    assert synthesize_wav("   ") == b""


def test_transcribe_rejects_wrong_sample_rate():
    silence = b"\x00\x00" * SAMPLE_RATE  # 1 second of silence at 8000 Hz would fail; use wrong rate
    with pytest.raises(ValueError, match="Hz"):
        transcribe_wav(_make_wav(silence, rate=8000))


def test_transcribe_rejects_stereo():
    silence = b"\x00\x00" * SAMPLE_RATE
    with pytest.raises(ValueError, match="channels"):
        transcribe_wav(_make_wav(silence, channels=2))


def test_transcribe_rejects_bad_format():
    with pytest.raises(ValueError, match="audio format"):
        transcribe_wav(b"not a wav file")


def test_transcribe_silence_returns_empty_text():
    silence = b"\x00\x00" * SAMPLE_RATE  # 1s of silence
    result = transcribe_wav(_make_wav(silence))
    assert result["text"] == ""
    assert result["duration_s"] == pytest.approx(1.0, abs=0.1)
