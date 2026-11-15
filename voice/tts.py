"""Offline text-to-speech using Piper (piper1-gpl, ONNX on CPU).

~60 MB voice model, real-time synthesis on a laptop CPU. Audio is
returned as 22.05 kHz mono 16-bit WAV bytes ready to stream to the client.
"""

import io
import os
import wave
from pathlib import Path

from piper import PiperVoice

DEFAULT_VOICE = "en_US-lessac-medium"

_voice: PiperVoice | None = None
_voice_path: Path | None = None


def _default_voice_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / "piper" / DEFAULT_VOICE


def _resolve_voice_dir() -> Path:
    override = os.environ.get("PIPER_VOICE_PATH")
    if override:
        return Path(override)
    return _default_voice_dir()


def tts_ready() -> bool:
    """True when a Piper voice is available on disk (or already loaded)."""
    if _voice is not None:
        return True
    return _resolve_voice_dir().is_dir()


def load_voice() -> PiperVoice:
    """Lazily load the Piper voice. Raises FileNotFoundError with a
    helpful message when the voice has not been downloaded yet."""
    global _voice, _voice_path
    if _voice is not None:
        return _voice

    voice_dir = _resolve_voice_dir()
    onnx_path = voice_dir / f"{voice_dir.name}.onnx"
    if not onnx_path.is_file():
        raise FileNotFoundError(
            f"Piper voice '{voice_dir.name}' not found at {voice_dir}. "
            "Run `python scripts/download_voice_models.py` to fetch it."
        )
    _voice_path = voice_dir
    _voice = PiperVoice.load(onnx_path)
    return _voice


def synthesize_wav(text: str) -> bytes:
    """Synthesize speech and return complete WAV file bytes."""
    text = text.strip()
    if not text:
        return b""
    # Keep synthesis fast and predictable for UI feedback.
    text = text[:600]

    voice = load_voice()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        voice.synthesize_wav(text, wav)
    return buffer.getvalue()
