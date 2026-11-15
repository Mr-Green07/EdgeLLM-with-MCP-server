"""Offline speech-to-text using Vosk.

Runs on CPU with a tiny footprint (~50 MB RAM for the small model).
Expects 16 kHz mono PCM WAV input (the frontend encodes it client-side).
"""

import io
import os
import wave
from pathlib import Path

from vosk import KaldiRecognizer, Model

SAMPLE_RATE = 16000

_model: Model | None = None
_model_path: Path | None = None


def _default_model_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / "vosk"


def _resolve_model_dir() -> Path:
    override = os.environ.get("VOSK_MODEL_PATH")
    if override:
        return Path(override)
    return _default_model_dir()


def stt_ready() -> bool:
    """True when a Vosk model is available on disk (or already loaded)."""
    if _model is not None:
        return True
    return _resolve_model_dir().is_dir()


def load_model() -> Model:
    """Lazily load the Vosk model. Raises FileNotFoundError with a
    helpful message when the model has not been downloaded yet."""
    global _model, _model_path
    if _model is not None:
        return _model

    model_dir = _resolve_model_dir()
    if not model_dir.is_dir():
        raise FileNotFoundError(
            "Vosk model not found at "
            f"{model_dir}. Run `python scripts/download_voice_models.py` "
            "to fetch it (works once online, then runs fully offline)."
        )
    _model_path = model_dir
    _model = Model(str(model_dir))
    return _model


def transcribe_wav(wav_bytes: bytes) -> dict:
    """Transcribe a 16 kHz mono PCM WAV byte payload.

    Returns {"text": str, "duration_s": float}.
    Raises ValueError for malformed audio.
    """
    try:
        wf = wave.open(io.BytesIO(wav_bytes), "rb")
    except wave.Error as exc:
        raise ValueError(
            "Unsupported audio format. The browser must send 16 kHz mono "
            f"PCM WAV ({exc})."
        ) from exc

    with wf:
        channels, width, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        if channels != 1:
            raise ValueError(f"Expected mono audio, got {channels} channels.")
        if width != 2:
            raise ValueError(f"Expected 16-bit audio, got {width * 8}-bit.")
        if rate != SAMPLE_RATE:
            raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {rate} Hz.")

        duration = wf.getnframes() / float(rate)
        recognizer = KaldiRecognizer(load_model(), rate)
        recognizer.SetWords(False)

        chunks: list[str] = []
        while True:
            data = wf.readframes(8000)
            if len(data) == 0:
                break
            if recognizer.AcceptWaveform(data):
                chunks.append(_partial_text(recognizer.Result()))
            elif len(chunks) == 0:
                # Keep partials so short clips still return text.
                pass
        chunks.append(_partial_text(recognizer.FinalResult()))

    text = " ".join(part for part in chunks if part).strip()
    return {"text": text, "duration_s": round(duration, 2)}


def _partial_text(result_json: str) -> str:
    import json

    data = json.loads(result_json)
    return str(data.get("text", ""))
