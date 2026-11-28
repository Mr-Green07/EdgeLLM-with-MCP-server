import io
import re
import wave
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from piper import PiperVoice

from config import get_project_root

PIPER_DIR = get_project_root() / "models" / "piper"
TARGET_SAMPLE_RATE = 16000

class BilingualVoiceEngine:
    """Zero-VRAM CPU-only STT (Faster-Whisper) + TTS (Piper) for English & Hindi."""

    def __init__(self):
        self._stt: WhisperModel | None = None
        self._en_tts: PiperVoice | None = None
        self._hi_tts: PiperVoice | None = None

    def get_stt(self) -> WhisperModel:
        if self._stt is None:
            print("[STT Engine]: Loading Faster-Whisper small (CPU int8, 0 MB VRAM)...")
            self._stt = WhisperModel("small", device="cpu", compute_type="int8")
        return self._stt

    def get_tts(self, is_hindi: bool) -> PiperVoice:
        if is_hindi:
            if self._hi_tts is None:
                self._hi_tts = PiperVoice.load(str(PIPER_DIR / "hi_IN-rohan-medium" / "hi_IN-rohan-medium.onnx"))
            return self._hi_tts
        else:
            if self._en_tts is None:
                self._en_tts = PiperVoice.load(str(PIPER_DIR / "en_US-lessac-medium" / "en_US-lessac-medium.onnx"))
            return self._en_tts

    @staticmethod
    def contains_hindi(text: str) -> bool:
        return any("\u0900" <= ch <= "\u097F" for ch in text)

    @staticmethod
    def _clean_for_speech(text: str) -> str:
        # Remove Markdown formatting so Piper speaks clean prose
        text = re.sub(r"```[\s\S]*?```", " code block omitted. ", text)
        text = re.sub(r"[*#`_>\[\]]", "", text)
        return re.sub(r"\s+", " ", text).strip()

    def transcribe_bytes(self, audio_bytes: bytes) -> dict:
        stt = self.get_stt()
        try:
            audio, sample_rate = self._decode_wav_bytes(audio_bytes)
            audio = self._resample_linear(audio, sample_rate, TARGET_SAMPLE_RATE)
        except (wave.Error, EOFError, ValueError):
            # Not a plain PCM WAV: let faster-whisper/PyAV decode it instead.
            audio = self._decode_with_pyav(audio_bytes)

        segments, info = stt.transcribe(
            audio,
            beam_size=1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
        )
        transcript = " ".join(seg.text for seg in segments).strip()
        return {
            "text": transcript,
            "language": info.language,
            "probability": round(info.language_probability, 2),
        }

    @staticmethod
    def _decode_wav_bytes(audio_bytes: bytes) -> tuple[np.ndarray, int]:
        """Decode PCM WAV bytes to mono float32 samples without PyAV.

        faster-whisper normally hands raw bytes to PyAV, but PyAV 19 removed the
        ``metadata_errors`` argument that faster-whisper still passes, so decoding
        WAV ourselves keeps the STT endpoint working on current PyAV releases.
        """
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())

        if sample_width == 1:
            audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sample_width == 2:
            audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sample_width == 3:
            raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            audio = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
            audio = np.where(
                audio >= 1 << 23, audio - (1 << 24), audio
            ).astype(np.float32) / float(1 << 23)
        elif sample_width == 4:
            audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)

        return np.ascontiguousarray(audio, dtype=np.float32), sample_rate

    @staticmethod
    def _resample_linear(
        audio: np.ndarray, source_rate: int, target_rate: int
    ) -> np.ndarray:
        if source_rate == target_rate or audio.size == 0:
            return np.ascontiguousarray(audio, dtype=np.float32)

        target_length = int(round(audio.size * target_rate / source_rate))
        if target_length <= 0:
            return np.zeros(0, dtype=np.float32)

        source_positions = np.arange(audio.size, dtype=np.float64)
        target_positions = np.linspace(0, audio.size - 1, target_length)
        return np.interp(target_positions, source_positions, audio).astype(np.float32)

    @staticmethod
    def _decode_with_pyav(audio_bytes: bytes) -> np.ndarray:
        """Decode non-WAV audio via faster-whisper, tolerating PyAV 19+.

        PyAV 19 dropped ``metadata_errors`` from ``av.open``; faster-whisper 1.2.1
        still passes it. Strip the keyword for the duration of the call.
        """
        import av
        from faster_whisper.audio import decode_audio

        original_open = av.open

        def open_without_metadata_errors(*args, **kwargs):
            kwargs.pop("metadata_errors", None)
            return original_open(*args, **kwargs)

        av.open = open_without_metadata_errors
        try:
            return decode_audio(
                io.BytesIO(audio_bytes), sampling_rate=TARGET_SAMPLE_RATE
            ) # type: ignore
        finally:
            av.open = original_open

    def synthesize_wav_bytes(self, text: str) -> bytes:
        clean_text = self._clean_for_speech(text)
        if not clean_text:
            return b""

        hindi = self.contains_hindi(clean_text)
        voice = self.get_tts(is_hindi=hindi)

        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav_file:
            voice.synthesize_wav(clean_text, wav_file)

        return wav_buffer.getvalue()