"""Voice I/O package: offline speech-to-text (Vosk) and text-to-speech (Piper).

Both engines run entirely on CPU and are loaded lazily so they never
interfere with the GPU-resident LLM orchestrator.
"""

from voice.stt import transcribe_wav, stt_ready
from voice.tts import synthesize_wav, tts_ready

__all__ = ["transcribe_wav", "stt_ready", "synthesize_wav", "tts_ready"]
