'''Offline Whisper STT wrapper for NOVA.

This uses OpenAI's ``whisper`` package (pure Python) to perform
speech‑to‑text locally.  The model size is configurable via the
environment variable ``NOVA_WHISPER_MODEL`` (default ``base``).

Usage::
    from nova.offline_stt import WhisperSTT
    stt = WhisperSTT()
    text = stt.transcribe(pcm_bytes)
''' 

import os
from typing import Optional

try:
    import whisper
except ImportError:  # pragma: no cover
    whisper = None

class WhisperSTT:
    def __init__(self) -> None:
        if whisper is None:
            raise RuntimeError("The 'whisper' package is not installed. Install with 'pip install -U openai-whisper'.")
        model_name = os.getenv("NOVA_WHISPER_MODEL", "base")
        # Load once; this may take a few seconds for larger models.
        self.model = whisper.load_model(model_name)

    def transcribe(self, pcm_bytes: bytes, language: str = "en") -> str:
        """Transcribe raw 16‑kHz PCM bytes.

        The ``whisper`` library expects a numpy array or a file path.  We
        temporarily write the PCM to a ``.wav`` file (the simplest way
        without pulling in additional audio libraries) and let Whisper
        decode it.
        """
        import wave, numpy as np, tempfile
        # Write PCM to temporary WAV
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            with wave.open(tmp.name, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16‑bit
                wf.setframerate(16000)
                wf.writeframes(pcm_bytes)
            wav_path = tmp.name
        # Whisper expects a file path
        result = self.model.transcribe(wav_path, language=language, fp16=False)
        os.remove(wav_path)
        return result.get("text", "").strip()
