"""Offline Speech-to-Text using OpenAI Whisper.

Drop-in replacement for the Google STT backend in nova/voice.py.
Usage:
    from nova.ml_stt import WhisperSTT
    stt = WhisperSTT()          # loads model once
    text = stt.transcribe(audio_bytes, sample_rate=16000)
"""

from __future__ import annotations

import io
import wave
import tempfile
import os
import threading
from pathlib import Path

_lock = threading.Lock()
_model_cache: dict = {}


def _get_model(model_name: str = "base"):
    """Load (and cache) a Whisper model by name."""
    with _lock:
        if model_name not in _model_cache:
            try:
                import whisper  # openai-whisper
                print(f"[WhisperSTT] Loading model '{model_name}' …")
                _model_cache[model_name] = whisper.load_model(model_name)
                print(f"[WhisperSTT] Model '{model_name}' ready ✓")
            except ImportError:
                raise RuntimeError(
                    "openai-whisper not installed. Run: pip install openai-whisper"
                )
        return _model_cache[model_name]


class WhisperSTT:
    """Offline speech recognition using Whisper.

    Parameters
    ----------
    model_name:
        Whisper model size: "tiny", "base" (default), "small", "medium", "large".
        Larger = more accurate but slower.  "base" is good enough for English.
    language:
        ISO-639-1 language code (e.g. "en", "hi"). None = auto-detect.
    """

    def __init__(self, model_name: str = "base", language: str | None = "en") -> None:
        self._model_name = model_name
        self._language = language
        self._model = None   # lazy-loaded on first transcription

    def _ensure_model(self):
        if self._model is None:
            self._model = _get_model(self._model_name)

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        """Transcribe raw 16-bit PCM bytes to text.

        Parameters
        ----------
        audio_bytes : bytes
            Raw 16-bit signed PCM audio (mono).
        sample_rate : int
            Sampling rate in Hz (default 16 000).

        Returns
        -------
        str
            Transcribed text, stripped of leading/trailing whitespace.
            Returns "" on failure.
        """
        self._ensure_model()
        try:
            # Whisper reads WAV files from disk; write a temp file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
                with wave.open(tmp, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)        # 16-bit
                    wf.setframerate(sample_rate)
                    wf.writeframes(audio_bytes)

            opts: dict = {}
            if self._language:
                opts["language"] = self._language

            result = self._model.transcribe(tmp_path, **opts)
            return result.get("text", "").strip()
        except Exception as exc:
            print(f"[WhisperSTT] Transcription error: {exc}")
            return ""
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    def transcribe_file(self, path: str | Path) -> str:
        """Transcribe an existing WAV/MP3/M4A file."""
        self._ensure_model()
        opts: dict = {}
        if self._language:
            opts["language"] = self._language
        try:
            result = self._model.transcribe(str(path), **opts)
            return result.get("text", "").strip()
        except Exception as exc:
            print(f"[WhisperSTT] File transcription error: {exc}")
            return ""
