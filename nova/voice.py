"""Voice recognition, wake-word detection, and TTS playback for NOVA."""

from __future__ import annotations

import io
import math
import os
import queue
import re
import tempfile
import threading
import time
from collections import deque
from enum import Enum
from pathlib import Path
from typing import Callable

import requests
from nova.offline_stt import WhisperSTT

from nova.config import LanguageConfig, SUPPORTED_LANGUAGES

try:
    import numpy as np
    import sounddevice as sd
except ImportError:  # pragma: no cover
    np = None
    sd = None

try:
    import speech_recognition as sr
except ImportError:  # pragma: no cover
    sr = None

try:
    from gtts import gTTS
except ImportError:  # pragma: no cover
    gTTS = None

try:
    import edge_tts
except ImportError:  # pragma: no cover
    edge_tts = None

try:
    import pygame
except ImportError:  # pragma: no cover
    pygame = None

EDGE_TTS_VOICES: dict[str, str] = {
    "en": "en-US-AriaNeural",
    "hi": "hi-IN-SwaraNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
    "ru": "ru-RU-SvetlanaNeural",
    "ja": "ja-JP-NanamiNeural",
    "es": "es-ES-ElviraNeural",
}


WAKE_WORD_PATTERNS = (
    re.compile(r"^\s*(?:hey|ok|okay|hi|hello)?\s*,?\s*nova\b[:,.\s]*", re.IGNORECASE),
    re.compile(r"^\s*(?:hey|ok|okay)\s*,?\s*noah\b[:,.\s]*", re.IGNORECASE),
    re.compile(r"^\s*(?:эй|привет)?\s*,?\s*нова\b[:,.\s]*", re.IGNORECASE),
    re.compile(r"^\s*(?:ヘイ|ねえ)?\s*ノヴァ[、,\s]*", re.IGNORECASE),
    re.compile(r"^\s*(?:हे|हाय)?\s*नोवा[,\s]*", re.IGNORECASE),
)


class SpeechStream:
    """Speak complete response sentences while the model is still generating."""

    def __init__(self, voice: "VoiceEngine") -> None:
        self._voice = voice
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._buffer = ""
        self._closed = False
        self._spoken_any = False
        self._worker = threading.Thread(target=self._play, name="NovaSpeechStream", daemon=True)
        self._worker.start()

    @property
    def spoken_any(self) -> bool:
        return self._spoken_any

    def write(self, text: str) -> None:
        if self._closed or not text:
            return
        self._buffer += text
        while True:
            match = re.search(r"(?<=[.!?。！？])\s+", self._buffer)
            if match:
                phrase = self._buffer[:match.end()].strip()
                self._buffer = self._buffer[match.end():]
                if phrase:
                    self._queue.put(phrase)
                    self._spoken_any = True
                continue
            if len(self._buffer) > 220:
                split_at = self._buffer.rfind(" ", 120, 220)
                if split_at > 0:
                    self._queue.put(self._buffer[:split_at].strip())
                    self._buffer = self._buffer[split_at + 1:]
                    self._spoken_any = True
                    continue
            break

    def finish(self) -> bool:
        if self._closed:
            return self._spoken_any
        self._closed = True
        if self._buffer.strip():
            self._queue.put(self._buffer.strip())
            self._spoken_any = True
        self._queue.put(None)
        self._worker.join()
        return self._spoken_any

    def _play(self) -> None:
        while True:
            phrase = self._queue.get()
            if phrase is None:
                break
            self._voice.speak(phrase)


def _elevenlabs_http_error(response: requests.Response) -> str:
    """Return an actionable ElevenLabs error without echoing credentials."""
    try:
        payload = response.json()
        detail = payload.get("detail") or {}
        status = str(detail.get("status") or "") if isinstance(detail, dict) else ""
        message = str(detail.get("message") or "") if isinstance(detail, dict) else ""
    except (ValueError, AttributeError):
        status, message = "", ""

    if status == "api_key_id_used_as_api_key":
        return (
            "ElevenLabs rejected the credential: .env contains an API key ID, not the secret API key. "
            "Replace ELEVENLABS_API_KEY with the secret key from ElevenLabs (it starts with sk_)."
        )
    if status == "missing_permissions":
        permission = re.search(r"missing the permission ([a-zA-Z0-9_]+)", message)
        missing = permission.group(1) if permission else "the required endpoint"
        return (
            f"ElevenLabs accepted the API key, but it lacks the '{missing}' permission. "
            "Edit the key permissions in your ElevenLabs account."
        )
    if response.status_code == 404 and ("voice_id" in message.lower() or "voice" in response.text.lower()):
        return (
            "ElevenLabs could not find this voice ID or the key cannot access it. "
            "Choose a voice available in your ElevenLabs account, set its ID in NOVA Settings, "
            "and enable voices_read to validate it there."
        )
    if status in {"invalid_api_key", "unauthorized"} or response.status_code == 401:
        return "ElevenLabs rejected the API key. Create or rotate a secret API key and update NOVA/.env."
    if message:
        return f"HTTP {response.status_code}: {message[:180]}"
    return f"HTTP {response.status_code}: {response.text[:180]}"


class ListeningMode(str, Enum):
    """Supported microphone activation modes."""

    WAKE_WORD = "wake_word"
    PUSH_TO_TALK = "push_to_talk"
    CONTINUOUS = "continuous"


def extract_wake_command(transcript: str) -> tuple[bool, str]:
    """Check if transcript contains the 'Hey NOVA' wake word and return trailing command."""
    text = transcript.strip()
    if not text:
        return False, ""
    for pattern in WAKE_WORD_PATTERNS:
        match = pattern.search(text)
        if match:
            remainder = text[match.end() :].strip()
            return True, remainder
    return False, ""


class VoiceEngine:
    """Handles microphone capture, Google STT, wake-word gating, and TTS output."""

    SAMPLE_RATE = 16000
    BLOCK_SIZE = 1024

    def __init__(
        self,
        language: LanguageConfig | None = None,
        mode: ListeningMode = ListeningMode.WAKE_WORD,
        on_transcript: Callable[[str], None] | None = None,
        on_wake: Callable[[], None] | None = None,
        on_state_change: Callable[[str], None] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_timing: Callable[[str], None] | None = None,
        transcribe_audio: Callable[[bytes, str], str] | None = None,
    ) -> None:
        self.language = language or SUPPORTED_LANGUAGES["en"]
        self.mode = mode
        self.on_transcript = on_transcript
        self.on_wake = on_wake
        self.on_state_change = on_state_change
        self.on_audio_level = on_audio_level
        self.on_error = on_error
        self.on_timing = on_timing
        self.transcribe_audio = transcribe_audio
        self._stt_fallback_notified = False

        self._stop_event = threading.Event()
        self._muted = False
        self._speaking = False
        self._ptt_event = threading.Event()
        self._active_window_until = 0.0
        self._worker_thread: threading.Thread | None = None
        self._tts_lock = threading.Lock()
        self._recognizer = sr.Recognizer() if sr is not None else None
        self._mixer_ready = False
        self._elevenlabs_tts_fallback_notified = False
        self._http = requests.Session()
        self._working_elevenlabs_model: str | None = None
        try:
            self._silence_timeout_seconds = max(
                0.30, min(1.50, float(os.getenv("NOVA_SILENCE_TIMEOUT", "0.85")))
            )
        except ValueError:
            self._silence_timeout_seconds = 0.85

    def set_silence_timeout(self, seconds: float) -> None:
        """Adjust end-of-speech detection without restarting the listener."""
        self._silence_timeout_seconds = max(0.30, min(1.50, float(seconds)))

    @staticmethod
    def capabilities() -> dict[str, bool]:
        """Report which voice libraries are currently available."""
        has_pyaudio = False
        if sr is not None:
            try:
                import pyaudio  # noqa: F401

                has_pyaudio = True
            except ImportError:
                has_pyaudio = False

        has_sapi = False
        try:
            import win32com.client  # noqa: F401

            has_sapi = True
        except ImportError:
            has_sapi = False

        return {
            "stt": sr is not None,
            "sounddevice": sd is not None and np is not None,
            "pyaudio": has_pyaudio,
            "gtts": gTTS is not None and pygame is not None,
            "sapi": has_sapi,
        }

    def start(self) -> bool:
        """Start background voice listener if speech recognition + audio input exist."""
        caps = self.capabilities()
        if not caps["stt"] or not (caps["sounddevice"] or caps["pyaudio"]):
            missing = []
            if not caps["stt"]:
                missing.append("SpeechRecognition")
            if not (caps["sounddevice"] or caps["pyaudio"]):
                missing.append("sounddevice/PyAudio")
            self._emit_error(
                "Voice input inactive ("
                + ", ".join(missing)
                + " not installed). Run 'pip install -r requirements.txt' or use text input."
            )
            self._emit_state("TEXT ONLY")
            return False

        if self._worker_thread and self._worker_thread.is_alive():
            return True

        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._listen_loop,
            name="NovaVoiceListener",
            daemon=True,
        )
        self._worker_thread.start()
        return True

    def stop(self) -> None:
        """Stop listening and clean up audio resources."""
        self._stop_event.set()
        self._ptt_event.set()
        self.stop_speaking()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)

    def set_language(self, language: LanguageConfig) -> None:
        """Change active STT/TTS language."""
        self.language = language

    def set_mode(self, mode: ListeningMode) -> None:
        """Switch between wake-word, push-to-talk, and continuous listening."""
        self.mode = mode
        self._active_window_until = 0.0
        self._emit_idle_state()

    def set_muted(self, muted: bool) -> None:
        """Mute or unmute microphone capture."""
        self._muted = muted
        if muted:
            self._emit_audio_level(0.0)
            self._emit_state("MUTED")
        else:
            self._emit_idle_state()

    def trigger_push_to_talk(self) -> None:
        """Trigger a single active listening capture immediately."""
        self._active_window_until = time.monotonic() + 12.0
        self._ptt_event.set()

    def _emit_idle_state(self) -> None:
        if self._muted:
            self._emit_state("MUTED")
        elif self.mode == ListeningMode.WAKE_WORD:
            if time.monotonic() < self._active_window_until:
                self._emit_state("LISTENING (FOLLOW-UP)")
            else:
                self._emit_state('STANDBY ("HEY NOVA")')
        elif self.mode == ListeningMode.PUSH_TO_TALK:
            self._emit_state("READY (PRESS MIC)")
        else:
            self._emit_state("LISTENING")

    def _emit_state(self, state: str) -> None:
        if self.on_state_change:
            self.on_state_change(state)

    def _emit_audio_level(self, level: float) -> None:
        if self.on_audio_level:
            self.on_audio_level(max(0.0, min(1.0, level)))

    def _emit_error(self, message: str) -> None:
        if self.on_error:
            self.on_error(message)

    def _listen_loop(self) -> None:
        self._emit_idle_state()
        if sd is not None and np is not None:
            self._sounddevice_loop()
        else:
            self._pyaudio_loop()

    def _sounddevice_loop(self) -> None:
        audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=256)

        def callback(indata, frames, time_info, status):  # pragma: no cover - hardware callback
            if self._stop_event.is_set():
                return
            pcm = bytes(indata)
            try:
                audio_queue.put_nowait(pcm)
            except queue.Full:
                pass

        try:
            stream = sd.RawInputStream(
                samplerate=self.SAMPLE_RATE,
                blocksize=self.BLOCK_SIZE,
                channels=1,
                dtype="int16",
                callback=callback,
            )
        except Exception as exc:
            self._emit_error(f"Microphone unavailable: {exc}")
            self._emit_state("NO MICROPHONE")
            return

        max_utterance_blocks = int(16.0 * self.SAMPLE_RATE / self.BLOCK_SIZE)
        min_speech_blocks = 5
        pre_roll: deque[bytes] = deque(maxlen=10)
        noise_floor = 160.0
        speech_threshold = 340.0

        with stream:
            speech_frames: list[bytes] = []
            silent_blocks = 0
            in_speech = False

            while not self._stop_event.is_set():
                try:
                    chunk = audio_queue.get(timeout=0.15)
                except queue.Empty:
                    continue

                if self._muted or self._speaking:
                    speech_frames.clear()
                    pre_roll.clear()
                    in_speech = False
                    silent_blocks = 0
                    self._emit_audio_level(0.0)
                    continue

                samples = np.frombuffer(chunk, dtype=np.int16)
                rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) if samples.size else 0.0
                if not in_speech and rms < speech_threshold * 1.1:
                    noise_floor = noise_floor * 0.94 + rms * 0.06
                    speech_threshold = max(240.0, min(850.0, noise_floor * 2.5))

                normalized = min(1.0, rms / 4000.0)
                self._emit_audio_level(normalized)

                if self.mode == ListeningMode.PUSH_TO_TALK and time.monotonic() > self._active_window_until:
                    if self._ptt_event.is_set():
                        self._ptt_event.clear()
                        self._active_window_until = time.monotonic() + 12.0
                    else:
                        pre_roll.append(chunk)
                        continue

                if rms >= speech_threshold:
                    if not in_speech:
                        in_speech = True
                        speech_frames.extend(pre_roll)
                        self._emit_state("HEARING VOICE...")
                    speech_frames.append(chunk)
                    silent_blocks = 0
                elif in_speech:
                    speech_frames.append(chunk)
                    silent_blocks += 1
                    silence_limit_blocks = int(
                        self._silence_timeout_seconds * self.SAMPLE_RATE / self.BLOCK_SIZE
                    )
                    if silent_blocks >= silence_limit_blocks or len(speech_frames) >= max_utterance_blocks:
                        if len(speech_frames) >= min_speech_blocks:
                            raw_pcm = self._normalize_pcm(b"".join(speech_frames))
                            self._process_pcm(raw_pcm)
                        speech_frames.clear()
                        pre_roll.clear()
                        in_speech = False
                        silent_blocks = 0
                        self._emit_idle_state()
                else:
                    pre_roll.append(chunk)

    @staticmethod
    def _normalize_pcm(raw_pcm: bytes) -> bytes:
        """Peak-normalize int16 PCM audio so quiet microphone speech transcribes accurately."""
        if np is None or not raw_pcm:
            return raw_pcm
        arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32)
        if arr.size == 0:
            return raw_pcm
        peak = float(np.max(np.abs(arr)))
        if peak < 150.0:
            return raw_pcm
        gain = min(6.0, 22000.0 / peak)
        if gain > 1.1:
            arr = np.clip(arr * gain, -32767.0, 32767.0)
            return arr.astype(np.int16).tobytes()
        return raw_pcm

    def _pyaudio_loop(self) -> None:  # pragma: no cover - fallback when sounddevice unavailable
        assert self._recognizer is not None and sr is not None
        try:
            with sr.Microphone() as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=0.8)
                while not self._stop_event.is_set():
                    if self._muted or self._speaking:
                        time.sleep(0.1)
                        continue
                    if self.mode == ListeningMode.PUSH_TO_TALK and time.monotonic() > self._active_window_until:
                        self._ptt_event.wait(timeout=0.3)
                        self._ptt_event.clear()
                        continue
                    try:
                        audio = self._recognizer.listen(source, timeout=1.5, phrase_time_limit=10)
                    except sr.WaitTimeoutError:
                        continue
                    self._process_audio_data(audio)
        except Exception as exc:
            self._emit_error(f"Microphone error: {exc}")
            self._emit_state("NO MICROPHONE")

    def _process_pcm(self, raw_pcm: bytes) -> None:
        if self._recognizer is None or sr is None or len(raw_pcm) < 4096:
            return
        audio = sr.AudioData(raw_pcm, self.SAMPLE_RATE, 2)
        self._process_audio_data(audio)

    def _process_audio_data(self, audio) -> None:
        assert self._recognizer is not None and sr is not None
        transcription_started = time.perf_counter()
        # ElevenLabs is the primary voice path; provider failures still fall back
        # to the configured Gemini/Google recognizers below.
        provider = (os.getenv("NOVA_STT_PROVIDER") or "elevenlabs").strip().lower()
        used_provider = provider
        try:
            transcript = ""
            wav_data = audio.get_wav_data()

            if provider == "elevenlabs":
                try:
                    transcript = self._transcribe_elevenlabs(wav_data)
                except Exception as exc:
                    if not self._stt_fallback_notified:
                        self._emit_error(
                            f"ElevenLabs STT unavailable ({exc}); switching to Gemini/Google speech recognition."
                        )
                        self._stt_fallback_notified = True
            elif provider in {"gemini", "auto"} and self.transcribe_audio is not None:
                try:
                    transcript = self.transcribe_audio(wav_data, self.language.stt_locale)
                    used_provider = "gemini"
                except Exception as exc:
                    if not self._stt_fallback_notified:
                        self._emit_error(f"Gemini transcription unavailable; using Google speech recognition: {exc}")
                        self._stt_fallback_notified = True

            if not transcript and provider == "elevenlabs" and self.transcribe_audio is not None:
                try:
                    transcript = self.transcribe_audio(wav_data, self.language.stt_locale)
                    used_provider = "gemini"
                except Exception:
                    pass

            if not transcript:
                used_provider = "google"
                transcript = self._recognizer.recognize_google(audio, language=self.language.stt_locale)
        except sr.UnknownValueError:
            return
        except sr.RequestError as exc:
            self._emit_error(f"Speech recognition service unavailable: {exc}")
            return

        transcript = transcript.strip()
        if not transcript:
            return
        if self.on_timing:
            self.on_timing(
                f"Speech recognition ({used_provider}): {time.perf_counter() - transcription_started:.1f}s"
            )

        if self.mode == ListeningMode.WAKE_WORD and time.monotonic() > self._active_window_until:
            woke, remainder = extract_wake_command(transcript)
            if not woke:
                return
            self._active_window_until = time.monotonic() + 18.0
            if remainder:
                if self.on_transcript:
                    self.on_transcript(remainder)
                return
            if self.on_wake:
                self.on_wake()
            return

        if self.mode == ListeningMode.WAKE_WORD:
            self._active_window_until = time.monotonic() + 18.0
        else:
            self._active_window_until = 0.0
        if self.on_transcript:
            self.on_transcript(transcript)

    def _transcribe_elevenlabs(self, wav_data: bytes) -> str:
        api_key = (os.getenv("ELEVENLABS_API_KEY") or "").strip()
        if not api_key or api_key.lower() in {"your_elevenlabs_api_key_here", "paste_your_elevenlabs_api_key_here"}:
            raise RuntimeError("Set ELEVENLABS_API_KEY in NOVA/.env to enable ElevenLabs speech recognition.")

        configured_model = self._working_elevenlabs_model or (os.getenv("NOVA_STT_MODEL") or "scribe_v2").strip()
        candidate_models = list(dict.fromkeys([configured_model, "scribe_v2", "scribe_v1"]))
        language_code = self.language.stt_locale.split("-")[0].lower()
        keyterms = [term.strip() for term in (os.getenv("NOVA_STT_HINTS") or "").split(",") if term.strip()]

        last_error = ""
        for model_id in candidate_models:
            form_data: list[tuple[str, str]] = [
                ("model_id", model_id),
                ("language_code", language_code),
                ("tag_audio_events", "false"),
                ("temperature", "0.0"),
            ]
            if model_id != "scribe_v1" and keyterms:
                form_data.extend(
                    ("keyterms", term) for term in keyterms[:1000] if len(term) <= 50 and len(term.split()) <= 5
                )
            response = self._http.post(
                "https://api.elevenlabs.io/v1/speech-to-text",
                headers={"xi-api-key": api_key},
                data=form_data,
                files={"file": ("nova-utterance.wav", wav_data, "audio/wav")},
                timeout=30,
            )
            if response.status_code in {400, 404, 422}:
                try:
                    err = response.json().get("detail") or {}
                    if isinstance(err, dict) and err.get("status") == "api_key_id_used_as_api_key":
                        raise RuntimeError(_elevenlabs_http_error(response))
                except ValueError:
                    pass
                last_error = f"{response.status_code} ({model_id}): {response.text[:180]}"
                continue
            if not response.ok:
                raise RuntimeError(_elevenlabs_http_error(response))

            transcript = str(response.json().get("text") or "").strip()
            if not transcript:
                raise RuntimeError("ElevenLabs returned an empty transcript.")
            self._working_elevenlabs_model = model_id
            return transcript

        raise RuntimeError(last_error or "ElevenLabs transcription failed.")

    def speak(self, text: str) -> None:
        """Speak text aloud using gTTS+pygame, or Windows SAPI as offline fallback."""
        cleaned = re.sub(r"[*_`#]+", "", text).strip()
        if not cleaned:
            return

        with self._tts_lock:
            self._speaking = True
            self._emit_state("SPEAKING")
            try:
                # Match the documented default. _speak_elevenlabs raises a clear
                # configuration error and this branch then falls back to Edge/SAPI.
                provider = (os.getenv("NOVA_TTS_PROVIDER") or "elevenlabs").strip().lower()
                if provider == "elevenlabs":
                    try:
                        if not self._speak_elevenlabs(cleaned):
                            raise RuntimeError("ElevenLabs audio playback is unavailable.")
                    except Exception as exc:
                        if not self._elevenlabs_tts_fallback_notified:
                            self._emit_error(
                                f"ElevenLabs voice failed; using neural Edge voice fallback. ({exc})"
                            )
                            self._elevenlabs_tts_fallback_notified = True
                        if not self._speak_edge_tts(cleaned):
                            if gTTS is not None and pygame is not None:
                                self._speak_gtts(cleaned)
                            else:
                                self._speak_sapi(cleaned)
                elif provider == "edge":
                    if not self._speak_edge_tts(cleaned):
                        if gTTS is not None and pygame is not None:
                            self._speak_gtts(cleaned)
                        else:
                            self._speak_sapi(cleaned)
                elif provider == "gtts" and gTTS is not None and pygame is not None:
                    self._speak_gtts(cleaned)
                elif not self._speak_edge_tts(cleaned):
                    if not self._speak_sapi(cleaned):
                        if gTTS is not None and pygame is not None:
                            self._speak_gtts(cleaned)
                        else:
                            self._emit_error("No speech output is available.")
            except Exception as exc:
                self._emit_error(f"TTS playback issue: {exc}")
            finally:
                self._speaking = False
                if self.mode == ListeningMode.WAKE_WORD and not self._muted:
                    self._active_window_until = time.monotonic() + 18.0
                self._emit_audio_level(0.0)
                self._emit_idle_state()

    def begin_streaming_speech(self) -> SpeechStream:
        """Create a speaker that begins on sentence boundaries during model output."""
        return SpeechStream(self)

    def _speak_elevenlabs(self, text: str) -> bool:
        api_key = (os.getenv("ELEVENLABS_API_KEY") or "").strip()
        voice_id = (os.getenv("ELEVENLABS_VOICE_ID") or "").strip()
        if not api_key or api_key.lower() in {
            "your_elevenlabs_api_key_here",
            "paste_your_elevenlabs_api_key_here",
        }:
            raise RuntimeError("Set a valid ELEVENLABS_API_KEY in NOVA/.env.")
        if not voice_id or "paste_" in voice_id.lower() or "your_" in voice_id.lower():
            raise RuntimeError("Set ELEVENLABS_VOICE_ID in NOVA/.env to a voice from your ElevenLabs account.")
        if pygame is None:
            return False

        configured_model = (os.getenv("NOVA_TTS_MODEL") or "eleven_flash_v2_5").strip()
        candidate_models = list(dict.fromkeys([configured_model, "eleven_multilingual_v2", "eleven_turbo_v2_5"]))
        headers = {"xi-api-key": api_key, "Content-Type": "application/json"}
        fmt = (os.getenv("NOVA_TTS_FORMAT") or "mp3_44100_128").strip()

        def _post_tts(vid: str, mid: str, with_fmt: bool):
            params = {"output_format": fmt} if (with_fmt and fmt) else None
            return self._http.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{vid}/stream",
                headers=headers,
                params=params,
                json={"text": text, "model_id": mid},
                stream=True,
                timeout=(10, 45),
            )

        response = _post_tts(voice_id, configured_model, True)
        try:
            err = response.json().get("detail") or {}
            if isinstance(err, dict) and err.get("status") == "api_key_id_used_as_api_key":
                raise RuntimeError(_elevenlabs_http_error(response))
        except ValueError:
            pass
        if response.status_code == 400:
            err_body = response.text[:250]
            if "voice" in err_body.lower():
                voices_resp = self._http.get(
                    "https://api.elevenlabs.io/v1/voices",
                    headers={"xi-api-key": api_key},
                    timeout=15,
                )
                if voices_resp.ok:
                    voices = voices_resp.json().get("voices") or []
                    if voices:
                        voice_id = str(voices[0].get("voice_id") or voice_id)
                        response = _post_tts(voice_id, configured_model, True)
            if response.status_code == 400:
                for mid in candidate_models:
                    for use_fmt in (True, False):
                        response = _post_tts(voice_id, mid, use_fmt)
                        if response.ok:
                            break
                    if response.ok:
                        break

        if not response.ok:
            raise RuntimeError(_elevenlabs_http_error(response))
        audio = io.BytesIO()
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                audio.write(chunk)
        audio.seek(0)
        if not self._mixer_ready:
            pygame.mixer.init()
            self._mixer_ready = True
        pygame.mixer.music.load(audio, "generated.mp3")
        if not self._speaking:
            return True
        pygame.mixer.music.play()
        phase = 0.0
        while pygame.mixer.music.get_busy() and not self._stop_event.is_set() and self._speaking:
            phase += 0.35
            self._emit_audio_level(0.35 + 0.45 * abs(math.sin(phase)))
            time.sleep(0.05)
        return True

    def stop_speaking(self) -> None:
        """Stop any currently playing TTS audio."""
        if pygame is not None and self._mixer_ready:
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
        self._speaking = False

    def _speak_edge_tts(self, text: str) -> bool:
        if edge_tts is None or pygame is None:
            return False
        import asyncio

        voice_name = (
            os.getenv("NOVA_EDGE_VOICE")
            or EDGE_TTS_VOICES.get(self.language.code, "en-US-AriaNeural")
        ).strip()

        async def _synthesize(out_path: Path) -> None:
            comm = edge_tts.Communicate(text, voice_name)
            await comm.save(str(out_path))

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            asyncio.run(_synthesize(tmp_path))
            if not self._mixer_ready:
                pygame.mixer.init()
                self._mixer_ready = True
            pygame.mixer.music.load(str(tmp_path))
            if not self._speaking:
                return True
            pygame.mixer.music.play()
            phase = 0.0
            while pygame.mixer.music.get_busy() and not self._stop_event.is_set() and self._speaking:
                phase += 0.35
                self._emit_audio_level(0.35 + 0.45 * abs(math.sin(phase)))
                time.sleep(0.05)
            return True
        except Exception:
            return False
        finally:
            try:
                pygame.mixer.music.unload()
            except Exception:
                pass
            tmp_path.unlink(missing_ok=True)

    def _speak_gtts(self, text: str) -> None:
        assert gTTS is not None and pygame is not None
        if not self._mixer_ready:
            pygame.mixer.init()
            self._mixer_ready = True

        buf = io.BytesIO()
        tts = gTTS(text=text, lang=self.language.tts_lang)
        tts.write_to_fp(buf)
        buf.seek(0)

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp.write(buf.read())
            tmp_path = Path(tmp.name)

        try:
            pygame.mixer.music.load(str(tmp_path))
            pygame.mixer.music.play()
            phase = 0.0
            while pygame.mixer.music.get_busy() and not self._stop_event.is_set() and self._speaking:
                phase += 0.35
                self._emit_audio_level(0.35 + 0.45 * abs(math.sin(phase)))
                time.sleep(0.05)
        finally:
            try:
                pygame.mixer.music.unload()
            except Exception:
                pass
            tmp_path.unlink(missing_ok=True)

    def _speak_sapi(self, text: str) -> bool:
        initialized = False
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            initialized = True
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            speaker.Speak(text)
            return True
        except Exception:
            return False
        finally:
            if initialized:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass


def run_voice_interactive(language_code: str = "en") -> None:
    """Start the voice listener in a terminal and forward transcripts to NOVA."""
    from nova.brain import NovaBrain
    from nova.config import SUPPORTED_LANGUAGES, load_settings

    api_key, model = load_settings()
    language = SUPPORTED_LANGUAGES.get(language_code, SUPPORTED_LANGUAGES["en"])
    brain = NovaBrain(api_key=api_key, model=model, language=language)
    engine = VoiceEngine(language=language)

    def handle(transcript: str) -> None:
        print(f"\n[You said] {transcript}")
        reply, hits = brain.ask(transcript)
        print(f"NOVA: {reply}")
        if hits:
            print("Sources:", ", ".join(hit.url for hit in hits[:3] if hit.url))

    engine.on_transcript = handle
    if not engine.start():
        print("[!] Voice listener could not start - missing audio libraries.")
        return

    print("[+] Voice listener started. Speak your command (Ctrl-C to exit).")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[+] Stopping voice listener...")
        engine.stop()
