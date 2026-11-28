"""ML Manager — central controller for all ML features in NOVA.

Import this in nova/ui.py (or main.py) to enable ML features:

    from nova.ml_manager import MLManager

    ml = MLManager()
    ml.start(bridge=hud_bridge)   # hud_bridge is the HudBridge QObject

The manager wires:
  • WhisperSTT   → used when NOVA is in offline STT mode
  • WakeWordDetector → fires bridge.wake_detected when "hey nova" heard
  • FaceRecognizer   → emits bridge.state_changed with user name / emotion
  • EmotionDetector  → analyses every user message for sentiment
  • LocalLLM         → available as ml.llm for offline answering
"""

from __future__ import annotations

import threading
from typing import Any


class MLManager:
    """High-level manager for all ML subsystems.

    Parameters
    ----------
    use_whisper   : bool   Enable offline Whisper STT
    use_wakeword  : bool   Enable wake-word detection
    use_face      : bool   Enable face recognition / emotion
    use_emotion   : bool   Enable text sentiment analysis
    use_local_llm : bool   Enable local Ollama LLM
    llm_model     : str    Ollama model name (default "llama3.2")
    face_dir      : str    Directory containing reference face images
    """

    def __init__(
        self,
        *,
        use_whisper:   bool = True,
        use_wakeword:  bool = True,
        use_face:      bool = True,
        use_emotion:   bool = True,
        use_local_llm: bool = True,
        llm_model:     str  = "llama3.2",
        face_dir:      str  = "data/faces",
        whisper_model: str  = "base",
    ) -> None:
        self._cfg = dict(
            use_whisper=use_whisper,
            use_wakeword=use_wakeword,
            use_face=use_face,
            use_emotion=use_emotion,
            use_local_llm=use_local_llm,
            llm_model=llm_model,
            face_dir=face_dir,
            whisper_model=whisper_model,
        )
        self.stt     = None   # WhisperSTT
        self.wakeword= None   # WakeWordDetector
        self.face    = None   # FaceRecognizer
        self.emotion = None   # EmotionDetector
        self.llm     = None   # LocalLLM
        self._bridge = None   # HudBridge Qt signal object

    # ── public API ───────────────────────────────────────────────────────────

    def start(self, bridge=None) -> None:
        """Initialise and start all enabled ML subsystems.

        Parameters
        ----------
        bridge : HudBridge | None
            If provided, ML events will emit Qt signals on this bridge
            (wake_detected, state_changed, transcript_received).
        """
        self._bridge = bridge
        cfg = self._cfg

        if cfg["use_whisper"]:
            self._init_whisper(cfg["whisper_model"])

        if cfg["use_wakeword"]:
            self._init_wakeword()

        if cfg["use_face"]:
            self._init_face(cfg["face_dir"])

        if cfg["use_emotion"]:
            self._init_emotion()

        if cfg["use_local_llm"]:
            self._init_llm(cfg["llm_model"])

        states = self.status()
        requested = {
            "whisper_stt": cfg["use_whisper"],
            "wake_word": cfg["use_wakeword"],
            "face_rec": cfg["use_face"],
            "emotion": cfg["use_emotion"],
            "local_llm": cfg["use_local_llm"],
        }
        ready = [name for name, enabled in requested.items() if enabled and states[name]]
        unavailable = [name for name, enabled in requested.items() if enabled and not states[name]]
        print("[MLManager] Initialized: " + (", ".join(ready) if ready else "none"))
        if unavailable:
            print("[MLManager] Unavailable: " + ", ".join(unavailable))
        if not cfg["use_wakeword"]:
            print("[MLManager] Wake phrase detection uses the main VoiceEngine microphone path.")

    def stop(self) -> None:
        """Stop background ML threads."""
        if self.wakeword:
            self.wakeword.stop()
        if self.face:
            self.face.stop()

    # ── Whisper STT ──────────────────────────────────────────────────────────

    def _init_whisper(self, model_name: str) -> None:
        try:
            from nova.ml_stt import WhisperSTT
            self.stt = WhisperSTT(model_name=model_name)
            print(f"[MLManager] Whisper STT ready (model={model_name})")
        except Exception as e:
            print(f"[MLManager] Whisper STT unavailable: {e}")

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        """Transcribe audio bytes → text via Whisper (or empty string)."""
        if self.stt:
            return self.stt.transcribe(audio_bytes, sample_rate)
        return ""

    # ── Wake Word ────────────────────────────────────────────────────────────

    def _init_wakeword(self) -> None:
        try:
            from nova.ml_wakeword import WakeWordDetector
            self.wakeword = WakeWordDetector(callback=self._on_wake)
            self.wakeword.start()
        except Exception as e:
            print(f"[MLManager] WakeWord unavailable: {e}")

    def _on_wake(self) -> None:
        print("[MLManager] 🎙️  Wake word detected!")
        if self._bridge:
            try:
                self._bridge.wake_detected.emit()
            except Exception:
                pass

    # ── Face Recognition ─────────────────────────────────────────────────────

    def _init_face(self, face_dir: str) -> None:
        try:
            from nova.ml_face import FaceRecognizer
            self.face = FaceRecognizer(known_face_dir=face_dir)
            self.face.start(
                on_recognized=self._on_face_recognized,
                on_unknown=self._on_face_unknown,
                on_lost=self._on_face_lost,
            )
        except Exception as e:
            print(f"[MLManager] FaceRec unavailable: {e}")

    def _on_face_recognized(self, name: str) -> None:
        print(f"[MLManager] 👤 Face recognised: {name}")
        if self._bridge:
            try:
                self._bridge.state_changed.emit(f"Hello, {name}! 👋")
            except Exception:
                pass

    def _on_face_unknown(self) -> None:
        print("[MLManager] 👤 Unknown face detected")

    def _on_face_lost(self) -> None:
        print("[MLManager] 👤 No face detected")

    # ── Emotion Detection ────────────────────────────────────────────────────

    def _init_emotion(self) -> None:
        try:
            from nova.ml_emotion import EmotionDetector
            self.emotion = EmotionDetector()
            print("[MLManager] Emotion detector ready")
        except Exception as e:
            print(f"[MLManager] Emotion detector unavailable: {e}")

    def analyse_message(self, text: str) -> dict[str, Any]:
        """Analyse sentiment of a user message. Returns {} on failure."""
        if self.emotion and text:
            result = self.emotion.analyse_text(text)
            emoji  = self.emotion.label_to_emoji(result.get("label", ""))
            print(f"[MLManager] 💭 Sentiment: {result.get('label')} {emoji}")
            return result
        return {}

    # ── Local LLM ────────────────────────────────────────────────────────────

    def _init_llm(self, model: str) -> None:
        try:
            from nova.ml_llm import LocalLLM
            self.llm = LocalLLM(model=model)
            if self.llm.is_available():
                print(f"[MLManager] Local LLM ready (model={model})")
            else:
                print(
                    f"[MLManager] Local LLM unavailable: Ollama is not reachable "
                    f"or model '{model}' is not installed. Start Ollama and run: ollama pull {model}"
                )
        except Exception as e:
            print(f"[MLManager] LocalLLM unavailable: {e}")

    def ask_local(self, question: str) -> str:
        """Ask the local LLM and return its reply (or empty string)."""
        if self.llm:
            return self.llm.chat(question)
        return ""

    # ── Status ───────────────────────────────────────────────────────────────

    def status(self) -> dict[str, bool]:
        llm_available = bool(self.llm and self.llm.is_available())
        return {
            "whisper_stt":  self.stt      is not None,
            "wake_word":    self.wakeword  is not None,
            "face_rec":     self.face      is not None,
            "emotion":      self.emotion   is not None,
            "local_llm":    llm_available,
        }
