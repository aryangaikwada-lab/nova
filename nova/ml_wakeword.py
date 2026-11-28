"""Wake Word Detection for NOVA using openWakeWord.

Runs in a background thread and fires a callback when "hey nova"
(or any configured wake word) is detected.

Usage:
    from nova.ml_wakeword import WakeWordDetector

    def on_wake():
        print("Wake word detected!")

    detector = WakeWordDetector(callback=on_wake)
    detector.start()
    # … later …
    detector.stop()
"""

from __future__ import annotations

import threading
import time
from typing import Callable

_CHUNK_SIZE    = 1280   # openWakeWord expects 80 ms frames @ 16 kHz
_SAMPLE_RATE   = 16000
_CHANNELS      = 1
_DTYPE         = "int16"

# Confidence threshold to trigger the wake word (0–1).
_THRESHOLD     = 0.5

# Models to load (set) — None means openWakeWord loads its built-ins.
# You can add "hey_nova" once you have a custom .onnx model.
_WAKEWORD_MODELS = None


class WakeWordDetector:
    """Listens to the microphone in a daemon thread and fires *callback*
    when the configured wake phrase is spotted.

    Parameters
    ----------
    callback : Callable[[], None]
        Called (in the detection thread) when a wake word is recognised.
    threshold : float
        Confidence score (0–1) required to trigger; default 0.5.
    """

    def __init__(
        self,
        callback: Callable[[], None],
        threshold: float = _THRESHOLD,
    ) -> None:
        self._callback  = callback
        self._threshold = threshold
        self._thread: threading.Thread | None = None
        self._running   = False

    # ── public API ───────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start listening in a background daemon thread."""
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True, name="WakeWordThread")
        self._thread.start()
        print("[WakeWord] Detector started — listening for wake phrase …")

    def stop(self) -> None:
        """Stop the detector."""
        self._running = False
        print("[WakeWord] Detector stopped.")

    # ── internal ─────────────────────────────────────────────────────────────

    def _run(self) -> None:
        try:
            import sounddevice as sd
            from openwakeword.model import Model

            model = Model(wakeword_models=_WAKEWORD_MODELS, inference_framework="onnx")

            with sd.InputStream(
                samplerate=_SAMPLE_RATE,
                channels=_CHANNELS,
                dtype=_DTYPE,
                blocksize=_CHUNK_SIZE,
            ) as stream:
                while self._running:
                    audio_chunk, _ = stream.read(_CHUNK_SIZE)
                    model.predict(audio_chunk.flatten())
                    for phrase, score in model.prediction_buffer.items():
                        # Some openWakeWord releases expose None while a model
                        # is warming up or when no prediction has been recorded.
                        if score is None:
                            continue
                        try:
                            recent_scores = score[-1:]
                        except (TypeError, IndexError):
                            continue
                        recent_max = max(recent_scores or [0])
                        if recent_max >= self._threshold:
                            print(f"[WakeWord] '{phrase}' detected (score={recent_max:.2f})")
                            model.reset()          # clear buffer to avoid repeat fires
                            try:
                                self._callback()
                            except Exception as cb_err:
                                print(f"[WakeWord] Callback error: {cb_err}")
                            time.sleep(1.5)        # brief cooldown
        except ImportError:
            print("[WakeWord] openwakeword not installed. Run: pip install openwakeword")
        except Exception as exc:
            print(f"[WakeWord] Error: {exc}")
