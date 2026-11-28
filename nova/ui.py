"""Sleek dark-blue glassmorphic voice card PyQt6 UI for NOVA."""

from __future__ import annotations

import html
import math
import os
import shutil
import threading
from datetime import datetime
from pathlib import Path

import requests
from PyQt6.QtCore import QObject, QPoint, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from nova.actions import PcController
from nova.brain import NovaBrain
from nova.config import (
    BASE_DIR,
    SUPPORTED_LANGUAGES,
    is_valid_api_key,
    load_settings,
    save_api_key,
    save_voice_settings,
)
from nova.documents import create_excel_sheet, create_pdf_doc, create_word_doc
from nova.gestures import GestureController
from nova.monitor import SystemMonitor
from nova.voice import ListeningMode, VoiceEngine


CARD_STYLESHEET = """
QDialog {
    background-color: #061026;
    color: #E8F1FF;
    font-family: "Segoe UI", sans-serif;
}
QLabel {
    color: #B7C8E6;
    font-family: "Segoe UI", sans-serif;
}
QComboBox, QLineEdit {
    background-color: rgba(12, 26, 58, 220);
    color: #F0F6FF;
    border: 1px solid rgba(110, 165, 255, 90);
    border-radius: 10px;
    padding: 7px 11px;
    font-size: 13px;
}
QComboBox:focus, QLineEdit:focus {
    border: 1px solid #5CA8FF;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox QAbstractItemView {
    background-color: #081634;
    color: #F0F6FF;
    selection-background-color: #163B80;
}
QPushButton {
    background-color: rgba(255, 255, 255, 20);
    color: #DCE9FF;
    border: 1px solid rgba(255, 255, 255, 32);
    border-radius: 10px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: rgba(80, 145, 255, 65);
    border: 1px solid rgba(130, 185, 255, 140);
    color: #FFFFFF;
}
QPushButton#CircleBtn {
    background-color: rgba(255, 255, 255, 22);
    color: #DCE8FF;
    border: 1px solid rgba(255, 255, 255, 35);
    border-radius: 15px;
    font-size: 13px;
    font-weight: 600;
    padding: 0px;
}
QPushButton#CircleBtn:hover {
    background-color: rgba(255, 255, 255, 45);
    color: #FFFFFF;
}
QPushButton#PillBtn {
    background-color: rgba(255, 255, 255, 16);
    color: #B6CBEF;
    border: 1px solid rgba(255, 255, 255, 28);
    border-radius: 13px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#PillBtn:hover {
    background-color: rgba(82, 145, 255, 60);
    color: #FFFFFF;
}
QTextBrowser {
    background-color: rgba(5, 12, 30, 195);
    border: 1px solid rgba(110, 165, 255, 55);
    border-radius: 12px;
    padding: 8px;
    color: #E2EEFF;
    font-size: 12px;
}
"""


class HudBridge(QObject):
    """Thread-safe signal bridge from background voice/AI workers to Qt UI."""

    transcript_received = pyqtSignal(str)
    wake_detected = pyqtSignal()
    state_changed = pyqtSignal(str)
    audio_level_changed = pyqtSignal(float)
    error_reported = pyqtSignal(str)
    timing_reported = pyqtSignal(str)
    assistant_reply = pyqtSignal(str, str, list)
    partial_reply = pyqtSignal(str)
    language_changed = pyqtSignal(str)
    shutdown_requested = pyqtSignal()


class WaveformWidget(QWidget):
    """Multi-layered glowing horizontal sine-wave visualizer matching the reference card."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(130)
        self._phase = 0.0
        self._target_level = 0.0
        self._smoothed_level = 0.0
        self._state = 'STANDBY ("HEY NOVA")'

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(20)

    def set_audio_level(self, level: float) -> None:
        self._target_level = max(0.0, min(1.0, level))

    def set_state(self, state: str) -> None:
        self._state = state
        self.update()

    def _tick(self) -> None:
        upper = self._state.upper()
        speed = 0.14 if ("SPEAKING" in upper or "HEARING" in upper) else 0.06
        if "THINKING" in upper:
            speed = 0.19
        self._phase += speed
        self._smoothed_level += (self._target_level - self._smoothed_level) * 0.24
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())
        cy = h * 0.52

        upper = self._state.upper()
        if "MUTED" in upper or "NO MICROPHONE" in upper:
            base_amp = h * 0.03
            primary_color = QColor(255, 105, 135, 180)
            secondary_color = QColor(180, 70, 105, 95)
        elif "THINKING" in upper:
            base_amp = h * (0.14 + 0.12 * math.sin(self._phase * 1.4) ** 2)
            primary_color = QColor(180, 225, 255, 240)
            secondary_color = QColor(65, 150, 255, 145)
        else:
            idle_breath = 0.08 + 0.025 * math.sin(self._phase * 0.6)
            base_amp = h * (idle_breath + self._smoothed_level * 0.34)
            primary_color = QColor(235, 246, 255, 245)
            secondary_color = QColor(58, 145, 255, 145)

        layers = [
            (0.95, 2.3, 0.0, 1.0, secondary_color, 1.3),
            (1.20, 1.8, 1.3, 0.72, QColor(85, 165, 255, 115), 1.2),
            (0.70, 3.1, 2.5, 0.52, QColor(125, 200, 255, 95), 1.0),
            (-0.85, 2.6, 0.8, 0.65, QColor(45, 115, 255, 110), 1.1),
            (1.00, 2.1, 0.35, 1.0, primary_color, 2.2),
        ]

        steps = 110
        margin_x = 18.0
        span_w = max(10.0, w - margin_x * 2)

        for amp_scale, freq, phase_off, alpha_scale, color, width in layers:
            path = QPainterPath()
            for idx in range(steps + 1):
                u = idx / steps
                x = margin_x + u * span_w
                # Bell-shaped envelope so waves taper cleanly at left/right edges
                envelope = math.sin(math.pi * u) ** 1.8
                y_off = (
                    math.sin(u * math.pi * freq * 2.0 + self._phase + phase_off)
                    * base_amp
                    * amp_scale
                    * envelope
                )
                pt = QPointF(x, cy + y_off)
                if idx == 0:
                    path.moveTo(pt)
                else:
                    path.lineTo(pt)

            c = QColor(color)
            c.setAlpha(int(c.alpha() * alpha_scale))
            painter.setPen(QPen(c, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)


class MicButton(QPushButton):
    """Crisp circular white microphone button with subtle outer glow."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(62, 62)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._muted = False
        self._active = False

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        self.update()

    def set_active(self, active: bool) -> None:
        self._active = active
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        cx = self.width() / 2.0
        cy = self.height() / 2.0

        halo_r = 30.0
        halo = QRadialGradient(QPointF(cx, cy), halo_r)
        if self._muted:
            halo.setColorAt(0.55, QColor(255, 85, 115, 120))
        elif self._active:
            halo.setColorAt(0.55, QColor(120, 210, 255, 175))
        else:
            halo.setColorAt(0.55, QColor(90, 155, 255, 120))
        halo.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setBrush(halo)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), halo_r, halo_r)

        btn_r = 24.0 if not self.isDown() else 22.5
        bg = QColor("#FFE3EA") if self._muted else QColor("#FFFFFF")
        painter.setBrush(bg)
        painter.setPen(QPen(QColor(220, 236, 255, 200), 1.2))
        painter.drawEllipse(QPointF(cx, cy), btn_r, btn_r)

        # Draw crisp vector microphone icon
        ink = QColor("#B0183A") if self._muted else QColor("#0B1426")
        painter.setPen(QPen(ink, 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)

        # Mic capsule
        painter.drawRoundedRect(QRectF(cx - 3.6, cy - 9.0, 7.2, 11.5), 3.6, 3.6)
        # Mic cradle arc
        painter.drawArc(QRectF(cx - 6.8, cy - 4.5, 13.6, 11.5), 180 * 16, 180 * 16)
        # Stand stem + base
        painter.drawLine(QPointF(cx, cy + 7.2), QPointF(cx, cy + 10.6))
        painter.drawLine(QPointF(cx - 4.2, cy + 10.6), QPointF(cx + 4.2, cy + 10.6))

        if self._muted:
            painter.drawLine(QPointF(cx - 7.5, cy + 7.5), QPointF(cx + 7.5, cy - 7.5))


class GlassCardFrame(QFrame):
    """Floating rounded glass card with deep-blue radial bottom glow and subtle dot grid."""

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 24.0, 24.0)
        painter.setClipPath(clip)

        # Base dark-blue vertical gradient
        base_grad = QLinearGradient(QPointF(0, 0), QPointF(0, rect.height()))
        base_grad.setColorAt(0.0, QColor("#081632"))
        base_grad.setColorAt(0.55, QColor("#07132D"))
        base_grad.setColorAt(1.0, QColor("#06266E"))
        painter.fillRect(rect, base_grad)

        # Vibrant cobalt bottom-center glow
        glow = QRadialGradient(
            QPointF(rect.width() * 0.5, rect.height() * 0.96),
            rect.width() * 0.72,
        )
        glow.setColorAt(0.0, QColor(20, 105, 255, 215))
        glow.setColorAt(0.55, QColor(12, 65, 195, 110))
        glow.setColorAt(1.0, QColor(5, 15, 40, 0))
        painter.fillRect(rect, glow)

        # Subtle dot matrix texture in the lower half
        spacing = 12
        start_y = int(rect.height() * 0.54)
        for y in range(start_y, int(rect.height()) - 8, spacing):
            alpha_y = (y - start_y) / max(1.0, rect.height() - start_y)
            dot_alpha = int(18 + 30 * alpha_y)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(170, 210, 255, dot_alpha))
            for x in range(14, int(rect.width()) - 10, spacing):
                painter.drawEllipse(QPointF(x, y), 0.9, 0.9)

        # Crisp subtle glass border
        painter.setClipping(False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(135, 180, 255, 65), 1.1))
        painter.drawRoundedRect(rect, 24.0, 24.0)


class ApiKeyDialog(QDialog):
    """Modal dialog for configuring GEMINI_API_KEY and model in .env."""

    def __init__(self, current_key: str, current_model: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Configure Gemini API Key")
        self.setMinimumWidth(420)
        self.setStyleSheet(CARD_STYLESHEET)

        layout = QVBoxLayout(self)
        info = QLabel(
            "Paste your Google AI Studio Gemini API key below. "
            "It is saved locally to NOVA/.env and never shared."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        self.key_input = QLineEdit()
        self.key_input.setPlaceholderText("AIza...")
        self.key_input.setEchoMode(QLineEdit.EchoMode.Password)
        if is_valid_api_key(current_key):
            self.key_input.setText(current_key)
        layout.addWidget(QLabel("GEMINI_API_KEY"))
        layout.addWidget(self.key_input)

        self.model_input = QLineEdit(current_model)
        layout.addWidget(QLabel("GEMINI_MODEL"))
        layout.addWidget(self.model_input)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class VoiceSettingsSignals(QObject):
    """Signals for non-blocking voice-provider checks in the settings dialog."""

    check_finished = pyqtSignal(str)


class SettingsDialog(QDialog):
    """Scrollable settings, voice configuration, and ML readiness panel."""

    def __init__(self, parent: NovaWindow) -> None:
        super().__init__(parent)
        self.nova = parent
        self.setWindowTitle("NOVA Controls & Settings")
        self.setMinimumSize(440, 620)
        self.resize(480, 760)
        self.setStyleSheet(CARD_STYLESHEET)

        outer = QVBoxLayout(self)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(9)
        scroll.setWidget(content)
        outer.addWidget(scroll)

        layout.addWidget(QLabel("Language"))
        self.lang_combo = QComboBox()
        for code, cfg in SUPPORTED_LANGUAGES.items():
            self.lang_combo.addItem(f"{cfg.name} ({cfg.native_name})", code)
        idx = self.lang_combo.findData(parent.current_lang.code)
        if idx >= 0:
            self.lang_combo.setCurrentIndex(idx)
        self.lang_combo.currentIndexChanged.connect(self._on_lang_changed)
        layout.addWidget(self.lang_combo)

        layout.addWidget(QLabel("Voice Activation Mode"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem('Always-On "Hey NOVA"', ListeningMode.WAKE_WORD.value)
        self.mode_combo.addItem("Push-to-Talk Button", ListeningMode.PUSH_TO_TALK.value)
        self.mode_combo.addItem("Continuous Listening", ListeningMode.CONTINUOUS.value)
        m_idx = self.mode_combo.findData(parent.voice.mode.value)
        if m_idx >= 0:
            self.mode_combo.setCurrentIndex(m_idx)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        layout.addWidget(self.mode_combo)

        layout.addWidget(QLabel("AI Model Provider"))
        self.provider_combo = QComboBox()
        self.provider_combo.addItem("Google Gemini", "gemini")
        self.provider_combo.addItem("OpenAI / Compatible", "openai")
        p_idx = self.provider_combo.findData(parent.brain.provider)
        if p_idx >= 0:
            self.provider_combo.setCurrentIndex(p_idx)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        layout.addWidget(self.provider_combo)

        layout.addWidget(QLabel("Speech Recognition (STT)"))
        self.stt_combo = QComboBox()
        for label, value in (
            ("ElevenLabs Scribe", "elevenlabs"),
            ("Gemini", "gemini"),
            ("Google Speech", "google"),
            ("Gemini with Google fallback", "auto"),
        ):
            self.stt_combo.addItem(label, value)
        stt_value = (os.getenv("NOVA_STT_PROVIDER") or "elevenlabs").strip().lower()
        self.stt_combo.setCurrentIndex(max(0, self.stt_combo.findData(stt_value)))
        layout.addWidget(self.stt_combo)

        layout.addWidget(QLabel("Spoken Replies (TTS)"))
        self.tts_combo = QComboBox()
        for label, value in (
            ("ElevenLabs Voice", "elevenlabs"),
            ("Microsoft Edge Neural Voice", "edge"),
            ("Windows SAPI", "sapi"),
            ("Google TTS", "gtts"),
        ):
            self.tts_combo.addItem(label, value)
        tts_value = (os.getenv("NOVA_TTS_PROVIDER") or "elevenlabs").strip().lower()
        self.tts_combo.setCurrentIndex(max(0, self.tts_combo.findData(tts_value)))
        layout.addWidget(self.tts_combo)

        layout.addWidget(QLabel("ElevenLabs Speech Model"))
        self.tts_model_combo = QComboBox()
        self.tts_model_combo.addItem("Flash — faster replies", "eleven_flash_v2_5")
        self.tts_model_combo.addItem("Multilingual — expressive voice", "eleven_multilingual_v2")
        self.tts_model_combo.addItem("Turbo — low latency", "eleven_turbo_v2_5")
        model_value = (os.getenv("NOVA_TTS_MODEL") or "eleven_flash_v2_5").strip()
        self.tts_model_combo.setCurrentIndex(max(0, self.tts_model_combo.findData(model_value)))
        layout.addWidget(self.tts_model_combo)

        layout.addWidget(QLabel("Wait after speech before sending"))
        self.silence_timeout_input = QDoubleSpinBox()
        self.silence_timeout_input.setRange(0.30, 1.50)
        self.silence_timeout_input.setSingleStep(0.05)
        self.silence_timeout_input.setDecimals(2)
        self.silence_timeout_input.setSuffix(" s")
        try:
            silence_timeout = float(os.getenv("NOVA_SILENCE_TIMEOUT") or "0.85")
        except ValueError:
            silence_timeout = 0.85
        self.silence_timeout_input.setValue(silence_timeout)
        layout.addWidget(self.silence_timeout_input)

        layout.addWidget(QLabel("ElevenLabs Secret API Key (masked; leave blank to keep saved key)"))
        self.eleven_key_input = QLineEdit()
        self.eleven_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.eleven_key_input.setPlaceholderText("Paste secret key beginning with sk_ to replace")
        layout.addWidget(self.eleven_key_input)

        layout.addWidget(QLabel("ElevenLabs Voice ID (needed for spoken replies)"))
        self.voice_id_input = QLineEdit(os.getenv("ELEVENLABS_VOICE_ID") or "")
        self.voice_id_input.setPlaceholderText("Voice ID from your ElevenLabs account")
        layout.addWidget(self.voice_id_input)

        voice_buttons = QHBoxLayout()
        self.save_voice_btn = QPushButton("Save Voice Settings")
        self.save_voice_btn.clicked.connect(self._save_voice_settings)
        voice_buttons.addWidget(self.save_voice_btn)
        self.check_voice_btn = QPushButton("Check ElevenLabs")
        self.check_voice_btn.clicked.connect(self._check_elevenlabs)
        voice_buttons.addWidget(self.check_voice_btn)
        layout.addLayout(voice_buttons)

        self.voice_status_label = QLabel()
        self.voice_status_label.setWordWrap(True)
        self.voice_status_label.setStyleSheet("padding: 8px; background: rgba(5, 12, 30, 150); border-radius: 8px;")
        layout.addWidget(self.voice_status_label)

        layout.addWidget(QLabel("Machine Learning Readiness"))
        self.ml_status_label = QLabel()
        self.ml_status_label.setWordWrap(True)
        self.ml_status_label.setStyleSheet("padding: 8px; background: rgba(5, 12, 30, 150); border-radius: 8px;")
        layout.addWidget(self.ml_status_label)
        self._elevenlabs_check_result = ""
        self._signals = VoiceSettingsSignals()
        self._signals.check_finished.connect(self._on_elevenlabs_check_finished)
        self.stt_combo.currentIndexChanged.connect(lambda _i: self._refresh_readiness())
        self.tts_combo.currentIndexChanged.connect(lambda _i: self._refresh_readiness())
        self._refresh_readiness()

        toggles = QHBoxLayout()
        study_btn = QPushButton("Exit Study Mode" if parent.brain.study_mode else "Start Study Mode")
        study_btn.clicked.connect(self._toggle_study)
        toggles.addWidget(study_btn)
        mon_btn = QPushButton("Stop Monitor" if parent.monitor.enabled else "Start Monitor")
        mon_btn.clicked.connect(self._toggle_monitor)
        toggles.addWidget(mon_btn)
        layout.addLayout(toggles)

        gesture_btn = QPushButton(
            "Stop Webcam Gestures" if parent.gestures.is_running else "Start Webcam Gestures"
        )
        gesture_btn.clicked.connect(self._toggle_gestures)
        layout.addWidget(gesture_btn)

        layout.addWidget(QLabel("Quick Actions"))
        grid = QGridLayout()
        quick_actions = [
            ("Spotify", "open spotify"),
            ("WhatsApp", "open whatsapp"),
            ("Weather", "weather"),
            ("Schedule", "show schedule"),
            ("Check Email", "check email"),
            ("Downloads", "open downloads"),
        ]
        for i, (label, cmd) in enumerate(quick_actions):
            btn = QPushButton(label)
            btn.clicked.connect(lambda _c=False, c=cmd: self._run_quick(c))
            grid.addWidget(btn, i // 2, i % 2)
        layout.addLayout(grid)

        row = QHBoxLayout()
        api_btn = QPushButton("Set Gemini API Key")
        api_btn.clicked.connect(parent._open_api_dialog)
        row.addWidget(api_btn)
        reset_btn = QPushButton("New Chat Session")
        reset_btn.clicked.connect(parent._reset_chat)
        row.addWidget(reset_btn)
        layout.addLayout(row)

    def _refresh_readiness(self) -> None:
        key = (os.getenv("ELEVENLABS_API_KEY") or "").strip()
        voice_id = (os.getenv("ELEVENLABS_VOICE_ID") or "").strip()
        if not key:
            key_status = "missing"
        elif not key.startswith("sk_"):
            key_status = "format looks wrong: use the secret API key, not the key ID (secret starts sk_)"
        else:
            key_status = "saved (format looks correct; use Check ElevenLabs to validate)"
        voice_status = "set" if voice_id and not voice_id.lower().startswith(("paste_", "your_")) else "missing"
        self.voice_status_label.setText(
            f"Gemini chat: {'ready' if self.nova.brain.is_ready else 'key/model not configured'}\n"
            f"ElevenLabs key: {key_status}\n"
            f"ElevenLabs voice ID: {voice_status}\n"
            f"Selected voice path: STT {self.stt_combo.currentData()} / TTS {self.tts_combo.currentData()}"
            f" / silence wait {self.silence_timeout_input.value():.2f}s"
            + (f"\nConnection check: {self._elevenlabs_check_result}" if self._elevenlabs_check_result else "")
        )

        model = (os.getenv("NOVA_WHISPER_MODEL") or "base").strip()
        whisper_cached = (Path.home() / ".cache" / "whisper" / f"{model}.pt").is_file()
        sentiment_cached = (
            Path.home() / ".cache" / "huggingface" / "hub"
            / "models--distilbert-base-uncased-finetuned-sst-2-english"
        ).is_dir()
        face_dir = BASE_DIR / "data" / "faces"
        face_count = len(list(face_dir.glob("*.jpg")) + list(face_dir.glob("*.png"))) if face_dir.exists() else 0
        gesture_ready = (BASE_DIR / "gesture_control" / "models" / "gesture_lstm_best.pth").is_file()
        ollama_ready = shutil.which("ollama") is not None
        self.ml_status_label.setText(
            "Wake phrase: main voice listener (Hey NOVA)\n"
            f"Offline Whisper ({model}): {'cached' if whisper_cached else 'not cached; cloud STT remains available'}\n"
            f"Neural sentiment model: {'cached' if sentiment_cached else 'keyword fallback'}\n"
            f"Face recognition: {face_count} reference photo(s) in data/faces\n"
            f"Gesture model: {'available' if gesture_ready else 'missing'}\n"
            f"Ollama CLI: {'installed; model/service still needs setup' if ollama_ready else 'not installed (optional; Gemini is primary)'}"
        )

    def _save_voice_settings(self) -> None:
        try:
            save_voice_settings(
                api_key=self.eleven_key_input.text().strip() or None,
                voice_id=self.voice_id_input.text(),
                stt_provider=str(self.stt_combo.currentData()),
                tts_provider=str(self.tts_combo.currentData()),
                tts_model=str(self.tts_model_combo.currentData()),
                silence_timeout=self.silence_timeout_input.value(),
            )
            self.nova.voice.set_silence_timeout(self.silence_timeout_input.value())
            self.eleven_key_input.clear()
            self._refresh_readiness()
            self.nova._append_log("SYSTEM", "Voice settings saved locally to NOVA/.env.")
        except Exception as exc:
            self.nova._on_error(f"Could not save voice settings: {exc}")

    def _check_elevenlabs(self) -> None:
        key = self.eleven_key_input.text().strip() or (os.getenv("ELEVENLABS_API_KEY") or "").strip()
        voice_id = self.voice_id_input.text().strip() or (os.getenv("ELEVENLABS_VOICE_ID") or "").strip()
        if not key:
            self._on_elevenlabs_check_finished("Add an ElevenLabs secret API key, then check again.")
            return
        self.check_voice_btn.setEnabled(False)
        self.voice_status_label.setText("Checking ElevenLabs credentials and voice ID…")

        def check() -> None:
            try:
                response = requests.get(
                    "https://api.elevenlabs.io/v1/voices",
                    headers={"xi-api-key": key},
                    timeout=(5, 15),
                )
                if response.ok:
                    voices = response.json().get("voices") or []
                    found = any(v.get("voice_id") == voice_id for v in voices)
                    message = "ElevenLabs key is valid; configured voice ID was found." if found else (
                        "ElevenLabs key is valid, but this voice ID was not found in the account."
                    )
                else:
                    try:
                        detail = response.json().get("detail") or {}
                        code = detail.get("status") if isinstance(detail, dict) else ""
                    except ValueError:
                        code = ""
                    if code == "api_key_id_used_as_api_key":
                        message = "This is an API key ID, not the secret key. Use the secret beginning with sk_."
                    elif code == "missing_permissions":
                        message = (
                            "ElevenLabs accepted the key, but it lacks voices_read for this voice check. "
                            "Enable voices_read, speech_to_text, and text_to_speech in that key's permissions."
                        )
                    elif response.status_code == 401:
                        message = "ElevenLabs rejected the key. Create or rotate a secret API key."
                    else:
                        message = f"ElevenLabs check failed (HTTP {response.status_code})."
            except requests.RequestException as exc:
                message = f"Could not reach ElevenLabs ({type(exc).__name__})."
            self._signals.check_finished.emit(message)

        threading.Thread(target=check, name="NovaElevenLabsCheck", daemon=True).start()

    def _on_elevenlabs_check_finished(self, message: str) -> None:
        self.check_voice_btn.setEnabled(True)
        self._elevenlabs_check_result = message
        self._refresh_readiness()

    def _on_provider_changed(self) -> None:
        prov = self.provider_combo.currentData()
        if prov:
            ok, msg = self.nova.brain.switch_model(prov)
            self.nova._append_log("SYSTEM", msg)
            self.nova._format_card_message(msg)

    def _toggle_study(self) -> None:
        cmd = "exit study mode" if self.nova.brain.study_mode else "start study mode on general science"
        self._run_quick(cmd)

    def _toggle_monitor(self) -> None:
        cmd = "stop monitoring" if self.nova.monitor.enabled else "start monitoring"
        self._run_quick(cmd)

    def _toggle_gestures(self) -> None:
        cmd = "stop gesture control" if self.nova.gestures.is_running else "start gesture control"
        self._run_quick(cmd)

    def _on_lang_changed(self) -> None:
        code = self.lang_combo.currentData()
        if code:
            self.nova._apply_language_ui(code)

    def _on_mode_changed(self) -> None:
        val = self.mode_combo.currentData()
        if val:
            self.nova.voice.set_mode(ListeningMode(val))

    def _run_quick(self, cmd: str) -> None:
        self.nova._submit_command(cmd, speak_reply=False)
        self.close()


class NovaWindow(QMainWindow):
    """Floating dark-blue glassmorphic voice assistant card for NOVA."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("NOVA — Personal AI Voice Assistant")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.resize(400, 560)
        self.setStyleSheet(CARD_STYLESHEET)

        self._drag_pos: QPoint | None = None
        self._muted = False
        self._drawer_open = False

        api_key, model = load_settings()
        self.current_lang = SUPPORTED_LANGUAGES["en"]
        self.controller = PcController()
        self.brain = NovaBrain(api_key=api_key, model=model, language=self.current_lang)
        self.monitor = SystemMonitor()
        self.gestures = GestureController(
            on_status=lambda s: self.bridge.state_changed.emit(s),
            on_error=lambda e: self.bridge.error_reported.emit(e),
        )

        self.bridge = HudBridge()
        self.bridge.transcript_received.connect(self._on_voice_transcript)
        self.bridge.wake_detected.connect(self._on_wake_detected)
        self.bridge.state_changed.connect(self._on_state_changed)
        self.bridge.audio_level_changed.connect(self._on_audio_level)
        self.bridge.error_reported.connect(self._on_error)
        self.bridge.timing_reported.connect(self._on_timing)
        self.bridge.assistant_reply.connect(self._on_assistant_reply)
        self.bridge.partial_reply.connect(self._on_partial_reply)
        self.bridge.language_changed.connect(self._apply_language_ui)
        self.bridge.shutdown_requested.connect(self.close)

        self.voice = VoiceEngine(
            language=self.current_lang,
            mode=ListeningMode.WAKE_WORD,
            on_transcript=self.bridge.transcript_received.emit,
            on_wake=self.bridge.wake_detected.emit,
            on_state_change=self.bridge.state_changed.emit,
            on_audio_level=self.bridge.audio_level_changed.emit,
            on_error=self.bridge.error_reported.emit,
            on_timing=self.bridge.timing_reported.emit,
            transcribe_audio=self.brain.transcribe_audio,
        )

        self._build_ui()
        self._bg_timer = QTimer(self)
        self._bg_timer.timeout.connect(self._poll_background_events)
        self._bg_timer.start(5000)
        QTimer.singleShot(250, self._startup_sequence)

    def _build_ui(self) -> None:
        outer_host = QWidget()
        self.setCentralWidget(outer_host)
        host_layout = QVBoxLayout(outer_host)
        host_layout.setContentsMargins(10, 10, 10, 10)

        self.card = GlassCardFrame()
        host_layout.addWidget(self.card)

        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(24, 18, 24, 22)
        card_layout.setSpacing(10)

        # Top control row (minimalist status + settings + chat drawer + close '×')
        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        self.status_lbl = QLabel('STANDBY • "HEY NOVA"')
        self.status_lbl.setStyleSheet(
            "color: rgba(165, 195, 245, 190); font-size: 10px; "
            "font-weight: 700; letter-spacing: 1.4px;"
        )
        top_row.addWidget(self.status_lbl)
        top_row.addStretch()

        self.chat_toggle_btn = QPushButton("Chat")
        self.chat_toggle_btn.setObjectName("PillBtn")
        self.chat_toggle_btn.clicked.connect(self._toggle_drawer)
        top_row.addWidget(self.chat_toggle_btn)

        self.settings_btn = QPushButton("⚙")
        self.settings_btn.setObjectName("CircleBtn")
        self.settings_btn.setFixedSize(30, 30)
        self.settings_btn.setToolTip("Settings, Language & Quick Actions")
        self.settings_btn.clicked.connect(self._open_settings)
        top_row.addWidget(self.settings_btn)

        close_btn = QPushButton("×")
        close_btn.setObjectName("CircleBtn")
        close_btn.setFixedSize(30, 30)
        close_btn.setToolTip("Close NOVA")
        close_btn.clicked.connect(self.close)
        top_row.addWidget(close_btn)
        card_layout.addLayout(top_row)

        # Live conversational transcript display (muted context + bright white active focus)
        self.transcript_lbl = QLabel()
        self.transcript_lbl.setWordWrap(True)
        self.transcript_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.transcript_lbl.setMinimumHeight(140)
        self.transcript_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.transcript_lbl.setStyleSheet(
            "font-size: 19px; line-height: 1.35; padding-top: 8px; background: transparent;"
        )
        self._set_display_text(
            "Say 'Hey NOVA' or tap the mic to start talking.",
            "NOVA is ready.",
        )
        card_layout.addWidget(self.transcript_lbl, stretch=2)

        # Multi-layered glowing sine-wave visualizer
        self.waveform = WaveformWidget()
        card_layout.addWidget(self.waveform, stretch=2)

        # Collapsible text input & history drawer (hidden by default to keep card ultra-clean)
        self.drawer = QWidget()
        drawer_layout = QVBoxLayout(self.drawer)
        drawer_layout.setContentsMargins(0, 4, 0, 4)
        drawer_layout.setSpacing(6)

        self.chat_log = QTextBrowser()
        self.chat_log.setOpenExternalLinks(True)
        self.chat_log.setMaximumHeight(130)
        drawer_layout.addWidget(self.chat_log)

        input_row = QHBoxLayout()
        attach_btn = QPushButton("📎")
        attach_btn.setToolTip("Analyze a PDF or Image")
        attach_btn.setFixedWidth(36)
        attach_btn.clicked.connect(self._attach_file)
        input_row.addWidget(attach_btn)

        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Type a message or command...")
        self.text_input.returnPressed.connect(self._on_send_text)
        input_row.addWidget(self.text_input, stretch=1)

        send_btn = QPushButton("Send")
        send_btn.clicked.connect(self._on_send_text)
        input_row.addWidget(send_btn)
        drawer_layout.addLayout(input_row)

        self.drawer.setVisible(False)
        card_layout.addWidget(self.drawer)

        # Bottom centered circular white microphone button + subtle mute pill
        bottom_row = QHBoxLayout()
        bottom_row.addStretch()

        self.mic_btn = MicButton()
        self.mic_btn.setToolTip("Click to speak / interrupt (Right-click or Mute button to mute)")
        self.mic_btn.clicked.connect(self._on_push_to_talk)
        bottom_row.addWidget(self.mic_btn)

        bottom_row.addStretch()
        card_layout.addLayout(bottom_row)

        self.mute_pill = QPushButton("Mute Mic")
        self.mute_pill.setObjectName("PillBtn")
        self.mute_pill.clicked.connect(self._toggle_mute)
        mute_row = QHBoxLayout()
        mute_row.addStretch()
        mute_row.addWidget(self.mute_pill)
        mute_row.addStretch()
        card_layout.addLayout(mute_row)

    def _set_display_text(self, muted_lead: str, highlight_tail: str) -> None:
        safe_lead = html.escape(muted_lead)
        safe_tail = html.escape(highlight_tail)
        self.transcript_lbl.setText(
            f"<span style='color:#7E93BA;font-weight:400;'>{safe_lead}</span> "
            f"<span style='color:#FFFFFF;font-weight:600;'>{safe_tail}</span>"
        )

    def _format_card_message(self, text: str) -> None:
        words = text.strip().split()
        if len(words) <= 4:
            self._set_display_text("", text.strip())
            return
        split_idx = max(1, len(words) - max(2, len(words) // 3))
        lead = " ".join(words[:split_idx])
        tail = " ".join(words[split_idx:])
        self._set_display_text(lead, tail)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_pos = None
        super().mouseReleaseEvent(event)

    def _startup_sequence(self) -> None:
        started = self.voice.start()
        stt_provider = (os.getenv("NOVA_STT_PROVIDER") or "elevenlabs").strip().upper()
        self._append_log("SYSTEM", f"Speech-to-text provider: {stt_provider}.")
        self._append_log("SYSTEM", self.current_lang.greeting)
        self._format_card_message(self.current_lang.greeting)
        if not self.brain.is_ready:
            self._append_log(
                "SYSTEM",
                "Gemini API key not configured yet. Open ⚙ -> Set Gemini API Key.",
            )
        if started:
            threading.Thread(
                target=self.voice.speak,
                args=(self.current_lang.greeting,),
                daemon=True,
            ).start()

    def _toggle_drawer(self) -> None:
        self._drawer_open = not self._drawer_open
        self.drawer.setVisible(self._drawer_open)
        self.resize(400, 700 if self._drawer_open else 560)
        if self._drawer_open:
            self.text_input.setFocus()

    def _open_settings(self) -> None:
        SettingsDialog(self).exec()

    def _open_api_dialog(self) -> None:
        dlg = ApiKeyDialog(self.brain.api_key, self.brain.model, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            new_key = dlg.key_input.text().strip()
            new_model = dlg.model_input.text().strip() or self.brain.model
            if new_key:
                try:
                    save_api_key(new_key, new_model)
                    self.brain.configure(new_key, new_model)
                except Exception as exc:
                    self._on_error(f"Could not configure Gemini: {exc}")
                    return
                self._append_log("SYSTEM", f"Gemini configuration updated ({new_model}).")
                self._format_card_message(f"Gemini updated to {new_model}.")
                if not self.brain.is_ready:
                    self._on_error("Gemini did not initialize. Check the API key and model name.")

    def _reset_chat(self) -> None:
        self.brain.reset_session()
        self.chat_log.clear()
        self._append_log("SYSTEM", "Session memory cleared.")
        self._format_card_message("Session memory cleared. How can I help?")

    def _apply_language_ui(self, code: str) -> None:
        cfg = SUPPORTED_LANGUAGES.get(code)
        if not cfg:
            return
        self.current_lang = cfg
        self.brain.set_language(cfg)
        self.voice.set_language(cfg)

    def _on_push_to_talk(self) -> None:
        self.voice.stop_speaking()
        if self._muted:
            self._toggle_mute()
        self.voice.trigger_push_to_talk()
        self._on_state_changed("LISTENING (ACTIVE)")

    def _toggle_mute(self) -> None:
        self._muted = not self._muted
        self.voice.set_muted(self._muted)
        self.mic_btn.set_muted(self._muted)
        self.mute_pill.setText("Unmute Mic" if self._muted else "Mute Mic")

    def _on_send_text(self) -> None:
        text = self.text_input.text().strip()
        if not text:
            return
        self.text_input.clear()
        self._submit_command(text, speak_reply=True)

    def _on_voice_transcript(self, transcript: str) -> None:
        self._submit_command(transcript, speak_reply=True)

    def _on_wake_detected(self) -> None:
        self._append_log("SYSTEM", 'Wake word "Hey NOVA" detected.')
        self._format_card_message(self.current_lang.wake_ack)
        threading.Thread(
            target=self.voice.speak,
            args=(self.current_lang.wake_ack,),
            daemon=True,
        ).start()

    def _on_state_changed(self, state: str) -> None:
        self.status_lbl.setText(state)
        self.waveform.set_state(state)
        self.mic_btn.set_active("LISTENING" in state.upper() or "HEARING" in state.upper())

    def _on_audio_level(self, level: float) -> None:
        self.waveform.set_audio_level(level)

    def _on_error(self, msg: str) -> None:
        self._append_log("SYSTEM", msg)
        self._format_card_message(msg)

    def _on_timing(self, msg: str) -> None:
        self._append_log("SYSTEM", f"Timing: {msg}")

    def _submit_command(self, text: str, speak_reply: bool = True) -> None:
        self.voice.stop_speaking()
        self._partial_reply_text = ""
        self._append_log("USER", text)
        self._format_card_message(text)
        self._on_state_changed("THINKING...")
        threading.Thread(
            target=self._run_command_safely,
            args=(text, speak_reply),
            daemon=True,
        ).start()

    def _run_command_safely(self, text: str, speak_reply: bool) -> None:
        """Keep command failures visible instead of silently losing the worker thread."""
        try:
            self._process_in_worker(text, speak_reply)
        except Exception as exc:
            message = f"I couldn't process that request: {exc}"
            self.bridge.assistant_reply.emit("NOVA", message, [])
            if speak_reply:
                self.voice.speak(message)

    def _attach_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select PDF or Image for NOVA",
            str(Path.home()),
            "Documents & Images (*.pdf *.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if not file_path:
            return
        ext = Path(file_path).suffix.lower()
        cmd = f"read pdf {file_path}" if ext == ".pdf" else f"analyze image {file_path}"
        self._submit_command(cmd, speak_reply=True)

    def _poll_background_events(self) -> None:
        for alert in self.monitor.check_once():
            self._append_log("SYSTEM", alert)
            self._format_card_message(alert)
        for item in self.controller.calendar.pop_due_reminders():
            msg = f"Reminder: {item.title}"
            self._append_log("SYSTEM", msg)
            self._format_card_message(msg)
            threading.Thread(target=self.voice.speak, args=(msg,), daemon=True).start()

    def _process_in_worker(self, text: str, speak_reply: bool) -> None:
        action = self.controller.handle_command(text)

        if action.should_exit:
            farewell = self.current_lang.farewell
            self.bridge.assistant_reply.emit("NOVA", farewell, [])
            if speak_reply:
                self.voice.speak(farewell)
            self.bridge.shutdown_requested.emit()
            return

        if action.new_language is not None:
            self.bridge.language_changed.emit(action.new_language.code)

        if action.study_mode_change is not None:
            enabled, topic = action.study_mode_change
            self.brain.set_study_mode(enabled, topic)

        if action.monitor_change is not None:
            enabled, folder = action.monitor_change
            self.monitor.set_enabled(enabled)
            if folder is not None:
                self.monitor.watch_folder(folder)

        if action.gesture_change is not None:
            if action.gesture_change:
                _ok, msg = self.gestures.start()
            else:
                self.gestures.stop()
                msg = action.response_text or "Webcam gesture control stopped."
            self.bridge.assistant_reply.emit("NOVA", msg, [])
            if speak_reply:
                self.voice.speak(msg)
            return

        if action.model_switch is not None:
            provider, model_name = action.model_switch
            _ok, msg = self.brain.switch_model(provider, model_name)
            self.bridge.assistant_reply.emit("NOVA", msg, [])
            if speak_reply:
                self.voice.speak(msg)
            return

        if action.image_path is not None:
            reply = self.brain.analyze_image(action.image_path, action.ai_prompt or "Describe this image.")
            self.bridge.assistant_reply.emit("NOVA", reply, [])
            if speak_reply:
                self.voice.speak(reply)
            return

        if action.doc_create is not None:
            fmt, topic = action.doc_create
            reply = self._generate_document(fmt, topic)
            self.bridge.assistant_reply.emit("NOVA", reply, [])
            if speak_reply:
                self.voice.speak(reply)
            return

        if action.handled:
            self.bridge.assistant_reply.emit("NOVA", action.response_text, [])
            if speak_reply:
                self.voice.speak(action.response_text)
            return

        prompt_to_send = action.ai_prompt or text
        speech_stream = self.voice.begin_streaming_speech() if speak_reply else None

        def on_model_chunk(chunk: str) -> None:
            self.bridge.partial_reply.emit(chunk)
            if speech_stream is not None:
                speech_stream.write(chunk)

        try:
            reply, hits = self.brain.ask(
                prompt_to_send,
                search_query=action.search_query,
                on_chunk=on_model_chunk,
                on_timing=self.bridge.timing_reported.emit,
            )
        finally:
            streamed_speech = speech_stream.finish() if speech_stream is not None else False
        self.bridge.assistant_reply.emit("NOVA", reply, hits)
        if speak_reply and not streamed_speech:
            self.voice.speak(reply)

    def _generate_document(self, fmt: str, topic: str) -> str:
        if fmt == "xlsx":
            ai_text, _ = self.brain.ask(
                f"Generate a clean CSV table (header row + 5 data rows, comma-separated, no markdown fences) about: {topic}"
            )
            lines = [ln.strip() for ln in ai_text.splitlines() if "," in ln]
            rows = [[cell.strip() for cell in ln.split(",")] for ln in lines]
            headers = rows[0] if rows else ["Item", "Details"]
            body_rows = rows[1:] if len(rows) > 1 else [[topic, ai_text[:120]]]
            out = create_excel_sheet(topic.title(), headers, body_rows)
            return f"Created Excel file: {out}"

        ai_text, _ = self.brain.ask(
            f"Write clear, well-structured document content (plain paragraphs, no markdown) about: {topic}"
        )
        if fmt == "docx":
            out = create_word_doc(topic.title(), ai_text)
            return f"Created Word document: {out}"
        out = create_pdf_doc(topic.title(), ai_text)
        return f"Created PDF document: {out}"

    def _on_assistant_reply(self, speaker: str, text: str, hits: list) -> None:
        self._partial_reply_text = ""
        self._append_log(speaker, text, hits)
        self._format_card_message(text)

    def _on_partial_reply(self, chunk: str) -> None:
        self._partial_reply_text = getattr(self, "_partial_reply_text", "") + chunk
        self._format_card_message(self._partial_reply_text)

    def _append_log(self, speaker: str, text: str, hits: list | None = None) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        color_map = {
            "USER": "#89C4FF",
            "NOVA": "#FFFFFF",
            "SYSTEM": "#FFB300",
        }
        color = color_map.get(speaker, "#E2EEFF")
        safe_text = html.escape(text).replace("\n", "<br>")
        block = (
            f"<div style='margin-bottom:6px;'>"
            f"<span style='color:#5B78A8;font-size:10px;'>[{ts}]</span> "
            f"<b style='color:{color};'>{speaker}:</b> "
            f"<span style='color:#DCE9FF;'>{safe_text}</span>"
        )
        if hits:
            links = " • ".join(
                f"<a href='{html.escape(h.url)}' style='color:#69B4FF;'>{html.escape(h.title or h.url)}</a>"
                for h in hits[:3]
                if h.url
            )
            if links:
                block += f"<div style='margin-top:2px;font-size:10px;color:#80A2D4;'>Sources: {links}</div>"
        block += "</div>"
        self.chat_log.append(block)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._bg_timer.stop()
        self.gestures.stop()
        self.voice.stop()
        super().closeEvent(event)


def launch_gui() -> int:
    """Create and run the PyQt6 NOVA desktop application."""
    import sys

    app = QApplication(sys.argv)
    window = NovaWindow()
    window.show()
    return app.exec()
