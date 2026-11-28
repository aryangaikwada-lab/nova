"""Configuration and language definitions for NOVA."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

DEFAULT_MODEL = "gemini-3.8-flash"
PLACEHOLDER_KEYS = {"", "paste_your_gemini_api_key_here", "your_api_key_here"}


@dataclass(frozen=True)
class LanguageConfig:
    """Configuration for a supported spoken/written language."""

    code: str
    name: str
    native_name: str
    stt_locale: str
    tts_lang: str
    greeting: str
    wake_ack: str
    farewell: str
    aliases: tuple[str, ...]


SUPPORTED_LANGUAGES: dict[str, LanguageConfig] = {
    "en": LanguageConfig(
        code="en",
        name="English",
        native_name="English",
        stt_locale="en-IN",
        tts_lang="en",
        greeting="NOVA online. All systems nominal. How can I assist you?",
        wake_ack="Yes, I'm listening.",
        farewell="Shutting down NOVA systems. Goodbye.",
        aliases=("english", "en", "en-us", "en-gb"),
    ),
    "hi": LanguageConfig(
        code="hi",
        name="Hindi",
        native_name="हिन्दी",
        stt_locale="hi-IN",
        tts_lang="hi",
        greeting="नोवा ऑनलाइन है। बताइए, मैं आपकी क्या मदद कर सकता हूँ?",
        wake_ack="जी, मैं सुन रहा हूँ।",
        farewell="नोवा बंद हो रहा है। अलविदा।",
        aliases=("hindi", "hi", "hi-in", "हिन्दी", "हिंदी"),
    ),
    "zh": LanguageConfig(
        code="zh",
        name="Chinese (Mandarin)",
        native_name="中文",
        stt_locale="zh-CN",
        tts_lang="zh-CN",
        greeting="NOVA 已上线。请问有什么可以帮您？",
        wake_ack="我在听。",
        farewell="NOVA 正在关闭，再见。",
        aliases=("chinese", "mandarin", "zh", "zh-cn", "中文", "普通话"),
    ),
    "ru": LanguageConfig(
        code="ru",
        name="Russian",
        native_name="Русский",
        stt_locale="ru-RU",
        tts_lang="ru",
        greeting="НОВА в сети. Чем я могу вам помочь?",
        wake_ack="Да, я слушаю.",
        farewell="Отключаю системы НОВА. До свидания.",
        aliases=("russian", "ru", "ru-ru", "русский"),
    ),
    "ja": LanguageConfig(
        code="ja",
        name="Japanese",
        native_name="日本語",
        stt_locale="ja-JP",
        tts_lang="ja",
        greeting="NOVA、オンラインです。ご用件をどうぞ。",
        wake_ack="はい、聞いています。",
        farewell="NOVAを終了します。さようなら。",
        aliases=("japanese", "ja", "ja-jp", "日本語"),
    ),
    "es": LanguageConfig(
        code="es",
        name="Spanish",
        native_name="Español",
        stt_locale="es-ES",
        tts_lang="es",
        greeting="NOVA en línea. ¿En qué puedo ayudarte hoy?",
        wake_ack="Sí, te escucho.",
        farewell="Apagando sistemas de NOVA. Hasta luego.",
        aliases=("spanish", "es", "es-es", "español", "espanol"),
    ),
}


def load_settings() -> tuple[str, str]:
    """Load GEMINI_API_KEY and GEMINI_MODEL from .env / environment."""
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    model = (os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return api_key, model


def is_valid_api_key(api_key: str) -> bool:
    """Return True if the API key is non-empty and not the placeholder string."""
    return bool(api_key) and api_key.strip() not in PLACEHOLDER_KEYS


def save_api_key(api_key: str, model: str | None = None) -> None:
    """Persist GEMINI_API_KEY (and optional GEMINI_MODEL) to .env safely."""
    clean_key = api_key.strip()
    existing = dotenv_values(ENV_PATH) if ENV_PATH.exists() else {}
    chosen_model = (model or existing.get("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    output: list[str] = []
    seen_key = seen_model = False
    for line in lines:
        if line.lstrip().startswith("GEMINI_API_KEY="):
            if not seen_key:
                output.append(f"GEMINI_API_KEY={clean_key}")
                seen_key = True
        elif line.lstrip().startswith("GEMINI_MODEL="):
            if not seen_model:
                output.append(f"GEMINI_MODEL={chosen_model}")
                seen_model = True
        else:
            output.append(line)
    if not seen_key:
        output.append(f"GEMINI_API_KEY={clean_key}")
    if not seen_model:
        output.append(f"GEMINI_MODEL={chosen_model}")
    ENV_PATH.write_text("\n".join(output) + "\n", encoding="utf-8")
    os.environ["GEMINI_API_KEY"] = clean_key
    os.environ["GEMINI_MODEL"] = chosen_model


def save_voice_settings(
    *,
    api_key: str | None = None,
    voice_id: str | None = None,
    stt_provider: str | None = None,
    tts_provider: str | None = None,
    tts_model: str | None = None,
    silence_timeout: float | None = None,
) -> None:
    """Persist ElevenLabs and voice-provider settings without exposing stored secrets."""
    updates: dict[str, str] = {}
    if api_key and api_key.strip():
        updates["ELEVENLABS_API_KEY"] = api_key.strip()
    if voice_id is not None:
        updates["ELEVENLABS_VOICE_ID"] = voice_id.strip()
    if stt_provider:
        updates["NOVA_STT_PROVIDER"] = stt_provider.strip().lower()
    if tts_provider:
        updates["NOVA_TTS_PROVIDER"] = tts_provider.strip().lower()
    if tts_model:
        updates["NOVA_TTS_MODEL"] = tts_model.strip()
    if silence_timeout is not None:
        updates["NOVA_SILENCE_TIMEOUT"] = f"{max(0.3, min(1.5, float(silence_timeout))):.2f}"

    existing_lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    output: list[str] = []
    written: set[str] = set()
    for line in existing_lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in updates:
            if key not in written:
                output.append(f"{key}={updates[key]}")
                written.add(key)
        else:
            output.append(line)
    for key, value in updates.items():
        if key not in written:
            output.append(f"{key}={value}")

    ENV_PATH.write_text("\n".join(output) + "\n", encoding="utf-8")
    for key, value in updates.items():
        os.environ[key] = value


def resolve_language(name_or_code: str) -> LanguageConfig | None:
    """Resolve a language name, native name, or code to a LanguageConfig."""
    needle = name_or_code.strip().lower()
    if needle in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[needle]
    for lang in SUPPORTED_LANGUAGES.values():
        if needle in lang.aliases or needle == lang.name.lower():
            return lang
    return None
