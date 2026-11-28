"""Entry point for NOVA - Personal AI Voice Assistant."""

from __future__ import annotations

import argparse
import sys

# ML libraries and diagnostics may include Unicode labels. Keep Windows console
# logging from raising UnicodeEncodeError during optional subsystem startup.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

from nova.actions import PcController
from nova.brain import NovaBrain
from nova.config import SUPPORTED_LANGUAGES, load_settings

# ── ML subsystems (all optional — gracefully disabled if deps missing) ────────
try:
    from nova.ml_manager import MLManager
    _ML_AVAILABLE = True
except ImportError:
    _ML_AVAILABLE = False

# Global ML manager instance (started when GUI launches)
_ml: "MLManager | None" = None


def get_ml() -> "MLManager | None":
    """Return the running MLManager, or None if ML is not available."""
    return _ml


def run_cli() -> int:
    """Run NOVA in lightweight terminal mode (--cli)."""
    api_key, model = load_settings()
    print("=== N.O.V.A. Terminal Mode ===")
    print("Supported languages:", ", ".join(f"{k}={v.name}" for k, v in SUPPORTED_LANGUAGES.items()))
    choice = input("Select language code [en]: ").strip().lower() or "en"
    lang = SUPPORTED_LANGUAGES.get(choice, SUPPORTED_LANGUAGES["en"])

    controller = PcController()
    brain = NovaBrain(api_key=api_key, model=model, language=lang)

    if not brain.is_ready:
        print("[!] Warning: GEMINI_API_KEY is missing or placeholder in .env. AI chat will not respond until set.")

    print(f"NOVA ({lang.name}): {lang.greeting}")
    print("Type your command or question (type 'stop nova' to exit).\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\nNOVA: {lang.farewell}")
            return 0

        if not user_text:
            continue

        action = controller.handle_command(user_text)
        if action.should_exit:
            print(f"NOVA: {lang.farewell}")
            return 0
        if action.new_language is not None:
            lang = action.new_language
            brain.set_language(lang)
        if action.handled:
            print(f"NOVA: {action.response_text}")
            continue

        reply, hits = brain.ask(user_text, search_query=action.search_query)
        print(f"NOVA: {reply}")
        if hits:
            print("Sources:", ", ".join(h.url for h in hits[:3] if h.url))


def main(argv: list[str] | None = None) -> int:
    """Launch the JARVIS-style GUI by default, or terminal mode with --cli."""
    parser = argparse.ArgumentParser(description="NOVA - Personal AI Voice Assistant")
    parser.add_argument("--cli", action="store_true", help="Run NOVA in terminal mode")
    parser.add_argument("--voice", action="store_true",
        help="Run NOVA in interactive voice-only mode")
    


    args = parser.parse_args(argv)

    if args.cli:
        return run_cli()
    if args.voice:
        # Import the interactive voice REPL defined in nova.voice
        from nova.voice import run_voice_interactive
        run_voice_interactive()
        return 0

    from nova.ui import launch_gui

    # Start ML subsystems in background before launching GUI
    global _ml
    if _ML_AVAILABLE:
        try:
            _ml = MLManager(
                use_whisper=True,
                # VoiceEngine already listens for "Hey NOVA" on its mic stream.
                # A second openWakeWord stream conflicts with that microphone
                # and does not have a trained "Hey NOVA" model bundled here.
                use_wakeword=False,
                use_face=True,
                use_emotion=True,
                use_local_llm=True,
            )
            # bridge is None here; ui.py will pass the HudBridge once created
            import threading
            threading.Thread(target=_ml.start, daemon=True, name="MLStartThread").start()
            print("[NOVA] ML subsystems starting in background …")
        except Exception as ml_err:
            print(f"[NOVA] ML startup error (non-fatal): {ml_err}")

    return launch_gui()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
