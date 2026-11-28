import importlib.util
import sys
from pathlib import Path

# Path to the uploaded Jarvis HUD module (artifact)
_JARVIS_ARTIFACT_PATH = Path(r"C:/Users/LENOVO/.gemini/antigravity/brain/302e8960-c73a-4ceb-b31f-4e1affe7db35/.user_uploaded/media_1795770572955_4f303064.py")

def _load_hud_module():
    """Dynamically load the uploaded Jarvis HUD module from the artifact location."""
    spec = importlib.util.spec_from_file_location("jarvis_hud", _JARVIS_ARTIFACT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def launch_jarvis() -> int:
    """Entry point to start the Jarvis‑style GUI.

    The uploaded HUD module is expected to define either a ``launch_gui``
    function or a ``JarvisUI`` class that can be instantiated within a
    ``QApplication``. This wrapper attempts to call ``launch_gui`` first;
    if that is not present it falls back to creating a ``QApplication``
    manually and showing ``JarvisUI``.
    """
    try:
        hud = _load_hud_module()
        # Prefer a provided launch function
        if hasattr(hud, "launch_gui"):
            return hud.launch_gui()

        # Fallback: instantiate UI class directly
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv)
        # The current HUD constructor requires a face image path. It draws its
        # own holographic centerpiece, so an empty path selects that fallback.
        ui = hud.JarvisUI(face_path="")
        ui.show()
        return app.exec()
    except Exception as e:
        print(f"[jarvis_boot] Custom HUD unavailable ({e}); starting NOVA's built-in GUI.")
        from nova.ui import launch_gui
        return launch_gui()
