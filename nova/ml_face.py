"""Face Recognition for NOVA using DeepFace + OpenCV.

Recognises the owner's face from the webcam and optionally locks / unlocks
NOVA's microphone based on presence.

Usage:
    from nova.ml_face import FaceRecognizer

    fr = FaceRecognizer(known_face_dir="data/faces")
    fr.start(on_recognized=lambda name: print(f"Hello {name}!"),
              on_lost=lambda: print("No face detected"))
    # …
    fr.stop()

Setup
-----
Create a folder ``data/faces/`` and put one image per person named
``YourName.jpg`` (or .png).  FaceRecognizer will build a reference
database from those images at startup.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable


_POLL_INTERVAL = 1.5          # seconds between recognition attempts
_CONFIDENCE    = 0.60         # DeepFace distance threshold (lower = stricter)


class FaceRecognizer:
    """Runs webcam face recognition in a background thread.

    Parameters
    ----------
    known_face_dir : str | Path
        Directory containing reference images.  File stem = person name.
    on_recognized  : callback(name: str) → None   called when a known face appears
    on_unknown     : callback() → None             called for an unknown face
    on_lost        : callback() → None             called when no face is detected
    camera_index   : int   (default 0)
    """

    def __init__(
        self,
        known_face_dir: str | Path = "data/faces",
        camera_index: int = 0,
    ) -> None:
        self._face_dir     = Path(known_face_dir)
        self._camera_index = camera_index
        self._running      = False
        self._thread: threading.Thread | None = None
        self._on_recognized: Callable[[str], None] | None = None
        self._on_unknown:    Callable[[], None] | None    = None
        self._on_lost:       Callable[[], None] | None    = None
        self._last_name: str | None = None

    # ── public API ───────────────────────────────────────────────────────────

    def start(
        self,
        on_recognized: Callable[[str], None] | None = None,
        on_unknown:    Callable[[], None]    | None = None,
        on_lost:       Callable[[], None]    | None = None,
    ) -> None:
        self._on_recognized = on_recognized
        self._on_unknown    = on_unknown
        self._on_lost       = on_lost
        self._running       = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="FaceRecThread")
        self._thread.start()
        print("[FaceRec] Started — camera index", self._camera_index)

    def stop(self) -> None:
        self._running = False
        print("[FaceRec] Stopped.")

    # ── internal ─────────────────────────────────────────────────────────────

    def _build_db(self) -> str | None:
        """Return the face DB path if reference images exist, else None."""
        if not self._face_dir.exists():
            self._face_dir.mkdir(parents=True, exist_ok=True)
            print(f"[FaceRec] Created faces folder: {self._face_dir}")
            print("[FaceRec] Add photos (Name.jpg) to that folder for recognition.")
            return None
        images = list(self._face_dir.glob("*.jpg")) + list(self._face_dir.glob("*.png"))
        if not images:
            print(f"[FaceRec] No reference images in {self._face_dir} — recognition disabled.")
            return None
        print(f"[FaceRec] Found {len(images)} reference image(s).")
        return str(self._face_dir)

    def _run(self) -> None:
        try:
            import cv2
            from deepface import DeepFace
        except ImportError as e:
            print(f"[FaceRec] Missing dependency: {e}. Run: pip install deepface")
            return

        db_path = self._build_db()
        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            print("[FaceRec] Could not open camera.")
            return

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(_POLL_INTERVAL)
                    continue

                try:
                    if db_path:
                        # Compare against known faces
                        results = DeepFace.find(
                            img_path=frame,
                            db_path=db_path,
                            enforce_detection=False,
                            silent=True,
                        )
                        if results and len(results[0]) > 0:
                            match_path = results[0].iloc[0]["identity"]
                            name = Path(match_path).stem
                            if name != self._last_name:
                                self._last_name = name
                                if self._on_recognized:
                                    self._on_recognized(name)
                        else:
                            if self._last_name is not None:
                                self._last_name = None
                                if self._on_lost:
                                    self._on_lost()
                    else:
                        # Just detect face presence
                        faces = DeepFace.extract_faces(
                            img_path=frame,
                            enforce_detection=False,
                        )
                        if faces:
                            if self._last_name != "unknown":
                                self._last_name = "unknown"
                                if self._on_unknown:
                                    self._on_unknown()
                        else:
                            if self._last_name is not None:
                                self._last_name = None
                                if self._on_lost:
                                    self._on_lost()
                except Exception as inner:
                    pass   # DeepFace raises when no face found — that's fine

                time.sleep(_POLL_INTERVAL)
        finally:
            cap.release()
            print("[FaceRec] Camera released.")
