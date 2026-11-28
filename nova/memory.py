'''Simple short‑term memory store for NOVA.

Keeps the last N user‑provided notes in a JSON file under the project
directory.  The API is tiny: ``add(text)`` stores a note, ``get_last()``
returns the most recent one, and ``list_all()`` returns up to ``max_items``.

The file is written lazily; on load we read the existing JSON if present.
'''

import json
from pathlib import Path
from typing import List


class MemoryStore:
    def __init__(self, file_path: Path | None = None, max_items: int = 10) -> None:
        self.file_path = file_path or Path(__file__).with_name("memory.json")
        self.max_items = max_items
        self._load()

    def _load(self) -> None:
        if self.file_path.exists():
            try:
                self.notes: List[str] = json.loads(self.file_path.read_text(encoding="utf-8"))
            except Exception:
                self.notes = []
        else:
            self.notes = []

    def _save(self) -> None:
        # keep only the most recent ``max_items``
        self.notes = self.notes[-self.max_items :]
        self.file_path.write_text(json.dumps(self.notes, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, text: str) -> None:
        """Append a note to the store.

        Empty strings are ignored.
        """
        txt = text.strip()
        if not txt:
            return
        self.notes.append(txt)
        self._save()

    def get_last(self) -> str | None:
        """Return the most recent note, or ``None`` if empty."""
        return self.notes[-1] if self.notes else None

    def list_all(self) -> List[str]:
        """Return a copy of all stored notes (oldest → newest)."""
        return list(self.notes)
