'''Simple PDF‑only search utilities.

`search(root, query)` walks `root` looking for files with a ``.pdf``
extension.  First it tries an exact match on the stem; if none is found it
returns the most similar PDF (Levenshtein‑style similarity via
`difflib.SequenceMatcher`).

The function returns a ``Path`` or ``None``.
''' 

import os
from pathlib import Path
from difflib import SequenceMatcher
from typing import Optional

MAX_RESULTS = 5


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _exact(root: Path, name: str) -> Optional[Path]:
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith('.pdf') and Path(fn).stem.lower() == name.lower():
                return Path(dirpath) / fn
    return None


def _fuzzy(root: Path, name: str, threshold: float = 0.7) -> Optional[Path]:
    candidates = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if not fn.lower().endswith('.pdf'):
                continue
            stem = Path(fn).stem
            sim = _similar(stem, name)
            if sim >= threshold:
                candidates.append((sim, Path(dirpath) / fn))
                if len(candidates) >= MAX_RESULTS:
                    break
        if len(candidates) >= MAX_RESULTS:
            break
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def search(root: Path, query: str) -> Optional[Path]:
    """Public API – exact first, then fuzzy PDF search."""
    exact = _exact(root, query)
    if exact:
        return exact
    return _fuzzy(root, query)
