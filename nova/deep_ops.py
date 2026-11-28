"""Deep local file search, Start Menu app discovery, process closing, and file execution."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import psutil

from nova.config import BASE_DIR

SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "appdata",
    "$recycle.bin",
    "windows",
    "programdata",
    ".idea",
    ".vscode",
}

EXECUTABLE_EXTS = {".py", ".ps1", ".bat", ".cmd", ".exe", ".msi"}

PROTECTED_PROCESSES = {
    "system",
    "system idle process",
    "csrss.exe",
    "wininit.exe",
    "services.exe",
    "lsass.exe",
    "smss.exe",
    "svchost.exe",
    "explorer.exe",
    "dwm.exe",
}


@dataclass
class DeepMatch:
    """Ranked file match from deep search."""

    path: Path
    score: int


def default_deep_roots() -> list[Path]:
    """Return standard user directories for fast deep file search."""
    home = Path.home()
    candidates = [
        home / "Desktop",
        home / "Documents",
        home / "Downloads",
        home / "OneDrive",
        home / "Pictures",
        home / "Music",
        home / "Videos",
        BASE_DIR,
    ]
    seen: list[Path] = []
    for p in candidates:
        if p.exists() and p.is_dir() and p not in seen:
            seen.append(p)
    return seen


def deep_search_files(
    query: str,
    roots: list[Path] | None = None,
    max_results: int = 10,
    max_depth: int = 6,
) -> list[DeepMatch]:
    """Recursively search folders for files matching query, ranked by relevance."""
    needle = query.strip().lower()
    if not needle:
        return []

    search_roots = roots or default_deep_roots()
    matches: list[DeepMatch] = []
    seen_paths: set[Path] = set()

    for root in search_roots:
        try:
            if not root.exists() or not root.is_dir():
                continue
        except OSError:
            continue
        root_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda _e: None):
            cur_path = Path(dirpath)
            depth = len(cur_path.parts) - root_depth
            if depth >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = [
                    d for d in dirnames
                    if d.lower() not in SKIP_DIRS and not d.startswith(".")
                ]

            for fname in filenames:
                low_name = fname.lower()
                if needle not in low_name:
                    continue
                full_path = cur_path / fname
                if full_path in seen_paths:
                    continue
                seen_paths.add(full_path)

                stem = full_path.stem.lower()
                if low_name == needle:
                    score = 100
                elif stem == needle:
                    score = 90
                elif low_name.startswith(needle):
                    score = 75
                else:
                    score = 50
                matches.append(DeepMatch(path=full_path, score=score))

    matches.sort(key=lambda m: (-m.score, len(m.path.parts), m.path.name.lower()))
    return matches[:max_results]


def find_start_menu_app(app_query: str) -> Path | None:
    """Find an installed Windows application shortcut (.lnk) in Start Menu."""
    needle = app_query.strip().lower()
    if not needle:
        return None

    roots = [
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    candidates: list[DeepMatch] = []
    for root in roots:
        try:
            if not root.exists():
                continue
            for item in root.rglob("*.lnk"):
                stem = item.stem.lower()
                if needle in stem:
                    score = 100 if stem == needle else (80 if stem.startswith(needle) else 50)
                    candidates.append(DeepMatch(path=item, score=score))
        except OSError:
            continue

    if not candidates:
        return None
    candidates.sort(key=lambda m: (-m.score, len(m.path.name)))
    return candidates[0].path


def is_executable_file(path: Path) -> bool:
    """Return True if executing the file runs code or a binary."""
    return path.suffix.lower() in EXECUTABLE_EXTS


def execute_local_file(path: Path, timeout_sec: int = 15) -> str:
    """Open a document or execute a local script/program safely."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext == ".py":
        proc = subprocess.run(
            [sys.executable, str(path)],
            cwd=str(path.parent),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            shell=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        snippet = f" Output: {out[:240]}" if out else ""
        return f"Executed {path.name} (exit code {proc.returncode}).{snippet}"

    if ext == ".ps1":
        proc = subprocess.run(
            ["powershell.exe", "-ExecutionPolicy", "Bypass", "-File", str(path)],
            cwd=str(path.parent),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            shell=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        snippet = f" Output: {out[:240]}" if out else ""
        return f"Executed {path.name} (exit code {proc.returncode}).{snippet}"

    if ext in {".bat", ".cmd"}:
        proc = subprocess.run(
            ["cmd.exe", "/c", str(path)],
            cwd=str(path.parent),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            shell=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        snippet = f" Output: {out[:240]}" if out else ""
        return f"Executed {path.name} (exit code {proc.returncode}).{snippet}"

    if ext == ".exe":
        subprocess.Popen([str(path)], cwd=str(path.parent), shell=False)
        return f"Launched executable {path.name}."

    os.startfile(str(path))  # type: ignore[attr-defined]
    return f"Opened {path.name}."


def close_application(app_name: str) -> tuple[bool, str]:
    """Terminate running user processes matching app_name, protecting system processes."""
    needle = app_name.strip().lower().removesuffix(".exe")
    if not needle:
        return False, "Specify an application name to close."

    current_pid = os.getpid()
    closed_count = 0
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid = proc.info["pid"]
            pname = (proc.info["name"] or "").lower()
            if not pname or pid == current_pid or pname in PROTECTED_PROCESSES:
                continue
            if needle in pname.removesuffix(".exe"):
                proc.terminate()
                closed_count += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if closed_count == 0:
        return False, f"No running application matching '{app_name}' was found."
    return True, f"Closed {closed_count} instance(s) of {app_name}."
