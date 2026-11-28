"""Calendar/reminders, Email assistant, and YouTube transcript intelligence for NOVA."""

from __future__ import annotations

import email
import imaplib
import json
import os
import re
import uuid
import webbrowser
from dataclasses import asdict, dataclass
from datetime import datetime
from email.header import decode_header
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from youtube_transcript_api import YouTubeTranscriptApi

from nova.config import BASE_DIR

DATA_DIR = BASE_DIR / "data"
CALENDAR_PATH = DATA_DIR / "calendar.json"


@dataclass
class CalendarItem:
    """Single scheduled event or reminder."""

    id: str
    title: str
    when_iso: str
    notified: bool = False


class CalendarStore:
    """Persistent local JSON store for schedules and reminders."""

    def __init__(self, path: Path = CALENDAR_PATH) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[CalendarItem]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [CalendarItem(**item) for item in raw]
        except Exception:
            return []

    def _save(self, items: list[CalendarItem]) -> None:
        self.path.write_text(
            json.dumps([asdict(item) for item in items], indent=2),
            encoding="utf-8",
        )

    def add_item(self, title: str, when_dt: datetime) -> CalendarItem:
        items = self._load()
        entry = CalendarItem(
            id=uuid.uuid4().hex[:8],
            title=title.strip(),
            when_iso=when_dt.isoformat(timespec="minutes"),
            notified=False,
        )
        items.append(entry)
        items.sort(key=lambda i: i.when_iso)
        self._save(items)
        return entry

    def list_items(self) -> list[CalendarItem]:
        return self._load()

    def clear_items(self) -> int:
        items = self._load()
        count = len(items)
        self._save([])
        return count

    def pop_due_reminders(self, now: datetime | None = None) -> list[CalendarItem]:
        """Return un-notified items whose scheduled time has arrived and mark them notified."""
        current = now or datetime.now()
        items = self._load()
        due: list[CalendarItem] = []
        changed = False
        for item in items:
            if item.notified:
                continue
            try:
                dt = datetime.fromisoformat(item.when_iso)
            except ValueError:
                continue
            if dt <= current:
                item.notified = True
                due.append(item)
                changed = True
        if changed:
            self._save(items)
        return due


class EmailAssistant:
    """Reads inbox summaries via IMAP (when configured) and opens mailto drafts safely."""

    @staticmethod
    def is_imap_configured() -> bool:
        return bool(os.getenv("EMAIL_ADDRESS") and os.getenv("EMAIL_APP_PASSWORD"))

    @staticmethod
    def fetch_recent_emails(limit: int = 5) -> list[dict[str, str]]:
        addr = (os.getenv("EMAIL_ADDRESS") or "").strip()
        password = (os.getenv("EMAIL_APP_PASSWORD") or "").strip()
        imap_host = (os.getenv("IMAP_SERVER") or "imap.gmail.com").strip()
        if not addr or not password:
            raise RuntimeError(
                "Email reading requires EMAIL_ADDRESS and EMAIL_APP_PASSWORD in NOVA/.env."
            )

        results: list[dict[str, str]] = []
        with imaplib.IMAP4_SSL(imap_host) as mail:
            mail.login(addr, password)
            mail.select("INBOX")
            _status, data = mail.search(None, "ALL")
            msg_ids = (data[0] or b"").split()
            for msg_id in reversed(msg_ids[-limit:]):
                _st, msg_data = mail.fetch(msg_id, "(RFC822)")
                if not msg_data or not isinstance(msg_data[0], tuple):
                    continue
                msg = email.message_from_bytes(msg_data[0][1])
                raw_sub = msg.get("Subject", "(No Subject)")
                decoded_parts = decode_header(raw_sub)
                subject = "".join(
                    part.decode(enc or "utf-8", errors="ignore")
                    if isinstance(part, bytes)
                    else str(part)
                    for part, enc in decoded_parts
                )
                results.append(
                    {
                        "from": msg.get("From", "Unknown"),
                        "subject": subject.strip(),
                        "date": msg.get("Date", ""),
                    }
                )
        return results

    @staticmethod
    def open_email_draft(recipient: str, subject: str, body: str) -> None:
        url = f"mailto:{quote(recipient)}?subject={quote(subject)}&body={quote(body)}"
        webbrowser.open(url)


def extract_youtube_video_id(url_or_id: str) -> str | None:
    """Extract the 11-character YouTube video ID from a URL or raw ID."""
    text = url_or_id.strip()
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", text):
        return text
    parsed = urlparse(text)
    if parsed.netloc in {"youtu.be", "www.youtu.be"}:
        vid = parsed.path.strip("/").split("/")[0]
        return vid if len(vid) == 11 else None
    if "youtube.com" in parsed.netloc:
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"}:
            return parts[1]
    return None


def fetch_youtube_transcript(url_or_id: str, languages: tuple[str, ...] = ("en", "hi", "es")) -> str:
    """Fetch and join spoken transcript text for a YouTube video."""
    video_id = extract_youtube_video_id(url_or_id)
    if not video_id:
        raise ValueError("Could not extract a valid YouTube video ID from that URL.")

    api = YouTubeTranscriptApi()
    fetched = api.fetch(video_id, languages=languages)
    lines = [snippet.text.strip() for snippet in fetched if getattr(snippet, "text", "").strip()]
    return " ".join(lines)
