"""Isolated Chrome profile control for NOVA using Playwright."""

from __future__ import annotations

import atexit
import queue
import re
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from nova.config import BASE_DIR


class ChromeProfile:
    """Keep a NOVA-only Chrome profile alive on a dedicated Playwright thread."""

    MAX_PAGE_CHARS = 16_000

    def __init__(self, user_data_dir: Path | None = None) -> None:
        self.user_data_dir = user_data_dir or BASE_DIR / "data" / "nova_chrome_profile"
        self._jobs: queue.Queue[tuple[str, tuple[Any, ...], Future[Any]]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._startup_error: str | None = None
        self._closed = False
        self._context: Any = None
        self._page: Any = None
        self._lock = threading.Lock()
        atexit.register(self.close)

    def open_url(self, url: str) -> str:
        """Navigate the NOVA-controlled tab to a safe HTTPS URL."""
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("NOVA browser only opens valid HTTPS web addresses.")
        return self._call("open_url", url)

    def start(self) -> str:
        """Start the isolated Chrome profile without navigating away."""
        return self._call("start")

    def summarize_current_page(self) -> dict[str, str]:
        """Return title, URL, and visible text from NOVA's current managed tab."""
        return self._call("summarize")

    def find_on_current_page(self, query: str) -> str:
        return self._call("find", query)

    def list_tabs(self) -> str:
        return self._call("list_tabs")

    def switch_tab(self, query: str) -> str:
        return self._call("switch_tab", query)

    def close_current_tab(self) -> str:
        return self._call("close_tab")

    def close(self) -> None:
        """Close NOVA's Chrome instance cleanly during application shutdown."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        if thread and thread.is_alive():
            future: Future[Any] = Future()
            self._jobs.put(("shutdown", (), future))
            try:
                future.result(timeout=5)
            except Exception:
                pass

    def _call(self, method: str, *args: Any) -> Any:
        self._start_worker()
        if not self._ready.wait(timeout=45):
            raise RuntimeError("NOVA's Chrome session did not start in time.")
        if self._startup_error:
            raise RuntimeError(self._startup_error)
        if self._closed:
            raise RuntimeError("NOVA's Chrome session is closed. Restart NOVA to use it again.")
        future: Future[Any] = Future()
        self._jobs.put((method, args, future))
        return future.result(timeout=60)

    def _start_worker(self) -> None:
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._worker,
                    name="nova-chrome-control",
                    daemon=True,
                )
                self._thread.start()

    def _worker(self) -> None:
        try:
            from playwright.sync_api import sync_playwright

            self.user_data_dir.mkdir(parents=True, exist_ok=True)
            playwright = sync_playwright().start()
            self._context = playwright.chromium.launch_persistent_context(
                user_data_dir=str(self.user_data_dir),
                channel="chrome",
                headless=False,
                args=["--no-first-run", "--no-default-browser-check"],
            )
            self._page = self._context.pages[-1] if self._context.pages else self._context.new_page()
            self._ready.set()
            while True:
                method, args, future = self._jobs.get()
                if method == "shutdown":
                    self._context.close()
                    playwright.stop()
                    future.set_result(None)
                    return
                try:
                    result = getattr(self, f"_do_{method}")(*args)
                    future.set_result(result)
                except Exception as exc:
                    future.set_exception(exc)
        except Exception as exc:
            self._startup_error = (
                f"Could not start NOVA's separate Chrome profile: {exc}. "
                "Install dependencies with 'pip install -r requirements.txt' and make sure Google Chrome is installed."
            )
            self._ready.set()

    def _do_open_url(self, url: str) -> str:
        if self._page is None or self._page.is_closed():
            self._page = self._context.new_page()
        self._page.goto(url, wait_until="domcontentloaded", timeout=30_000)
        self._page.bring_to_front()
        return f"Opened {self._page.title() or url} in NOVA's Chrome profile."

    def _do_start(self) -> str:
        page = self._current_page()
        page.bring_to_front()
        return "NOVA's separate Chrome profile is open. Sign in to the sites you want NOVA to use."

    def _do_summarize(self) -> dict[str, str]:
        page = self._current_page()
        title = page.title()
        url = page.url
        text = page.locator("body").inner_text(timeout=10_000)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()[: self.MAX_PAGE_CHARS]
        if not text:
            raise RuntimeError("The current page has no readable visible text yet.")
        return {"title": title, "url": url, "text": text}

    def _do_find(self, query: str) -> str:
        page = self._current_page()
        body = page.locator("body").inner_text(timeout=10_000)
        match = re.search(re.escape(query), body, re.IGNORECASE)
        if not match:
            return f"I couldn't find '{query}' in the visible text on {page.title() or page.url}."
        start, end = max(0, match.start() - 140), min(len(body), match.end() + 180)
        excerpt = re.sub(r"\s+", " ", body[start:end]).strip()
        return f"Found '{query}' on {page.title() or page.url}: …{excerpt}…"

    def _do_list_tabs(self) -> str:
        pages = self._context.pages
        if not pages:
            return "NOVA's Chrome profile has no open tabs."
        lines = []
        for index, page in enumerate(pages, 1):
            title = page.title() or "Untitled tab"
            lines.append(f"{index}. {title} — {page.url}")
        return "NOVA Chrome tabs:\n" + "\n".join(lines)

    def _do_switch_tab(self, query: str) -> str:
        query_lower = query.lower()
        for page in self._context.pages:
            if query_lower in (page.title() + " " + page.url).lower():
                self._page = page
                page.bring_to_front()
                return f"Switched to {page.title() or page.url}."
        return f"I couldn't find an open NOVA Chrome tab matching '{query}'."

    def _do_close_tab(self) -> str:
        page = self._current_page()
        title = page.title() or page.url
        page.close()
        pages = self._context.pages
        self._page = pages[-1] if pages else self._context.new_page()
        return f"Closed {title}."

    def _current_page(self) -> Any:
        if self._page is None or self._page.is_closed():
            pages = self._context.pages
            self._page = pages[-1] if pages else self._context.new_page()
        return self._page
