"""Background system & folder event monitoring for NOVA."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import psutil


class SystemMonitor:
    """Watches CPU, RAM, battery, and optional folder events with alert cooldowns."""

    def __init__(
        self,
        cpu_threshold: float = 90.0,
        ram_threshold: float = 90.0,
        battery_low_threshold: int = 20,
        on_alert: Callable[[str], None] | None = None,
    ) -> None:
        self.enabled = False
        self.cpu_threshold = cpu_threshold
        self.ram_threshold = ram_threshold
        self.battery_low_threshold = battery_low_threshold
        self.on_alert = on_alert
        self.watched_folder: Path | None = None
        self._known_files: set[str] = set()
        self._active_alerts: set[str] = set()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            self._active_alerts.clear()

    def watch_folder(self, folder: Path) -> None:
        self.watched_folder = folder
        if folder.exists() and folder.is_dir():
            self._known_files = {p.name for p in folder.iterdir()}
        else:
            self._known_files = set()

    def check_once(self) -> list[str]:
        """Run one monitoring pass and return newly triggered alert messages."""
        if not self.enabled:
            return []

        alerts: list[str] = []
        cpu = psutil.cpu_percent(interval=None)
        if cpu >= self.cpu_threshold:
            if "cpu" not in self._active_alerts:
                self._active_alerts.add("cpu")
                alerts.append(f"High CPU alert: {cpu:.0f}% usage.")
        else:
            self._active_alerts.discard("cpu")

        ram = psutil.virtual_memory().percent
        if ram >= self.ram_threshold:
            if "ram" not in self._active_alerts:
                self._active_alerts.add("ram")
                alerts.append(f"High RAM alert: {ram:.0f}% used.")
        else:
            self._active_alerts.discard("ram")

        bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
        if bat is not None and not bat.power_plugged and bat.percent <= self.battery_low_threshold:
            if "battery" not in self._active_alerts:
                self._active_alerts.add("battery")
                alerts.append(f"Low battery alert: {int(bat.percent)}% remaining.")
        else:
            self._active_alerts.discard("battery")

        if self.watched_folder is not None and self.watched_folder.exists():
            current_files = {p.name for p in self.watched_folder.iterdir()}
            added = sorted(current_files - self._known_files)
            if added:
                alerts.append(
                    f"New file(s) in {self.watched_folder.name}: {', '.join(added[:3])}"
                )
            self._known_files = current_files

        if self.on_alert:
            for msg in alerts:
                self.on_alert(msg)
        return alerts
