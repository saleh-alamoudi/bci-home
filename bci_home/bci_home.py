"""BCI device scanner. Python 3.10+, tkinter. Devices are virtual tiles, except that
"Light" also switches the real Shelly lamp (see ShellyLamp; --no-lamp turns that off).

Run: python bci_home.py --source keyboard
The ScanEngine has no GUI, audio, file, or clock dependencies.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import random
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable


# ========================== CONFIG ==========================
# All experiment and presentation settings are here. See README.md.
CONFIG = {
    "devices": ["Air conditioner", "TV", "Light"],
    "arabic_labels": ["مكيف", "تلفزيون", "إنارة"],
    "sound_files": ["ac.wav", "tv.wav", "light.wav"],
    "ready_seconds": 3.0,
    "announce_seconds": 2.0,
    "window_seconds": 10.0,
    "pause_seconds": 2.0,
    "threshold": 0.5,          # Strictly greater than, not greater than or equal.
    "K": 6,                    # Non-consecutive qualifying samples per window (8 -> 6 by Saleh, 2026-11-14).
    "keyboard_sample_hz": 2.0,
    # Headset mode (--source lsl) replaces threshold and K with these at startup.
    # They mirror the lamp rule verified on 2026-10-26 (p >= 0.90, 8 windows),
    # which rest stayed under (max 6 of 24) and counting passed (10-13 of 24).
    # 2026-11-18 (Saleh): 0.90/5 -> 0.70/7 together with the S01 model retrained on the 8 runs
    # of the final 8 s task (simulation, menu_sim_s01.py: 0.70/7 = 71.5 % hits / 33.1 % FA).
    "lsl_threshold": 0.70,
    "lsl_K": 7,
    "lsl_stream_name": "BCI_CountP",
    "lsl_resolve_seconds": 10.0,
    # Real lamp (Saleh, 2026-11-14): choosing "Light" also switches the Shelly 1 Gen3 relay
    # on the Windows hotspot "BCI" (2.4 GHz). The lamp turns OFF when the next trial starts
    # and when the session ends. If the Shelly is not found the program refuses to start
    # (Saleh's choice); --no-lamp runs with the virtual tile only.
    "lamp_device": "Light",
    "shelly_id": "shelly1g3-XXXXXXXXXXXX",   # put your Shelly 1 Gen3 device id here (shown in its web page / app)
    "shelly_ip": "",              # optional fixed address; empty = find the device by its id
    "shelly_timeout": 2.0,        # seconds per HTTP command (measured median 36 ms)
    # Telegram alert (Saleh, 2026-11-19, replaces the planned SMS): choosing "Alert" sends a
    # Telegram message to the caregiver at once, without a second confirmation. The bot token
    # and the chat id are kept in telegram_secret.json next to this file (SECRET: never in the
    # report, never uploaded). If the bot cannot be reached the program refuses to start;
    # --no-alert runs with the virtual tile only. Setup: --telegram-setup, then --telegram-test.
    "alert_device": "Alert",
    "telegram_secret_file": "telegram_secret.json",
    "telegram_text": "تنبيه من BCI Home: المستخدم يطلب المساعدة.",
    "telegram_timeout": 10.0,
    "tick_ms": 50,
    "release_grace_seconds": 0.100,
    "keyboard_counting_p": 0.85,
    "keyboard_rest_p": 0.15,
    "keyboard_noise": 0.04,     # Uniform +/- noise, then clamp to [0, 1].
    "log_directory": "logs",  # Relative to this file, not the shell directory.
    "sound_directory": "sounds",
    "csv_encoding": "utf-8-sig",
    "participant_pattern": r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}",
    "speech_rate": 155,
    "speech_volume": 1.0,
    "audio_poll_seconds": 0.020,
    "beep_hz": 880,
    "beep_ms": 120,
    "window_title": "BCI Home | Virtual Device Experiment",
    "geometry": "1120x820",
    "minimum_size": (1000, 760),
    "font": "Segoe UI",
    "arabic_font": "Arial",
    "arabic_rendering": "reshaped",  # 'native' for Tk builds with native RTL.
    "font_sizes": {"title": 24, "body": 11, "device": 18, "arabic": 28,
                   "phase": 18, "timer": 27, "small": 10},
    "colors": {"background": "#0B1324", "panel": "#162238",
               "text": "#F0F4FC", "muted": "#A5B4CF", "border": "#33445F",
               "current": "#55BCFF", "on": "#157A4A", "on_border": "#66E5A2",
               "on_text": "#D9FFEC", "danger": "#C74555", "button": "#2768B4"},
}
# ======================== END CONFIG ========================

Sample = tuple[float, float]
SCORES = ("hit", "miss", "correct rejection", "false activation")
EVENT_FIELDS = ("wall time", "trial number", "target", "phase", "current device",
                "event", "count", "window score")
SAMPLE_FIELDS = ("wall time", "receive time (monotonic)", "source timestamp", "trial",
                 "current device", "phase", "p")
SUMMARY_FIELDS = ("scope", "target", "hits", "misses", "correct rejections",
                  "false activations", "perfect trials", "completed trials")


def validate_config(config: dict) -> None:
    devices = config["devices"]
    if (len(devices) != 3 or any(not isinstance(d, str) or not d.strip() for d in devices)
            or len(set(devices)) != 3 or "None" in devices
            or len(config["arabic_labels"]) != 3 or len(config["sound_files"]) != 3):
        raise ValueError("Configure three unique devices with matching Arabic labels and sounds.")
    for key in ("ready_seconds", "announce_seconds", "window_seconds", "pause_seconds",
                "keyboard_sample_hz", "tick_ms", "release_grace_seconds", "audio_poll_seconds"):
        if (isinstance(config[key], bool) or not isinstance(config[key], (int, float))
                or not math.isfinite(config[key]) or config[key] <= 0):
            raise ValueError(f"CONFIG[{key!r}] must be positive and finite.")
    for key in ("K", "tick_ms", "speech_rate", "beep_hz", "beep_ms"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"CONFIG[{key!r}] must be a positive integer.")
    for key in ("threshold", "keyboard_counting_p", "keyboard_rest_p", "speech_volume"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"CONFIG[{key!r}] must be between 0 and 1.")
    noise = config["keyboard_noise"]
    if (isinstance(noise, bool) or not isinstance(noise, (int, float))
            or not math.isfinite(noise) or noise < 0):
        raise ValueError("CONFIG['keyboard_noise'] must be finite and nonnegative.")
    if not 37 <= config["beep_hz"] <= 32767:
        raise ValueError("CONFIG['beep_hz'] must be between 37 and 32767.")
    if config["arabic_rendering"] not in ("native", "reshaped"):
        raise ValueError("arabic_rendering must be 'native' or 'reshaped'.")


def validate_samples(samples: list[Sample]) -> None:
    """Reject broken source batches before they can complete or score a trial."""
    if not isinstance(samples, list):
        raise ValueError("SignalSource.poll() must return a list of (source_timestamp, p) pairs.")
    try:
        for timestamp, p in samples:
            if (isinstance(timestamp, bool) or isinstance(p, bool)
                    or not math.isfinite(timestamp) or not math.isfinite(p) or not 0 <= p <= 1):
                raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Each sample must contain a finite numeric timestamp and p in [0, 1].") from exc


def has_keyboard_focus(root) -> bool:
    """Tcl popdown widgets may have no corresponding Python widget object."""
    from tkinter import TclError
    try:
        return bool(root.tk.call("focus", "-displayof", root._w))
    except TclError:
        return False


@dataclass(frozen=True)
class Event:
    at: float
    trial: int
    target: str | None
    phase: str
    device: str | None
    event: str
    count: int
    score: str = ""


@dataclass(frozen=True)
class SampleContext:
    trial: int | None
    device: str | None
    phase: str | None


@dataclass(frozen=True)
class TrialResult:
    trial: int
    target: str | None
    scores: dict[str, str]
    activated: tuple[str, ...]
    aborted: bool

    @property
    def perfect(self) -> bool:
        # A radio-mode trial stops at the selection, so fewer than 3 windows can be scored.
        return (not self.aborted and (len(self.scores) == 3 or "hit" in self.scores.values())
                and all(s in ("hit", "correct rejection") for s in self.scores.values()))


class ScanEngine:
    """Pure state machine. The caller supplies every monotonic time.

    Windows are half-open: [start, deadline). advance() always runs before
    classifying received samples. Scheduled transitions use their deadlines,
    not 'now + duration', so late GUI ticks cannot accumulate timing drift.
    """
    result_class = TrialResult

    def __init__(self, config: dict | None = None):
        self.config = dict(CONFIG if config is None else config)
        validate_config(self.config)
        self.devices = tuple(self.config["devices"])
        self.active = False
        self.trial = 0
        self.target: str | None = None
        self.phase: str | None = None
        self.index: int | None = None
        self.deadline: float | None = None
        self.count = 0
        self.on: set[str] = set()
        self.scores: dict[str, str] = {}
        self.results: list[TrialResult] = []
        self._events: list[Event] = []
        self._last_now: float | None = None

    @property
    def current_device(self) -> str | None:
        return self.devices[self.index] if self.index is not None else None

    def _check_time(self, now: float) -> None:
        if not math.isfinite(now) or (self._last_now is not None and now < self._last_now):
            raise ValueError("Time must be finite and monotonically nondecreasing.")
        self._last_now = now

    def _emit(self, event: str, at: float, score: str = "") -> None:
        self._events.append(Event(at, self.trial, self.target, self.phase or "ready",
                                  self.current_device, event, self.count, score))

    def drain_events(self) -> list[Event]:
        events, self._events = self._events, []
        return events

    def context(self) -> SampleContext:
        if not self.active:
            return SampleContext(None, None, None)
        return SampleContext(self.trial, self.current_device, self.phase)

    def start_trial(self, target: str | None, now: float) -> None:
        if self.active:
            raise RuntimeError("A trial is already running.")
        if target is not None and target not in self.devices:
            raise ValueError("Target must be a configured device or None.")
        self._check_time(now)
        self.trial += 1
        self.target = target
        self.active = True
        self.phase = "ready"
        self.index = None
        self.count = 0
        self.on = set()
        self.scores = {}
        self.deadline = now + self.config["ready_seconds"]
        self._emit("trial_start", now)

    def _announce(self, index: int, at: float) -> None:
        self.index = index
        self.phase = "announce"
        self.count = 0
        self.deadline = at + self.config["announce_seconds"]
        self._emit("announce", at)

    def _next_device(self, at: float) -> None:
        assert self.index is not None
        if self.index + 1 == len(self.devices):
            self._finish(at, aborted=False)
        else:
            self._announce(self.index + 1, at)

    def _score(self, activated: bool) -> str:
        if self.current_device == self.target:
            return "hit" if activated else "miss"
        return "false activation" if activated else "correct rejection"

    def advance(self, now: float) -> None:
        self._check_time(now)
        while self.active and self.deadline is not None and now >= self.deadline:
            at = self.deadline
            if self.phase == "ready":
                self._announce(0, at)
            elif self.phase == "announce":
                self.phase = "window"
                self.count = 0
                self.deadline = at + self.config["window_seconds"]
                self._emit("window_start", at)
            elif self.phase == "window":
                score = self._score(False)
                self._record(score)
                self._emit("window_timeout", at, score)
                self._next_device(at)
            elif self.phase == "pause":
                self._next_device(at)

    def receive(self, samples: list[Sample], received_at: float) -> SampleContext:
        """One poll return is one batch, with one receive time and phase snapshot.

        Source timestamps are intentionally never used in the activation rule.
        All members of a batch retain the phase seen when poll() returned; after
        K is reached, remaining members are logged but cannot activate again.
        """
        self._check_time(received_at)
        validate_samples(samples)
        self.advance(received_at)
        context = self.context()
        if context.phase != "window":
            return context
        for _, p in samples:
            if self.phase != "window":
                break
            if p > self.config["threshold"]:
                self.count += 1
                if self.count == self.config["K"]:
                    self.on.add(self.current_device)
                    score = self._score(True)
                    self._record(score)
                    self._emit("activated", received_at, score)
                    self._after_activation(received_at)
        return context

    def _record(self, score: str) -> None:
        self.scores[self.current_device] = score

    def _after_activation(self, at: float) -> None:
        if self.config.get("stop_after_activation"):
            self._finish(at, aborted=False)   # radio mode: the selection ends the scan
        else:
            self.phase = "pause"
            self.deadline = at + self.config["pause_seconds"]

    def abort(self, now: float) -> None:
        self._check_time(now)
        if self.active:
            self._finish(now, aborted=True)

    def _finish(self, at: float, aborted: bool) -> None:
        self._emit("trial_aborted" if aborted else "trial_end", at)
        self.results.append(self.result_class(self.trial, self.target, dict(self.scores),
                                              tuple(d for d in self.devices if d in self.on), aborted))
        self.active = False
        self.phase = None
        self.deadline = None

    def seconds_left(self, now: float) -> float:
        return max(0.0, self.deadline - now) if self.active and self.deadline is not None else 0.0

    def summary(self) -> list[dict]:
        completed = [r for r in self.results if not r.aborted]

        def row(scope: str, target: str, results: list[TrialResult]) -> dict:
            counts = {score: 0 for score in SCORES}
            for result in results:
                for score in result.scores.values():
                    counts[score] += 1
            return dict(zip(SUMMARY_FIELDS, (scope, target, counts["hit"], counts["miss"],
                        counts["correct rejection"], counts["false activation"],
                        sum(r.perfect for r in results), len(results))))

        rows = [row("overall", "All", completed)]
        for target in (*self.devices, None):
            rows.append(row("target", target if target is not None else "None",
                            [r for r in completed if r.target == target]))
        return rows


class MenuTrialResult(TrialResult):
    @property
    def perfect(self) -> bool:
        # Every window correct, and the target (if any) was the one selected.
        return (not self.aborted and bool(self.scores)
                and all(s in ("hit", "correct rejection") for s in self.scores.values())
                and (self.target is None or self.target in self.activated))


class MenuScanEngine(ScanEngine):
    """Two-level scan (--menu): main menu of groups, then the options of the chosen group.

    Main menu, nothing chosen -> the trial ends. Group menu, nothing chosen -> back to
    the main menu. Choosing a group opens it after pause_seconds. Choosing an option
    ends the trial with that option ON. The target is an option (or None); in the
    main menu the correct window is the target's group.
    """
    result_class = MenuTrialResult

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        menu = self.config["menu"]
        groups = list(menu.get("main", ()))
        if len(groups) < 2 or any(g not in menu or not menu[g] for g in groups):
            raise ValueError("The menu needs at least two groups, each with its own options.")
        names = groups + [o for g in groups for o in menu[g]]
        if len(set(names)) != len(names) or "None" in names or any(not str(n).strip() for n in names):
            raise ValueError("Menu groups and options must have unique, non-empty names.")
        self.menu = {k: tuple(v) for k, v in menu.items()}
        self.groups = tuple(groups)
        self.devices = tuple(o for g in groups for o in menu[g])   # the selectable options
        self.all_options = tuple(names)
        self.level = "main"
        self._pending_level: str | None = None
        self._visits: dict[str, int] = {}

    @property
    def options(self) -> tuple[str, ...]:
        return self.menu[self.level]

    @property
    def current_device(self) -> str | None:
        return self.options[self.index] if self.index is not None else None

    def group_of(self, option: str) -> str:
        return next(g for g in self.groups if option in self.menu[g])

    def start_trial(self, target: str | None, now: float) -> None:
        if self.active:
            raise RuntimeError("A trial is already running.")
        if target is not None and target not in self.devices:
            raise ValueError("Target must be a configured option or None.")
        self.level, self._pending_level, self._visits = "main", None, {}
        super().start_trial(target, now)

    def _record(self, score: str) -> None:
        key = self.current_device if self.level == "main" else f"{self.level} / {self.current_device}"
        visit = self._visits.get(key, 0) + 1
        self._visits[key] = visit
        self.scores[key if visit == 1 else f"{key} ({visit})"] = score

    def _score(self, activated: bool) -> str:
        if self.target is None:
            correct = False
        elif self.level == "main":
            correct = self.current_device == self.group_of(self.target)
        else:
            correct = self.current_device == self.target
        if correct:
            return "hit" if activated else "miss"
        return "false activation" if activated else "correct rejection"

    def _after_activation(self, at: float) -> None:
        if self.level == "main":
            self.on.discard(self.current_device)      # a group is opened, not switched ON
            self._pending_level = self.current_device
            self.phase = "pause"
            self.deadline = at + self.config["pause_seconds"]
        else:
            self._finish(at, aborted=False)

    def _next_device(self, at: float) -> None:
        if self._pending_level is not None:
            self.level, self._pending_level, self.index = self._pending_level, None, None
            self._emit_menu("menu_enter", at, self.level)
            self._announce(0, at)
            return
        assert self.index is not None
        if self.index + 1 < len(self.options):
            self._announce(self.index + 1, at)
        elif self.level == "main":
            self._finish(at, aborted=False)
        else:
            left = self.level
            self.level, self.index = "main", None
            self._emit_menu("menu_back", at, left)
            self._announce(0, at)

    def _emit_menu(self, event: str, at: float, group: str) -> None:
        # The log's "current device" column names the group being opened or left.
        self._events.append(Event(at, self.trial, self.target, self.phase or "ready",
                                  group, event, self.count, ""))

    def _finish(self, at: float, aborted: bool) -> None:
        super()._finish(at, aborted)
        self._pending_level = None
        self.index = None


class SignalSource(ABC):
    """The only interface the polling/controller code knows about.

    start/stop must return promptly. poll MUST be nonblocking and must drain
    all new samples exactly once. Acquisition that waits belongs in a worker.
    """
    @abstractmethod
    def start(self) -> None:
        pass

    @abstractmethod
    def stop(self) -> None:
        pass

    @abstractmethod
    def poll(self) -> list[Sample]:
        pass


class KeyboardSource(SignalSource):
    def __init__(self, root=None, config: dict | None = None,
                 clock: Callable[[], float] = time.monotonic, rng=None):
        self.root = root
        self.config = CONFIG if config is None else config
        self.clock = clock
        self.rng = rng or random.Random()
        self.running = False
        self.held = False
        self.release_due: float | None = None
        self.next_sample = 0.0
        self._tag = f"BCISpace_{id(self)}"
        self._widgets: list = []
        self._focus_binding = None
        self._focus_after_id = None

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.held = False
        self.release_due = None
        self.next_sample = self.clock() + 1.0 / self.config["keyboard_sample_hz"]
        if self.root is not None:
            # Intercept SPACE before Button/Combobox class bindings can use it.
            def install(widget):
                widget.bindtags((self._tag, *widget.bindtags()))
                self._widgets.append(widget)
                for child in widget.winfo_children():
                    install(child)
            install(self.root)
            self.root.bind_class(self._tag, "<KeyPress-space>", self.key_press)
            self.root.bind_class(self._tag, "<KeyRelease-space>", self.key_release)
            self._focus_binding = self.root.bind("<FocusOut>", self._focus_out, add="+")

    def key_press(self, _event=None):
        if self.running:
            self.held = True
            self.release_due = None  # Cancel a synthetic auto-repeat release.
        return "break"

    def key_release(self, _event=None):
        if self.running and self.release_due is None:
            self.release_due = self.clock() + self.config["release_grace_seconds"]
        return "break"

    def clear_keys(self) -> None:
        self.held = False
        self.release_due = None

    def _focus_out(self, _event=None) -> None:
        def check():
            self._focus_after_id = None
            if self.running and not has_keyboard_focus(self.root):
                self.clear_keys()
        if self._focus_after_id is not None:
            self.root.after_cancel(self._focus_after_id)
        self._focus_after_id = self.root.after_idle(check)

    def stop(self) -> None:
        if not self.running and not self._widgets:
            return
        self.running = False
        self.clear_keys()
        if self.root is not None:
            if self._focus_after_id is not None:
                self.root.after_cancel(self._focus_after_id)
                self._focus_after_id = None
            for widget in self._widgets:
                if widget.winfo_exists():
                    widget.bindtags(tuple(tag for tag in widget.bindtags() if tag != self._tag))
            self._widgets.clear()
            self.root.unbind_class(self._tag, "<KeyPress-space>")
            self.root.unbind_class(self._tag, "<KeyRelease-space>")
            if self._focus_binding:
                self.root.unbind("<FocusOut>", self._focus_binding)
                self._focus_binding = None

    def poll(self) -> list[Sample]:
        if not self.running:
            return []
        if self.root is not None and not has_keyboard_focus(self.root):
            self.clear_keys()
        now = self.clock()
        if self.release_due is not None and now >= self.release_due:
            self.clear_keys()
        if now < self.next_sample:
            return []
        period = 1.0 / self.config["keyboard_sample_hz"]
        # Do not invent historical key states after a stalled UI. Skip missed
        # synthetic ticks, but keep the sampling schedule anchored to start().
        skipped = math.floor((now - self.next_sample) / period) + 1
        self.next_sample += skipped * period
        base = self.config["keyboard_counting_p"] if self.held else self.config["keyboard_rest_p"]
        noise = self.rng.uniform(-self.config["keyboard_noise"], self.config["keyboard_noise"])
        return [(now, min(1.0, max(0.0, base + noise)))]


class SourceNotConnected(RuntimeError):
    pass


class LSLSource(SignalSource):
    # ==================== REAL EEG INTEGRATION POINT ====================
    # Reads p(count) published by the live decoder:
    #   tf_gpu python live_bci.py --subject S01 --publish-p --minutes 60
    # which pushes one float per decision (~every 0.5 s) on the LSL stream
    # CONFIG["lsl_stream_name"]. Phase assignment still uses receive time.
    def __init__(self, config: dict | None = None):
        self.config = CONFIG if config is None else config
        self.inlet = None

    def start(self) -> None:
        try:
            from pylsl import StreamInlet, resolve_byprop
        except ImportError as exc:
            raise SourceNotConnected(f"pylsl is not installed ({exc}). Run: pip install pylsl") from exc
        name = self.config["lsl_stream_name"]
        print(f"Looking for LSL stream '{name}' (up to {self.config['lsl_resolve_seconds']:g} s) ...")
        found = resolve_byprop("name", name, 1, self.config["lsl_resolve_seconds"])
        if not found:
            raise SourceNotConnected(
                f"LSL stream '{name}' not found. Start the live decoder first: "
                f"  live_bci.py --subject S01 --publish-p --minutes 60")
        self.inlet = StreamInlet(found[0], max_buflen=30)
        self.inlet.open_stream(timeout=5.0)
        print(f"Connected to '{name}'.")

    def stop(self) -> None:
        inlet, self.inlet = self.inlet, None
        if inlet is not None:
            try:
                inlet.close_stream()
            except Exception:
                pass

    def poll(self) -> list[Sample]:
        if self.inlet is None:
            return []
        data, stamps = self.inlet.pull_chunk(timeout=0.0, max_samples=1024)
        return [(float(ts), float(row[0])) for row, ts in zip(data, stamps)]


def wall_time() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class SessionLogger:
    """CSV files are flushed each poll and at every trial/session boundary."""
    def __init__(self, participant: str, directory: Path, config: dict = CONFIG):
        if re.fullmatch(config["participant_pattern"], participant) is None:
            raise ValueError("Use a participant code with 1-32 letters, digits, underscores or hyphens.")
        self.config = config
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        suffix = f"{participant}_{self.stamp}.csv"
        self.event_path = self.directory / f"events_{suffix}"
        self.sample_path = self.directory / f"samples_{suffix}"
        self.summary_path = self.directory / f"summary_{suffix}"
        self._files = []
        self.closed = False
        try:
            for path in (self.event_path, self.sample_path):
                self._files.append(path.open("x", encoding=config["csv_encoding"], newline=""))
            self.events = csv.writer(self._files[0])
            self.samples = csv.writer(self._files[1])
            self.events.writerow(EVENT_FIELDS)
            self.samples.writerow(SAMPLE_FIELDS)
            self.flush()
        except Exception:
            self.close()
            raise

    def write_event(self, event: Event) -> None:
        self.events.writerow((wall_time(), event.trial,
                              event.target if event.target is not None else "None",
                              event.phase, event.device or "", event.event, event.count, event.score))

    def write_samples(self, samples: list[Sample], received_at: float,
                      context: SampleContext, wall: str) -> None:
        for source_timestamp, p in samples:
            self.samples.writerow((wall, repr(received_at), source_timestamp,
                                   context.trial if context.trial is not None else "",
                                   context.device or "", context.phase or "", p))

    def write_summary(self, rows: list[dict]) -> None:
        # Replace atomically so an interrupted rewrite cannot truncate the last summary.
        temporary = self.summary_path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding=self.config["csv_encoding"], newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
        temporary.replace(self.summary_path)

    def flush(self) -> None:
        for handle in self._files:
            if not handle.closed:
                handle.flush()

    def close(self) -> None:
        error = None
        for handle in self._files:
            try:
                if not handle.closed:
                    handle.close()  # flushes before closing
            except OSError as exc:
                error = exc
        self.closed = True
        if error is not None:
            raise error


def poll_source(source: SignalSource, engine: ScanEngine, logger: SessionLogger,
                clock: Callable[[], float] = time.monotonic,
                wall_clock: Callable[[], str] = wall_time) -> tuple[float, float | None]:
    """Timestamp immediately AFTER poll returns, before processing any sample."""
    samples = source.poll()
    received_at = clock()
    wall = wall_clock()
    validate_samples(samples)
    engine.advance(received_at)
    context = engine.context()
    logger.write_samples(samples, received_at, context, wall)
    engine.receive(samples, received_at)
    return received_at, samples[-1][1] if samples else None


def voice_is_arabic(voice) -> bool:
    for language in getattr(voice, "languages", ()):
        if isinstance(language, bytes):
            language = language.decode("utf-8", errors="ignore")
        value = str(language).strip().lstrip("\x00\x01\x02\x03\x04\x05\x06\x07").lower()
        if value == "ar" or value.startswith(("ar-", "ar_", "arabic")):
            return True
        # SAPI may expose a hexadecimal Windows LCID, e.g. 401 / 0x0401.
        for token in value.split(";"):
            if re.fullmatch(r"(?:0x)?[0-9a-f]{3,4}", token):
                if int(token, 16) & 0x3FF == 0x01:
                    return True
    # Some SAPI adapters omit languages but retain a locale in the voice ID.
    return bool(re.search(r"(?:^|[_\\/ -])ar[-_]?(?:sa|eg|ae|bh|dz|iq|jo|kw|lb|ly|ma|om|qa|sy|tn|ye)(?:[_\\/ -]|$)",
                          str(getattr(voice, "id", "")).lower()))


class AudioAnnouncer:
    """One daemon worker owns all SAPI/COM and winsound calls; never calls Tk."""
    def __init__(self, base_directory: Path, config: dict = CONFIG):
        self.base_directory = base_directory
        self.config = config
        self.status = "Preparing Arabic audio..."
        self._jobs: queue.Queue = queue.Queue(maxsize=1)
        self._closed = threading.Event()
        self._generation = 0
        self._thread = threading.Thread(target=self._run, name="BCI-audio", daemon=True)
        self._thread.start()

    def _replace_job(self, job) -> None:
        try:
            self._jobs.get_nowait()
        except queue.Empty:
            pass
        self._jobs.put_nowait(job)

    def announce(self, index: int, deadline: float) -> None:
        self._generation += 1
        self._replace_job((self._generation, index, deadline))

    def cancel(self) -> None:
        self._generation += 1
        self._replace_job((self._generation, None, 0.0))

    def close(self) -> None:
        self._closed.set()
        self.cancel()
        # No blocking join: a broken audio driver must not prevent GUI exit.

    def _run(self) -> None:
        engine = None
        winsound = None
        pythoncom = None
        speech_errors = []

        def on_speech_error(name, exception):
            speech_errors.append(exception)

        try:
            if sys.platform == "win32":
                try:
                    import winsound as win_audio
                    winsound = win_audio
                except ImportError:
                    pass
                try:
                    import pythoncom as com
                    com.CoInitialize()
                    pythoncom = com
                    import pyttsx3
                    engine = pyttsx3.init("sapi5")
                    engine.connect("error", on_speech_error)
                    voice = next((v for v in engine.getProperty("voices") if voice_is_arabic(v)), None)
                    if voice is None:
                        engine.stop()
                        engine = None
                    else:
                        engine.setProperty("voice", voice.id)
                        engine.setProperty("rate", self.config["speech_rate"])
                        engine.setProperty("volume", self.config["speech_volume"])
                except Exception:
                    engine = None
            self.status = "Arabic voice ready" if engine else "Audio fallback: WAV files, then beep"
            while not self._closed.is_set():
                try:
                    generation, index, deadline = self._jobs.get(timeout=self.config["audio_poll_seconds"])
                except queue.Empty:
                    continue
                if winsound is not None:
                    try:
                        winsound.PlaySound(None, 0)
                    except Exception:
                        pass
                if (index is None or generation != self._generation
                        or self._closed.is_set() or time.monotonic() >= deadline):
                    continue
                if engine is not None:
                    try:
                        engine.say(self.config["arabic_labels"][index])
                        engine.startLoop(False)
                        try:
                            while engine.isBusy():
                                if self._closed.is_set() or generation != self._generation:
                                    engine.stop()
                                    break
                                engine.iterate()
                                if speech_errors:
                                    raise RuntimeError("Speech driver reported an error") from speech_errors[-1]
                                self._closed.wait(self.config["audio_poll_seconds"])
                        finally:
                            engine.endLoop()
                        if speech_errors:
                            raise RuntimeError("Speech driver reported an error") from speech_errors[-1]
                        continue
                    except Exception:
                        try:
                            engine.stop()
                        except Exception:
                            pass
                        engine = None
                        self.status = "Voice unavailable; using WAV / beep"
                # Never start a fallback announcement after its phase has expired.
                if generation != self._generation or self._closed.is_set() or time.monotonic() >= deadline:
                    continue
                if winsound is not None:
                    path = self.base_directory / self.config["sound_directory"] / self.config["sound_files"][index]
                    if path.is_file():
                        try:
                            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
                            self.status = f"Audio: {path.name}"
                            continue
                        except Exception:
                            pass
                    try:
                        winsound.Beep(self.config["beep_hz"], self.config["beep_ms"])
                        self.status = "Audio: beep + on-screen Arabic label"
                    except Exception:
                        self.status = "Audio unavailable; on-screen Arabic label active"
                else:
                    self.status = "Windows audio unavailable; on-screen Arabic label active"
        except Exception:
            self.status = "Audio unavailable; on-screen Arabic label active"
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
            if winsound is not None:
                try:
                    winsound.PlaySound(None, 0)
                except Exception:
                    pass
            if pythoncom is not None:
                pythoncom.CoUninitialize()


def arabic_display(text: str, config: dict = CONFIG) -> str:
    if config["arabic_rendering"] == "native":
        return text
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(text), base_dir="R")


# ======================= LIVE RADIO MODE (--radio) =======================
# Three live Arabic radio streams replace the virtual devices. Stream links were
# tested on 2026-11-12; public links can change, so re-test if one goes silent.
RADIO = {
    "devices": ["Quran Radio", "Sports Radio", "News Radio"],
    "arabic_labels": ["إذاعة القرآن الكريم", "الرياضية", "الإخبارية"],
    "radio_urls": [
        "https://live.kwikmotion.com/sbrksaquranradiolive/ksaquranradio/chunks.m3u8",  # SBA Quran Radio (Saudi)
        "https://carina.streamerr.co:2020/stream/OnSportFM",                         # On Sport FM (Arabic sports)
        "https://fm.alarabiya.net/fm/myStream/playlist.m3u8",                       # Al Arabiya FM (Arabic news)
    ],
    # No preview (Saleh, 2026-11-17): only the station name is announced while it is scanned.
    # Counting selects it: the station keeps playing and the trial ends there.
    "stop_after_activation": True,
}


# ===================== TWO-LEVEL MENU MODE (--menu) =====================
# Saleh, 2026-11-14: the main menu offers Radio / Devices (10 s window each); the chosen
# group then scans its three options. Radio stations are only named while scanned (no preview) and
# keep playing when chosen; devices are virtual tiles that turn ON.
# Saleh, 2026-11-17 (final system, matches the SDP2 report): the Devices group is
# Light (the real Shelly lamp), Alert (a Telegram message to a caregiver, see TelegramAlert;
# it was a planned SMS until 2026-11-19) and Extra (a reserved place that shows more
# appliances can be added).
# The air conditioner and TV are no longer in the menu; plain mode keeps CONFIG["devices"].
MENU_DEVICES = [CONFIG["lamp_device"], "Alert", "Extra"]
MENU_DEVICES_ARABIC = ["إنارة", "تنبيه", "إضافي"]
MENU = {
    "menu": {"main": ["Radio", "Devices"],
             "Radio": list(RADIO["devices"]),
             "Devices": list(MENU_DEVICES)},
    "menu_arabic": {"Radio": "راديو", "Devices": "أجهزة",
                    **dict(zip(RADIO["devices"], RADIO["arabic_labels"])),
                    **dict(zip(MENU_DEVICES, MENU_DEVICES_ARABIC))},
    "menu_icons": {"Radio": "radio", "Devices": "home",
                   **{name: "radio" for name in RADIO["devices"]},
                   **dict(zip(MENU_DEVICES, ("light", "alert", "extra")))},
    "menu_radio_urls": dict(zip(RADIO["devices"], RADIO["radio_urls"])),
}


class RadioPlayer:
    """Plays one live stream at a time: ffmpeg decodes it to PCM, sounddevice plays it.

    play() replaces whatever is playing. Volume changes apply within ~0.1 s.
    Every failure is reported through on_status and never raised into the GUI.
    """
    RATE, CHANNELS, BLOCK = 44100, 2, 4096

    def __init__(self, on_status: Callable[[str], None] = lambda _m: None):
        self.on_status = on_status
        self.volume = 1.0
        self._proc = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def play(self, url: str) -> None:
        self.stop()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(url, self._stop), daemon=True)
        self._thread.start()

    def set_volume(self, volume: float) -> None:
        self.volume = min(max(float(volume), 0.0), 1.0)

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self, url: str, stop: threading.Event) -> None:
        try:
            import numpy as np, sounddevice as sd, imageio_ffmpeg, subprocess
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                   "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5",
                   "-rw_timeout", "10000000", "-i", url, "-vn",
                   "-ac", str(self.CHANNELS), "-ar", str(self.RATE), "-f", "s16le", "-"]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    stdin=subprocess.DEVNULL, creationflags=flags)
            with self._lock:
                if stop.is_set():
                    proc.kill(); return
                self._proc = proc
            frame = 2 * self.CHANNELS
            with sd.RawOutputStream(samplerate=self.RATE, channels=self.CHANNELS, dtype="int16",
                                    blocksize=self.BLOCK) as out:
                self.on_status("Radio: playing")
                while not stop.is_set():
                    data = proc.stdout.read(self.BLOCK * frame)
                    if not data:
                        if not stop.is_set():
                            self.on_status("Radio: stream ended or not reachable (check the internet)")
                        break
                    data = data[: len(data) - len(data) % frame]
                    pcm = np.frombuffer(data, dtype=np.int16)
                    if self.volume < 0.999:
                        pcm = (pcm.astype(np.float32) * self.volume).astype(np.int16)
                    out.write(pcm.tobytes())
        except Exception as exc:
            self.on_status(f"Radio error: {exc}")


# ========================= REAL LAMP (Shelly 1 Gen3) =========================
class LampNotFound(RuntimeError):
    pass


def lamp_options(config: dict) -> list[str]:
    """Every option a trial can switch on: the menu's leaves in menu mode, else the devices."""
    menu = config.get("menu")
    if menu:
        return [option for group in menu["main"] for option in menu[group]]
    return list(config["devices"])


class ShellyLamp:
    """The real lamp: a Shelly 1 Gen3 relay, local HTTP JSON-RPC (about 36 ms per command).

    connect() blocks at startup: it finds the device by its id (the hotspot hands out a
    DHCP address that can move) and switches it OFF. set() never blocks the GUI: a worker
    thread sends only the newest wanted state, and a failed command triggers one new
    search for the device. Failures go to `status` and on_status, never into the GUI.
    """
    HOTSPOT_PREFIX = "192.168.137"     # Windows Mobile Hotspot subnet, searched first

    def __init__(self, device_id: str, ip: str = "", timeout: float = 2.0,
                 on_status: Callable[[str], None] = lambda _m: None):
        self.device_id, self.ip, self.timeout = device_id, ip or None, timeout
        self.on_status = on_status
        self.status = "Real lamp: not connected"
        self._wanted: queue.Queue = queue.Queue()
        self._thread = None
        self._closed = False

    def _get(self, ip: str, path: str, timeout: float) -> dict:
        with urllib.request.urlopen(f"http://{ip}{path}", timeout=timeout) as response:
            return json.loads(response.read().decode())

    def _probe(self, ip: str) -> bool:
        try:
            return self._get(ip, "/shelly", 0.6).get("id") == self.device_id
        except Exception:
            return False

    def _prefixes(self) -> list[str]:
        prefixes = [self.HOTSPOT_PREFIX]
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ip = info[4][0]
                prefix = ip.rsplit(".", 1)[0]
                if not ip.startswith(("127.", "169.254.")) and prefix not in prefixes:
                    prefixes.append(prefix)
        except OSError:
            pass
        return prefixes

    def find(self) -> str | None:
        if self.ip and self._probe(self.ip):
            return self.ip
        for prefix in self._prefixes():
            addresses = [f"{prefix}.{host}" for host in range(1, 255)]
            with ThreadPoolExecutor(max_workers=128) as pool:
                hits = list(pool.map(self._probe, addresses))
            for address, hit in zip(addresses, hits):
                if hit:
                    return address
        return None

    def _switch(self, on: bool) -> None:
        self._get(self.ip, f"/rpc/Switch.Set?id=0&on={'true' if on else 'false'}", self.timeout)

    def _set_status(self, message: str) -> None:
        self.status = message
        self.on_status(message)

    def connect(self) -> str:
        ip = self.find()
        if ip is None:
            raise LampNotFound("Shelly lamp not found. Turn on the Windows hotspot 'BCI' (2.4 GHz), "
                               "make sure the lamp is powered, then start again. "
                               "To run without the real lamp, add --no-lamp.")
        self.ip = ip
        self._switch(False)                 # known state before the first trial
        self._set_status(f"Real lamp: OFF ({ip})")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return ip

    def set(self, on: bool) -> None:
        if self._thread is not None and not self._closed:
            self._wanted.put(bool(on))

    def _run(self) -> None:
        while True:
            on = self._wanted.get()
            try:
                while on is not None:       # several queued commands: only the newest matters
                    on = self._wanted.get_nowait()
            except queue.Empty:
                pass
            if on is None or self._closed:
                return
            self._apply(on)

    def _apply(self, on: bool) -> None:
        try:
            self._switch(on)
        except Exception as exc:
            self._set_status(f"Real lamp ERROR ({exc}). Searching for the Shelly ...")
            ip = self.find()
            if self._closed:
                return
            if ip is None:
                self._set_status("Real lamp ERROR: Shelly not on the network. Check the BCI hotspot.")
                return
            self.ip = ip
            try:
                self._switch(on)
            except Exception as exc2:
                self._set_status(f"Real lamp ERROR: {exc2}")
                return
        self._set_status(f"Real lamp: {'ON' if on else 'OFF'} ({self.ip})")

    def close(self) -> None:
        """Stop the worker and switch the lamp OFF. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        if self._thread is not None:
            self._wanted.put(None)
            self._thread.join(timeout=5.0)
            self._thread = None
        if self.ip:
            try:
                self._switch(False)
                self._set_status(f"Real lamp: OFF ({self.ip})")
            except Exception as exc:
                self._set_status(f"Real lamp ERROR while switching OFF: {exc}")


class DeviceTile:
    def __init__(self, parent, index: int, config: dict):
        import tkinter as tk
        self.config = config
        self.index = index
        self.colors = config["colors"]
        self.canvas = tk.Canvas(parent, height=285, width=285, bg=self.colors["panel"],
                                highlightthickness=3, highlightbackground=self.colors["border"])
        self.canvas.grid(row=0, column=index, sticky="nsew", padx=7)
        self.canvas.bind("<Configure>", lambda _event: self._draw())
        self.state = (False, False, "", "OFF")
        self.item: tuple[str, str, str] | None = None   # (name, Arabic label, icon) in menu mode

    def set_item(self, name: str, arabic: str, icon: str) -> None:
        if (name, arabic, icon) != self.item:
            self.item = (name, arabic, icon)
            self._draw()

    def update(self, on: bool, current: bool, timer: str, state: str) -> None:
        new_state = (on, current, timer, state)
        if new_state != self.state:
            self.state = new_state
            self._draw()

    def _draw(self) -> None:
        c = self.canvas
        c.delete("all")
        on, current, timer, state = self.state
        colors = self.colors
        bg = colors["on"] if on else colors["panel"]
        fg = colors["on_text"] if on else colors["text"]
        border = colors["current"] if current else colors["on_border"] if on else colors["border"]
        c.configure(bg=bg, highlightbackground=border)
        x = c.winfo_width() / 2
        sizes = self.config["font_sizes"]
        if self.item is not None:
            name, arabic, icon = self.item
        else:
            name = self.config["devices"][self.index]
            arabic = self.config["arabic_labels"][self.index]
            icon = "radio" if self.config.get("radio_urls") else ("ac", "tv", "light")[self.index]
        # Vector icons are drawn in tkinter; no image assets or hardware needed.
        if icon == "home":
            c.create_polygon(x-55, 52, x, 14, x+55, 52, outline=fg, fill="", width=3)
            c.create_rectangle(x-42, 52, x+42, 92, outline=fg, width=3)
            c.create_rectangle(x-11, 66, x+11, 92, outline=fg, width=3)
        elif icon == "radio":
            c.create_rectangle(x-55, 30, x+55, 88, outline=fg, width=3)
            c.create_oval(x-45, 40, x-7, 78, outline=fg, width=3)
            for yy in (46, 59, 72):
                c.create_line(x+5, yy, x+45, yy, fill=fg, width=3)
            c.create_line(x+30, 30, x+50, 10, fill=fg, width=3)
        elif icon == "ac":
            c.create_rectangle(x-55, 22, x+55, 68, outline=fg, width=3)
            c.create_line(x-45, 54, x+45, 54, fill=fg, width=3)
            for offset in (-30, 0, 30):
                c.create_line(x+offset, 74, x+offset, 91, fill=fg, width=2, arrow="last")
        elif icon == "tv":
            c.create_rectangle(x-52, 18, x+52, 78, outline=fg, width=3)
            c.create_line(x, 79, x, 91, fill=fg, width=3)
            c.create_line(x-25, 92, x+25, 92, fill=fg, width=3)
        elif icon == "alert":                       # bell
            c.create_arc(x-34, 14, x+34, 82, start=0, extent=180, outline=fg, style="arc", width=3)
            c.create_line(x-34, 48, x-40, 78, fill=fg, width=3)
            c.create_line(x+34, 48, x+40, 78, fill=fg, width=3)
            c.create_line(x-46, 78, x+46, 78, fill=fg, width=3)
            c.create_oval(x-8, 82, x+8, 94, outline=fg, width=3)
        elif icon == "extra":                       # plus sign in a dashed circle
            c.create_oval(x-40, 14, x+40, 94, outline=fg, width=3, dash=(6, 4))
            c.create_line(x-22, 54, x+22, 54, fill=fg, width=4)
            c.create_line(x, 32, x, 76, fill=fg, width=4)
        else:
            c.create_oval(x-26, 16, x+26, 67, outline=fg, width=3,
                          fill=colors["on_border"] if on else bg)
            c.create_rectangle(x-12, 65, x+12, 82, outline=fg, width=3)
            c.create_line(x-8, 88, x+8, 88, fill=fg, width=3)
        c.create_text(x, 120, text=name, fill=fg,
                      font=(self.config["font"], sizes["device"], "bold"))
        c.create_text(x, 164, text=arabic_display(arabic, self.config),
                      fill=fg, font=(self.config["arabic_font"], sizes["arabic"]))
        c.create_text(x, 211, text="ON" if on else state, fill=fg,
                      font=(self.config["font"], sizes["device"], "bold"))
        c.create_text(x, 254, text=timer, fill=colors["current"] if not on else fg,
                      font=(self.config["font"], sizes["timer"], "bold"))


class AlertNotConfigured(RuntimeError):
    pass


class TelegramAlert:
    """The alert: one Telegram Bot API message to the caregiver's chat.

    check() blocks at startup (getMe), so a wrong token or no internet is found before the
    session. send() never blocks the GUI: a worker thread posts sendMessage, measures the time
    until Telegram confirms it, appends one row to logs/alerts.csv and reports to `status`.
    The token never appears in a status, a log or an error message.
    """
    API = "https://api.telegram.org"
    LOG_FIELDS = ("wall time", "ok", "seconds to confirmation", "error")

    def __init__(self, token: str, chat_id: str, text: str, timeout: float = 10.0,
                 log_path: Path | None = None,
                 on_status: Callable[[str], None] = lambda _m: None):
        self.token, self.chat_id, self.text, self.timeout = token, str(chat_id), text, timeout
        self.log_path, self.on_status = log_path, on_status
        self.status = "Telegram alert: not checked"
        self.results: list[tuple[bool, float, str]] = []
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()

    @staticmethod
    def read_secret(path: Path) -> dict:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        except (OSError, ValueError) as exc:
            raise AlertNotConfigured(f"Cannot read {Path(path).name}: {exc}") from None
        return data if isinstance(data, dict) else {}

    @classmethod
    def from_file(cls, path: Path, text: str, timeout: float = 10.0, log_path: Path | None = None,
                  on_status: Callable[[str], None] = lambda _m: None) -> "TelegramAlert":
        data = cls.read_secret(path)
        token, chat_id = str(data.get("token", "")).strip(), str(data.get("chat_id", "")).strip()
        if not token or not chat_id:
            raise AlertNotConfigured(
                f"Telegram alert is not set up: put the bot token in {Path(path).name}, send /start "
                "to the bot from the caregiver's Telegram, then run: python bci_home.py --telegram-setup. "
                "To run without the alert, add --no-alert.")
        return cls(token, chat_id, text, timeout, log_path, on_status)

    def _clean(self, message: str) -> str:
        return message.replace(self.token, "<token>") if self.token else message

    def _post(self, method: str, params: dict) -> dict:
        request = urllib.request.Request(f"{self.API}/bot{self.token}/{method}",
                                         data=urllib.parse.urlencode(params).encode("utf-8"))
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                reply = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                reply = json.loads(exc.read().decode("utf-8"))
            except Exception:
                raise RuntimeError(f"HTTP {exc.code}") from None
        except Exception as exc:
            raise RuntimeError(self._clean(str(exc))) from None
        if not reply.get("ok"):
            raise RuntimeError(self._clean(str(reply.get("description", "Telegram API error"))))
        return reply["result"]

    def _set_status(self, message: str) -> None:
        self.status = message
        self.on_status(message)

    def check(self) -> str:
        """Verify the token with getMe; returns the bot's username."""
        name = self._post("getMe", {}).get("username", "?")
        self._set_status(f"Telegram alert: ready (@{name})")
        return name

    def send(self, text: str | None = None) -> None:
        thread = threading.Thread(target=self._send, args=(text or self.text,), daemon=True)
        with self._lock:
            self._threads.append(thread)
        thread.start()

    def _send(self, text: str) -> None:
        wall = datetime.now().astimezone()
        started = time.monotonic()
        try:
            self._post("sendMessage", {"chat_id": self.chat_id,
                                       "text": text + "\n" + wall.strftime("%Y-%m-%d %H:%M:%S")})
            ok, error = True, ""
        except Exception as exc:
            ok, error = False, self._clean(str(exc))
        seconds = time.monotonic() - started
        with self._lock:
            self.results.append((ok, seconds, error))
        self._log(wall, ok, seconds, error)
        self._set_status(f"Telegram alert: sent ({seconds:.2f} s)" if ok
                         else f"Telegram alert ERROR: {error}")

    def _log(self, wall, ok: bool, seconds: float, error: str) -> None:
        if self.log_path is None:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            new = not self.log_path.exists()
            with open(self.log_path, "a", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                if new:
                    writer.writerow(self.LOG_FIELDS)
                writer.writerow((wall.isoformat(timespec="milliseconds"), ok, f"{seconds:.3f}", error))
        except OSError:
            pass

    def close(self, timeout: float = 5.0) -> None:
        """Wait briefly for messages still being sent. Safe to call more than once."""
        with self._lock:
            threads, self._threads = self._threads, []
        for thread in threads:
            thread.join(timeout=timeout)


def telegram_setup(secret_path: Path, timeout: float = 10.0) -> int:
    """Store the chat id of the newest message sent to the bot (the caregiver's /start)."""
    data = TelegramAlert.read_secret(secret_path)
    token = str(data.get("token", "")).strip()
    if not token:
        print(f"Put the bot token from @BotFather in {secret_path.name} first.")
        return 1
    bot = TelegramAlert(token, "", "", timeout)
    try:
        name = bot.check()
        updates = bot._post("getUpdates", {})
    except Exception as exc:
        print(f"Telegram error: {exc}")
        return 1
    chats = [u["message"]["chat"] for u in updates if "message" in u and "chat" in u["message"]]
    if not chats:
        print(f"Bot @{name} works, but no message has reached it yet. "
              "From the caregiver's Telegram, open the bot, press Start, then run this again.")
        return 1
    chat = chats[-1]
    data["chat_id"] = str(chat["id"])
    secret_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    who = chat.get("first_name") or chat.get("title") or "this user"
    print(f"Bot @{name}: alerts will go to the chat of {who}.")
    return 0


class ExperimentApp:
    def __init__(self, root, participant: str, source: SignalSource,
                 logger: SessionLogger, config: dict = CONFIG, audio=None,
                 source_started: bool = False, lamp=None, alert=None):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.source, self.logger, self.config = root, source, logger, config
        self.menu_mode = bool(config.get("menu"))
        self.engine = MenuScanEngine(config) if self.menu_mode else ScanEngine(config)
        audio_config = config
        if self.menu_mode:
            # Announce by position in the full option list; no menu WAVs exist, so it beeps.
            names = self.engine.all_options
            audio_config = dict(config, arabic_labels=[config["menu_arabic"][n] for n in names],
                                sound_files=[f"menu_{i + 1}.wav" for i in range(len(names))])
        self.audio = audio or AudioAnnouncer(Path(__file__).resolve().parent, audio_config)
        self.lamp = lamp     # ShellyLamp (or a test double); None = virtual tile only
        self.alert = alert   # TelegramAlert (or a test double); None = virtual tile only
        self.radio = None
        if config.get("radio_urls") or config.get("menu_radio_urls"):
            self.radio = RadioPlayer(on_status=lambda m: print(m, flush=True))
        self._tile_count = 3
        self.closed = False
        self.after_id = None
        self.focus_after_id = None
        self.latest_p: float | None = None
        self._last_result = "No completed trials yet."
        self._summary_shown = False
        colors, sizes = config["colors"], config["font_sizes"]
        root.title(config["window_title"])
        root.geometry(config["geometry"])
        root.minsize(*config["minimum_size"])
        root.configure(bg=colors["background"])
        root.option_add("*Font", (config["font"], sizes["body"]))
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("BCI.Horizontal.TProgressbar", background=colors["current"],
                        troughcolor=colors["panel"], borderwidth=0)

        def label(parent, text="", **kwargs):
            return tk.Label(parent, text=text, bg=colors["background"], fg=colors["text"], **kwargs)

        container = tk.Frame(root, bg=colors["background"], padx=22, pady=14)
        container.pack(fill="both", expand=True)
        header = tk.Frame(container, bg=colors["background"])
        header.pack(fill="x")
        label(header, "BCI HOME", font=(config["font"], sizes["title"], "bold")).pack(side="left")
        devices_text = (f"{config['lamp_device']} = REAL lamp" if lamp is not None
                        else "Virtual devices only")
        label(header, f"Participant {participant}  |  {devices_text}").pack(side="right")
        label(container, "Click this window for focus. Hold SPACE to simulate counting; release to rest.",
              anchor="w").pack(fill="x", pady=(4, 13))

        controls = tk.Frame(container, bg=colors["background"])
        controls.pack(fill="x", pady=(0, 12))
        label(controls, "TARGET").pack(side="left", padx=(0, 10))
        self.target_var = tk.StringVar(value="None")
        if self.menu_mode:
            targets = [f"{g} → {o}" for g in self.engine.groups for o in self.engine.menu[g]]
        else:
            targets = list(config["devices"])
        self.target_box = ttk.Combobox(controls, textvariable=self.target_var,
                                      values=[*targets, "None"], state="readonly",
                                      width=28 if self.menu_mode else 20)
        self.target_box.pack(side="left", padx=(0, 12))

        def button(text, command, color):
            result = tk.Button(controls, text=text, command=command, bg=color, fg="white",
                               activebackground=color, activeforeground="white", relief="flat",
                               padx=15, pady=8, takefocus=False)
            result.pack(side="left", padx=5)
            return result

        self.start_button = button("Start trial", self.start_trial, colors["button"])
        self.stop_button = button("Stop trial", self.stop_trial, colors["danger"])
        self.stop_button.configure(state="disabled")
        self.end_button = button("End session", self.end_session, colors["border"])
        self.phase_label = label(container, "Choose a target, then start a trial.",
                                 font=(config["font"], sizes["phase"], "bold"), anchor="w")
        self.phase_label.pack(fill="x", pady=(0, 12))
        tiles = tk.Frame(container, bg=colors["background"])
        tiles.pack(fill="x")
        self.tiles_frame = tiles
        for index in range(3):
            tiles.columnconfigure(index, weight=1, uniform="device")
        self.tiles = [DeviceTile(tiles, i, config) for i in range(3)]
        self.probability_label = label(container, "Latest counting probability: waiting for sample", anchor="w")
        self.probability_label.pack(fill="x", pady=(16, 5))
        self.probability = ttk.Progressbar(container, maximum=1, style="BCI.Horizontal.TProgressbar")
        self.probability.pack(fill="x")
        self.count_label = label(container, f"Window count: 0 / {config['K']}  |  p > {config['threshold']}", anchor="w")
        self.count_label.pack(fill="x", pady=(5, 10))
        self.result_label = label(container, self._last_result, justify="left", anchor="w")
        if self.menu_mode:
            self.result_label.configure(wraplength=1060)   # a menu trial can score up to ~8 windows
        self.result_label.pack(fill="x", pady=(0, 7))
        self.summary_label = label(container, "", justify="left", anchor="w")
        self.summary_label.pack(fill="x")
        self.audio_label = label(container, "", anchor="w", font=(config["font"], sizes["small"]))
        self.audio_label.pack(side="bottom", fill="x", pady=(5, 0))
        self.lamp_label = label(container, "", anchor="w", font=(config["font"], sizes["small"]))
        if lamp is not None or alert is not None:
            self.lamp_label.pack(side="bottom", fill="x")
        self.focus_label = label(container, "", anchor="w", font=(config["font"], sizes["small"]))
        self.focus_label.pack(side="bottom", fill="x")
        root.protocol("WM_DELETE_WINDOW", self.end_session)
        root.report_callback_exception = self._callback_error
        try:
            if not source_started:
                source.start()
            logger.write_summary(self.engine.summary())
        except Exception:
            self.audio.close()
            raise
        self.focus_after_id = root.after_idle(self._focus_window)
        self._render(time.monotonic())
        self.after_id = root.after(config["tick_ms"], self._tick)

    def _focus_window(self) -> None:
        self.focus_after_id = None
        if not self.closed:
            self.root.focus_set()

    def _handle_events(self) -> None:
        for event in self.engine.drain_events():
            self.logger.write_event(event)
            if self.lamp is not None:
                if event.event == "trial_start":
                    self.lamp.set(False)     # the real lamp resets with the tiles (Saleh, 2026-11-14)
                elif event.event == "activated" and event.device == self.config["lamp_device"]:
                    self.lamp.set(True)
            if (self.alert is not None and event.event == "activated"
                    and event.device == self.config["alert_device"]):
                self.alert.send()            # at once, no second confirmation (Saleh, 2026-11-19)
            if self.radio is not None and self.menu_mode:
                # Saleh, 2026-11-17: no preview. While an option is scanned only its name is
                # announced; a station starts playing only when it is selected.
                if event.event == "announce":
                    self.radio.stop()
                elif event.event == "activated":
                    url = self.config["menu_radio_urls"].get(event.device)
                    if url:
                        self.radio.set_volume(1.0)
                        self.radio.play(url)
                elif event.event in ("trial_start", "trial_aborted"):
                    self.radio.stop()
                elif event.event == "trial_end" and not self.engine.results[-1].activated:
                    self.radio.stop()
            elif self.radio is not None:
                if event.event == "announce":
                    self.radio.stop()          # no preview (Saleh, 2026-11-17): the name only
                elif event.event == "activated":
                    self.radio.set_volume(1.0)
                    self.radio.play(self.config["radio_urls"][self.engine.devices.index(event.device)])
                elif event.event == "trial_aborted":
                    self.radio.stop()          # Stop trial silences the radio
                elif event.event == "trial_end" and not self.engine.results[-1].activated:
                    self.radio.stop()          # scan ended with no selection
            if event.event == "announce":
                # Ignore announcements that were entirely missed by a delayed tick.
                deadline = event.at + self.config["announce_seconds"]
                if time.monotonic() < deadline:
                    names = self.engine.all_options if self.menu_mode else self.engine.devices
                    self.audio.announce(names.index(event.device), deadline)
            elif event.event in ("trial_end", "trial_aborted"):
                self.audio.cancel()
                result = self.engine.results[-1]
                if result.aborted and self.menu_mode:
                    scores = "  |  ".join(f"{d}: {s}" for d, s in result.scores.items()) or "no window scored"
                    self._last_result = (f"Trial {result.trial}: ABORTED. Excluded from all summary totals.\n"
                                         + scores)
                elif result.aborted:
                    scores = "  |  ".join(f"{d}: {result.scores.get(d, 'unscored')}" for d in self.engine.devices)
                    self._last_result = (f"Trial {result.trial}: ABORTED. Excluded from all summary totals.\n"
                                         + scores)
                else:
                    scores = "  |  ".join(f"{d}: {s}" for d, s in result.scores.items())
                    self._last_result = (f"Trial {result.trial} | Target: {result.target or 'None'} | "
                                         f"{'PERFECT' if result.perfect else 'Not perfect'}\n{scores}")
                self.logger.write_summary(self.engine.summary())
        self.logger.flush()

    def _poll(self) -> float:
        now, p = poll_source(self.source, self.engine, self.logger)
        if p is not None:
            self.latest_p = p
        self._handle_events()
        return now

    def _tick(self) -> None:
        self.after_id = None
        if self.closed:
            return
        try:
            now = self._poll()
            self._render(now)
            self.after_id = self.root.after(self.config["tick_ms"], self._tick)
        except Exception as exc:
            self._fatal_error(exc)

    def start_trial(self) -> None:
        if self.closed or self.engine.active:
            return
        try:
            # Drain idle samples before starting the next trial.
            self._poll()
            target = self.target_var.get()
            if "→" in target:
                target = target.split("→")[-1].strip()    # "Radio → Sports Radio" -> "Sports Radio"
            self.engine.start_trial(None if target == "None" else target, time.monotonic())
            self._handle_events()
            self.root.focus_set()
            self._render(time.monotonic())
        except Exception as exc:
            self._fatal_error(exc)

    def stop_trial(self) -> None:
        if self.closed or not self.engine.active:
            return
        try:
            self.engine.abort(time.monotonic())
            self.audio.cancel()
            self._handle_events()
            self.root.focus_set()
            self._render(time.monotonic())
        except Exception as exc:
            self._fatal_error(exc)

    def _summary_text(self, detailed: bool = False) -> str:
        rows = self.engine.summary() if detailed else self.engine.summary()[:1]
        lines = []
        for row in rows:
            name = "Session" if row["scope"] == "overall" else f"Target {row['target']}"
            lines.append(f"{name}: {row['hits']} hits, {row['misses']} misses, "
                         f"{row['correct rejections']} correct rejections, {row['false activations']} false activations; "
                         f"perfect {row['perfect trials']} / {row['completed trials']}")
        return "\n".join(lines)

    def _render(self, now: float) -> None:
        e = self.engine
        remaining = math.ceil(e.seconds_left(now))
        phase = e.phase
        if phase == "ready":
            text = f"Trial {e.trial} | Get ready: {remaining} s"
        elif phase == "announce":
            text = f"{e.current_device} | Announcement: {remaining} s"
        elif phase == "window":
            text = f"{e.current_device} | Selection window: {remaining} s"
        elif phase == "pause":
            text = f"{e.current_device} is ON | Next step in {remaining} s"
        else:
            text = "Trial ended. Choose a target to start another." if e.trial else "Choose a target, then start a trial."
        if self.menu_mode and e.active:
            menu_name = "Main menu" if e.level == "main" else f"{e.level} menu"
            if phase == "pause" and e.level == "main":
                text = f"{e.current_device} chosen | Opening in {remaining} s"
            text = f"{menu_name}  |  {text}"
        self.phase_label.configure(text=text)
        self.start_button.configure(state="disabled" if e.active else "normal")
        self.stop_button.configure(state="normal" if e.active else "disabled")
        self.target_box.configure(state="disabled" if e.active else "readonly")
        if self.menu_mode:
            self._render_menu_tiles(remaining)
        else:
            self._render_tiles(remaining)
        self._render_status()

    def _layout_tiles(self, count: int) -> None:
        if count == self._tile_count:
            return
        self._tile_count = count
        for index, tile in enumerate(self.tiles):
            if index < count:
                tile.canvas.grid()
                self.tiles_frame.columnconfigure(index, weight=1, uniform="device")
            else:
                tile.canvas.grid_remove()
                self.tiles_frame.columnconfigure(index, weight=0, uniform="")

    def _render_menu_tiles(self, remaining: int) -> None:
        e, phase = self.engine, self.engine.phase
        options = e.options
        self._layout_tiles(len(options))
        for index, name in enumerate(options):
            tile = self.tiles[index]
            tile.set_item(name, self.config["menu_arabic"][name], self.config["menu_icons"][name])
            current = e.active and e.current_device == name
            if current and phase == "window":
                state = "SELECT"
            elif current and phase == "announce":
                state = "LISTEN"
            elif current and phase == "pause":
                state = "OPENING"
            else:
                state = "MENU" if name in e.groups else "OFF"
            tile.update(name in e.on, current, f"{remaining} s" if current and phase == "window" else "", state)

    def _render_tiles(self, remaining: int) -> None:
        e, phase = self.engine, self.engine.phase
        for index, tile in enumerate(self.tiles):
            device = e.devices[index]
            current = e.active and e.current_device == device
            timer = f"{remaining} s" if current and phase == "window" else ""
            state = "SELECT" if current and phase == "window" else "LISTEN" if current else "OFF"
            tile.update(device in e.on, current, timer, state)

    def _render_status(self) -> None:
        e = self.engine
        if self.latest_p is not None:
            self.probability["value"] = self.latest_p
            self.probability_label.configure(text=f"Latest counting probability: {self.latest_p:.3f}")
        self.count_label.configure(text=f"Window count: {e.count} / {self.config['K']}  |  p > {self.config['threshold']} (non-consecutive)")
        self.result_label.configure(text=self._last_result)
        self.summary_label.configure(text=self._summary_text())
        self.audio_label.configure(text=self.audio.status)
        statuses = [d.status for d in (self.lamp, self.alert) if d is not None]
        if statuses:
            self.lamp_label.configure(text="  |  ".join(statuses))
        self.focus_label.configure(text="Keyboard focus active" if has_keyboard_focus(self.root)
                                   else "Click this window to restore keyboard focus. SPACE input requires focus.")

    def _callback_error(self, _kind, value, _traceback) -> None:
        self._fatal_error(value)

    def _fatal_error(self, exc: Exception) -> None:
        if self.closed:
            return
        self.end_session(error=f"The session stopped safely after an error: {exc}")

    def end_session(self, error: str | None = None) -> None:
        from tkinter import messagebox
        if self.closed:
            return
        self.closed = True
        issues = [error] if error else []
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.focus_after_id is not None:
            self.root.after_cancel(self.focus_after_id)
            self.focus_after_id = None
        self.audio.close()
        if self.radio is not None:
            self.radio.stop()
        if self.lamp is not None:
            self.lamp.close()                # lamp OFF at session end
        if self.alert is not None:
            self.alert.close()               # let a message that is being sent finish
        # Abort first: no remaining source samples may activate a device on close.
        if self.engine.active:
            self.engine.abort(time.monotonic())
        # Drain any final received samples as idle after aborting. On an input
        # error, do not call the failing source again during shutdown.
        actions = [self._handle_events]
        if error is None:
            actions.append(self._poll)
        actions.extend((self.source.stop,
                        lambda: self.logger.write_summary(self.engine.summary()), self.logger.close))
        for action in actions:
            try:
                action()
            except Exception as exc:
                issues.append(str(exc))
        try:
            if issues:
                messagebox.showerror("Session ended", "\n".join(issues), parent=self.root)
            self._summary_shown = True
            messagebox.showinfo("Session summary",
                                self._summary_text(detailed=True) + "\n\nAborted trials are excluded.\n"
                                + (f"Summary: {self.logger.summary_path}" if not issues else "Check the log folder for saved files."),
                                parent=self.root)
        finally:
            self.root.destroy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Virtual home-device BCI experiment (keyboard or live EEG via LSL).")
    parser.add_argument("--source", choices=("keyboard", "lsl"), default="keyboard")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--radio", action="store_true", help="three live radio stations instead of virtual devices")
    mode.add_argument("--menu", action="store_true",
                      help="two-level menu: Radio / Devices, then the three options of the chosen group")
    parser.add_argument("--no-lamp", action="store_true",
                        help="do not use the real Shelly lamp; Light stays a virtual tile")
    parser.add_argument("--no-alert", action="store_true",
                        help="do not send the Telegram alert; Alert stays a virtual tile")
    tools = parser.add_mutually_exclusive_group()
    tools.add_argument("--telegram-setup", action="store_true",
                       help="store the chat id of the caregiver who pressed Start in the bot, then exit")
    tools.add_argument("--telegram-test", action="store_true",
                       help="send one test alert and print the time to confirmation, then exit")
    args = parser.parse_args(argv)
    base = Path(__file__).resolve().parent
    secret_path = base / CONFIG["telegram_secret_file"]
    if args.telegram_setup:
        return telegram_setup(secret_path, CONFIG["telegram_timeout"])
    if args.telegram_test:
        try:
            test = TelegramAlert.from_file(secret_path, CONFIG["telegram_text"], CONFIG["telegram_timeout"],
                                           base / CONFIG["log_directory"] / "alerts.csv",
                                           on_status=lambda m: print(m, flush=True))
            test.check()
            test.send("رسالة اختبار من BCI Home (test)")
            test.close(timeout=CONFIG["telegram_timeout"] + 2)
            return 0 if test.results and test.results[-1][0] else 1
        except Exception as exc:
            print(f"Telegram alert test failed: {exc}")
            return 1
    root = logger = source = app = lamp = alert = None
    try:
        validate_config(CONFIG)
        # The stub exits before importing Tk or asking for a participant. Once
        # implemented, the SAME LSLSource instance continues into the app.
        if args.radio:
            CONFIG.update(RADIO)
            validate_config(CONFIG)
            print("Radio mode: " + ", ".join(CONFIG["devices"]))
        if args.menu:
            CONFIG.update(MENU)
            MenuScanEngine(CONFIG)     # validates the menu before any window opens
            print("Menu mode: " + " / ".join(CONFIG["menu"]["main"]))
        if CONFIG["lamp_device"] in lamp_options(CONFIG):
            if args.no_lamp:
                print("Real lamp: disabled (--no-lamp); Light is a virtual tile only")
            else:
                print("Finding the Shelly lamp ...", flush=True)
                lamp = ShellyLamp(CONFIG["shelly_id"], CONFIG["shelly_ip"], CONFIG["shelly_timeout"],
                                  on_status=lambda m: print(m, flush=True))
                lamp.connect()
        if CONFIG["alert_device"] in lamp_options(CONFIG):
            if args.no_alert:
                print("Telegram alert: disabled (--no-alert); Alert is a virtual tile only")
            else:
                print("Checking the Telegram alert ...", flush=True)
                alert = TelegramAlert.from_file(secret_path, CONFIG["telegram_text"], CONFIG["telegram_timeout"],
                                                base / CONFIG["log_directory"] / "alerts.csv",
                                                on_status=lambda m: print(m, flush=True))
                alert.check()
        if args.source == "lsl":
            CONFIG["threshold"] = CONFIG["lsl_threshold"]
            CONFIG["K"] = CONFIG["lsl_K"]
            validate_config(CONFIG)
            print(f"Headset mode: threshold {CONFIG['threshold']}, K {CONFIG['K']}")
            source = LSLSource()
            source.start()
        # Detect required display packages before showing the participant prompt.
        for label in (*CONFIG["arabic_labels"], *CONFIG.get("menu_arabic", {}).values()):
            arabic_display(label)
        import tkinter as tk
        from tkinter import messagebox, simpledialog
        root = tk.Tk()
        root.withdraw()
        while True:
            participant = simpledialog.askstring("Participant code", "Enter a participant code (for example S01).\nDo not enter a name.", parent=root)
            if participant is None:
                root.destroy()
                return 0
            participant = participant.strip()
            if re.fullmatch(CONFIG["participant_pattern"], participant):
                break
            messagebox.showerror("Invalid code", "Use 1-32 letters, digits, underscores or hyphens. Start with a letter or digit.", parent=root)
        logger = SessionLogger(participant, base / CONFIG["log_directory"])
        source_started = source is not None
        source = source if source is not None else KeyboardSource(root)
        app = ExperimentApp(root, participant, source, logger, source_started=source_started, lamp=lamp, alert=alert)
        root.deiconify()
        root.mainloop()
        return 0
    except SourceNotConnected as exc:
        print(str(exc))
        return 0
    except KeyboardInterrupt:
        if app is not None:
            app.end_session()
        return 0
    except Exception as exc:
        message = f"Unable to start BCI Home: {exc}"
        if isinstance(exc, ImportError):
            message += "\nInstall dependencies with: python -m pip install -r requirements.txt"
        print(message, file=sys.stderr)
        if root is not None:
            try:
                from tkinter import messagebox
                messagebox.showerror("BCI Home", message, parent=root)
            except Exception:
                pass
        return 1
    finally:
        if app is not None and not app.closed:
            app.audio.close()
        if lamp is not None:
            lamp.close()
        if alert is not None:
            alert.close()
        if source is not None:
            try:
                source.stop()
            except Exception:
                pass
        if logger is not None and not logger.closed:
            logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
