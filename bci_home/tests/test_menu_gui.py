"""Real Tk test of menu mode: tiles switch between the 2-option and 3-option menus,
plays only the chosen station (no preview), keeps it, and stops on the next trial."""
import time

import pytest

import bci_home
from bci_home import ExperimentApp, SessionLogger, SignalSource
from test_gui import SilentAudio, pump, window  # noqa: F401  (window is a fixture)

Q, S, N = bci_home.RADIO["devices"]


class SpyRadio:
    def __init__(self):
        self.calls = []

    def play(self, url):
        self.calls.append(("play", url))

    def set_volume(self, v):
        pass

    def stop(self):
        self.calls.append(("stop",))


class ScriptedSource(SignalSource):
    """Counts (p = 0.95) only while the app's current window is one of `path`."""
    def __init__(self):
        self.app = None
        self.path = ()

    def start(self):
        pass

    def stop(self):
        pass

    def poll(self):
        e = self.app.engine if self.app else None
        counting = bool(e and e.active and e.phase == "window" and e.current_device in self.path)
        return [(time.monotonic(), 0.95 if counting else 0.2)]


def make_app(root, tmp_path, monkeypatch, lamp=None, menu=True, alert=None):
    from tkinter import messagebox
    monkeypatch.setattr(messagebox, "showinfo", lambda *a, **k: None)
    monkeypatch.setattr(messagebox, "showerror", lambda *a, **k: pytest.fail(str(a)))
    config = {**bci_home.CONFIG, **(bci_home.MENU if menu else {}),
              **dict(ready_seconds=0.2, announce_seconds=0.2, window_seconds=0.5, pause_seconds=0.1,
                     tick_ms=5, K=2)}
    source = ScriptedSource()
    app = ExperimentApp(root, "MENU_TEST", source, SessionLogger("MENU_TEST", tmp_path, config),
                        config, audio=SilentAudio(), source_started=True, lamp=lamp, alert=alert)
    source.app = app
    if menu:
        app.radio = SpyRadio()
    return app, source


def visible_tiles(app):
    return sum(1 for t in app.tiles if t.canvas.winfo_ismapped())


def test_menu_gui_radio_path_then_reset(window, tmp_path, monkeypatch):
    app, source = make_app(window, tmp_path, monkeypatch)
    window.update()
    assert visible_tiles(app) == 2                      # idle: main menu, Radio / Devices
    assert [t.item[0] for t in app.tiles[:2]] == ["Radio", "Devices"]

    source.path = ("Radio", S)
    app.target_var.set(f"Radio → {S}")
    app.start_trial()
    pump(window, lambda: not app.engine.active, timeout=6)
    r = app.engine.results[-1]
    assert r.target == S and r.activated == (S,) and r.perfect
    window.update()
    assert visible_tiles(app) == 3 and app.tiles[1].state[0]   # Sports tile shown ON
    urls = bci_home.MENU["menu_radio_urls"]
    plays = [c[1] for c in app.radio.calls if c[0] == "play"]
    assert plays == [urls[S]]                           # no preview: only the chosen station plays
    assert app.radio.calls[-1] == ("play", urls[S])     # not stopped after the selection

    source.path = ()
    app.target_var.set("None")
    app.start_trial()
    assert ("stop",) in app.radio.calls[-3:]            # new trial silences the old station
    pump(window, lambda: not app.engine.active, timeout=6)
    assert app.engine.results[-1].perfect and app.engine.results[-1].activated == ()
    window.update()
    assert visible_tiles(app) == 2
    app.end_session()
