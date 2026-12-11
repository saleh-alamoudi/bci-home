"""Real Shelly lamp on the Light option (Saleh, 2026-11-14).

The network is faked: FakeShelly answers like a Shelly 1 Gen3 at one address, so these
tests never touch the real device or the hotspot.
"""
import threading
import time

import pytest

import bci_home
from bci_home import LampNotFound, ShellyLamp, lamp_options, main
from test_gui import pump, window  # noqa: F401  (window is a fixture)
from test_menu_gui import make_app

LIGHT = bci_home.CONFIG["lamp_device"]
ALERT = bci_home.MENU["menu"]["Devices"][1]      # a menu device that is not the lamp


class FakeShelly(ShellyLamp):
    def __init__(self, at="192.168.137.189", ip=""):
        super().__init__("shelly1g3-test", ip=ip, timeout=0.5)
        self.at = at
        self.commands = []
        self._lock = threading.Lock()

    def _prefixes(self):
        return ["192.168.137", "10.0.0"]

    def _get(self, ip, path, timeout):
        if ip != self.at:
            raise OSError("host unreachable")
        if path == "/shelly":
            return {"id": self.device_id, "model": "S3SW-001X16EU"}
        assert path.startswith("/rpc/Switch.Set?id=0&on=")
        with self._lock:
            self.commands.append(path.endswith("true"))
        return {"was_on": False}


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            pytest.fail("lamp worker did not reach the expected state")
        time.sleep(0.005)


def test_connect_finds_device_by_id_and_switches_it_off():
    lamp = FakeShelly()
    assert lamp.connect() == "192.168.137.189"
    assert lamp.commands == [False]
    assert lamp.status == "Real lamp: OFF (192.168.137.189)"
    lamp.close()


def test_fixed_address_is_tried_first():
    lamp = FakeShelly(at="172.20.10.4", ip="172.20.10.4")    # not in the scanned prefixes
    assert lamp.connect() == "172.20.10.4"
    lamp.close()


def test_not_found_refuses_with_instructions():
    lamp = FakeShelly(at="8.8.8.8")
    with pytest.raises(LampNotFound, match="--no-lamp"):
        lamp.connect()


def test_set_on_then_close_switches_off_once():
    lamp = FakeShelly()
    lamp.connect()
    lamp.set(True)
    wait_for(lambda: lamp.commands[-1] is True)
    assert "ON" in lamp.status
    lamp.close()
    assert lamp.commands[-1] is False
    sent = len(lamp.commands)
    lamp.close()                          # second close: no new command
    lamp.set(True)                        # ignored after close
    time.sleep(0.05)
    assert len(lamp.commands) == sent


def test_moved_device_is_found_again():
    lamp = FakeShelly()
    lamp.connect()
    lamp.at = "10.0.0.7"                  # the hotspot gave the Shelly a new address
    lamp.set(True)
    wait_for(lambda: lamp.ip == "10.0.0.7" and lamp.commands[-1] is True)
    assert lamp.status == "Real lamp: ON (10.0.0.7)"
    lamp.close()


def test_lost_device_is_reported_not_raised():
    lamp = FakeShelly()
    lamp.connect()
    lamp.at = "8.8.8.8"                   # gone from every scanned network
    lamp.set(True)
    wait_for(lambda: "not on the network" in lamp.status)
    lamp.close()                          # no exception even though OFF cannot be sent
    assert "ERROR" in lamp.status


def test_lamp_is_needed_wherever_light_is_an_option():
    assert LIGHT in lamp_options(bci_home.CONFIG)
    assert LIGHT in lamp_options(dict(bci_home.CONFIG, **bci_home.MENU))
    assert LIGHT not in lamp_options(dict(bci_home.CONFIG, **bci_home.RADIO))


def test_main_refuses_to_start_without_the_shelly(capsys, monkeypatch):
    monkeypatch.setattr(ShellyLamp, "find", lambda self: None)
    assert main(["--source", "keyboard"]) == 1
    assert "Shelly lamp not found" in capsys.readouterr().err


def test_main_no_lamp_skips_the_search(capsys, monkeypatch):
    def must_not_connect(self):
        raise AssertionError("--no-lamp must not search for the Shelly")
    monkeypatch.setattr(ShellyLamp, "connect", must_not_connect)
    monkeypatch.setitem(bci_home.CONFIG, "lsl_stream_name", "BCI_CountP_absent_for_test")
    monkeypatch.setitem(bci_home.CONFIG, "lsl_resolve_seconds", 1.0)
    monkeypatch.setitem(bci_home.CONFIG, "threshold", bci_home.CONFIG["threshold"])
    monkeypatch.setitem(bci_home.CONFIG, "K", bci_home.CONFIG["K"])
    assert main(["--source", "lsl", "--no-lamp"]) == 0
    assert "Real lamp: disabled" in capsys.readouterr().out


class RecordingLamp:
    status = "Real lamp: test"

    def __init__(self):
        self.calls = []
        self.closed = False

    def set(self, on):
        self.calls.append(on)

    def close(self):
        self.closed = True


def test_menu_devices_light_switches_real_lamp(window, tmp_path, monkeypatch):
    lamp = RecordingLamp()
    app, source = make_app(window, tmp_path, monkeypatch, lamp=lamp)
    window.update()
    assert app.lamp_label.winfo_ismapped()

    source.path = ("Devices", LIGHT)
    app.target_var.set(f"Devices → {LIGHT}")
    app.start_trial()
    assert lamp.calls == [False]                     # trial start: lamp OFF
    pump(window, lambda: not app.engine.active, timeout=8)
    assert app.engine.results[-1].activated == (LIGHT,)
    assert lamp.calls == [False, True]               # Light chosen: lamp ON, and it stays ON

    source.path = ("Devices", ALERT)                    # another device never touches the lamp
    app.target_var.set(f"Devices → {ALERT}")
    app.start_trial()
    pump(window, lambda: not app.engine.active, timeout=8)
    assert lamp.calls == [False, True, False]        # only the new trial's reset

    source.path = ("Radio", bci_home.RADIO["devices"][0])
    app.target_var.set(f"Radio → {bci_home.RADIO['devices'][0]}")
    app.start_trial()
    pump(window, lambda: not app.engine.active, timeout=8)
    assert lamp.calls == [False, True, False, False]
    app.end_session()
    assert lamp.closed                                # session end: lamp OFF


def test_plain_device_mode_light_switches_real_lamp(window, tmp_path, monkeypatch):
    lamp = RecordingLamp()
    app, source = make_app(window, tmp_path, monkeypatch, lamp=lamp, menu=False)
    window.update()
    source.path = (LIGHT,)
    app.target_var.set(LIGHT)
    app.start_trial()
    pump(window, lambda: not app.engine.active, timeout=8)
    assert app.engine.results[-1].activated == (LIGHT,)
    assert lamp.calls == [False, True]
    app.end_session()
    assert lamp.closed


def test_without_lamp_nothing_changes(window, tmp_path, monkeypatch):
    app, _ = make_app(window, tmp_path, monkeypatch)
    window.update()
    assert app.lamp is None and not app.lamp_label.winfo_ismapped()
    app.end_session()
