"""Two-level menu mode (--menu): Radio / Devices, then the three options of the chosen group."""
import pytest

import bci_home
from bci_home import MenuScanEngine

CFG = dict(bci_home.CONFIG, **bci_home.MENU)
Q, S, N = bci_home.RADIO["devices"]
# Final Devices group (2026-11-17): Light, Alert, Extra.
D1, D2, D3 = bci_home.MENU["menu"]["Devices"]


def run(target, choose, max_seconds=300):
    """choose(level, option) -> True while the simulated user counts in that window."""
    e = MenuScanEngine(CFG)
    t = 0.0
    e.start_trial(target, t)
    while e.active and t < max_seconds:
        t += 0.1
        e.advance(t)
        if not e.active:
            break
        counting = e.phase == "window" and choose(e.level, e.current_device)
        e.receive([(t, 0.95 if counting else 0.2)], t)
    assert not e.active, "trial did not finish"
    return e


def test_radio_station_path_is_perfect_and_ends_on_selection():
    e = run(S, lambda level, o: o in ("Radio", S))
    r = e.results[-1]
    assert r.activated == (S,)
    assert r.scores == {"Radio": "hit", f"Radio / {Q}": "correct rejection", f"Radio / {S}": "hit"}
    assert r.perfect and not r.aborted
    events = [ev.event for ev in e.drain_events()]
    assert "menu_enter" in events and "menu_back" not in events


def test_device_path_goes_through_devices_group():
    r = run(D2, lambda level, o: o in ("Devices", D2)).results[-1]
    assert r.activated == (D2,)
    assert r.scores == {"Radio": "correct rejection", "Devices": "hit",
                        f"Devices / {D1}": "correct rejection", f"Devices / {D2}": "hit"}
    assert r.perfect


def test_no_target_no_choice_ends_after_main_menu():
    r = run(None, lambda level, o: False).results[-1]
    assert r.activated == ()
    assert r.scores == {"Radio": "correct rejection", "Devices": "correct rejection"}
    assert r.perfect


def test_missed_group_ends_trial_not_perfect():
    r = run(D3, lambda level, o: False).results[-1]
    assert r.scores == {"Radio": "correct rejection", "Devices": "miss"}
    assert r.activated == () and not r.perfect


def test_empty_submenu_returns_to_main_menu():
    # Wrong group opened first; the user rests through it, is returned to the main
    # menu, and then takes the right path.
    entered = [False]

    def choose(level, o):
        if level == "Radio":
            entered[0] = True
        if level == "main" and o == "Radio":
            return not entered[0]
        return o in ("Devices", D2)

    e = run(D2, choose)
    r = e.results[-1]
    assert r.activated == (D2,)
    assert r.scores["Radio"] == "false activation"
    assert r.scores[f"Radio / {Q}"] == r.scores[f"Radio / {S}"] == r.scores[f"Radio / {N}"] == "correct rejection"
    assert r.scores["Radio (2)"] == "correct rejection"
    assert r.scores["Devices"] == "hit" and r.scores[f"Devices / {D2}"] == "hit"
    assert not r.perfect
    assert "menu_back" in [ev.event for ev in e.drain_events()]


def test_group_is_not_switched_on_and_pause_shows_group():
    e = MenuScanEngine(CFG)
    t = 0.0
    e.start_trial(Q, t)
    while not (e.phase == "window" and e.current_device == "Radio"):
        t += 0.1; e.advance(t)
    for _ in range(CFG["K"]):
        t += 0.1; e.receive([(t, 0.95)], t)
    assert e.phase == "pause" and e.level == "main" and e.current_device == "Radio"
    assert "Radio" not in e.on
    t += CFG["pause_seconds"]; e.advance(t)
    assert e.level == "Radio" and e.phase == "announce" and e.current_device == Q


def test_abort_inside_submenu_is_excluded_and_resets_next_trial():
    e = MenuScanEngine(CFG)
    t = 0.0
    e.start_trial(N, t)
    while not (e.level == "Radio" and e.phase == "window"):
        t += 0.1; e.advance(t)
        if e.phase == "window" and e.current_device == "Radio":
            e.receive([(t, 0.95)] * CFG["K"], t)
    e.abort(t + 0.1)
    r = e.results[-1]
    assert r.aborted and not r.perfect
    assert e.summary()[0]["completed trials"] == 0
    e.start_trial(None, t + 1)
    assert e.level == "main"


def test_invalid_target_and_bad_menu_rejected():
    with pytest.raises(ValueError):
        MenuScanEngine(CFG).start_trial("Radio", 0.0)      # a group is not a target
    bad = dict(CFG, menu={"main": ["Radio", "Devices"], "Radio": ["TV"], "Devices": ["TV"]})
    with pytest.raises(ValueError):
        MenuScanEngine(bad)


def test_summary_rows_cover_every_option():
    e = run(Q, lambda level, o: o in ("Radio", Q))
    targets = [row["target"] for row in e.summary()[1:]]
    assert targets == [Q, S, N, D1, D2, D3, "None"]
    assert e.summary()[0]["perfect trials"] == 1


def test_other_modes_unaffected():
    from bci_home import ScanEngine
    e = ScanEngine(bci_home.CONFIG)
    assert not hasattr(e, "level") and e.result_class is bci_home.TrialResult


def test_menu_events_name_the_group_for_the_log():
    entered = [False]

    def choose(level, o):
        if level == "Radio":
            entered[0] = True
        return o == "Radio" and not entered[0]

    e = run(None, choose)
    menu_events = [(ev.event, ev.device) for ev in e.drain_events() if ev.event.startswith("menu_")]
    assert menu_events == [("menu_enter", "Radio"), ("menu_back", "Radio")]


def test_final_devices_menu_is_light_alert_extra():
    """The menu shown to the judges matches the report: Light (real lamp), Alert, Extra."""
    assert bci_home.MENU["menu"]["Devices"] == [bci_home.CONFIG["lamp_device"], "Alert", "Extra"]
    assert bci_home.MENU["menu_icons"]["Alert"] == "alert"
    assert bci_home.MENU["menu_icons"]["Extra"] == "extra"
    assert "Air conditioner" not in bci_home.lamp_options(CFG) and "TV" not in bci_home.lamp_options(CFG)
