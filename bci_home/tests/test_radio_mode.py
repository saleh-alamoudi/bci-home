"""Radio mode: the selection ends the scan; scoring and 'perfect' still make sense."""
import bci_home
from bci_home import ScanEngine

CFG = dict(bci_home.CONFIG, **bci_home.RADIO)
Q, S, N = CFG["devices"]


def run(target, counting_on):
    e = ScanEngine(CFG); t = 0.0
    e.start_trial(target, t)
    while e.active:
        t += 0.1
        e.advance(t)
        if not e.active:
            break
        p = 0.95 if (e.current_device == counting_on and e.phase == "window") else 0.2
        e.receive([(t, p)], t)
    return e


def test_selection_ends_trial_and_later_stations_unscored():
    r = run(S, S).results[-1]
    assert r.activated == (S,) and r.scores == {Q: "correct rejection", S: "hit"}
    assert r.perfect and not r.aborted


def test_none_target_scans_all_three():
    r = run(None, None).results[-1]
    assert r.activated == () and len(r.scores) == 3 and r.perfect


def test_wrong_station_selected_is_false_activation_not_perfect():
    r = run(N, Q).results[-1]
    assert r.activated == (Q,) and r.scores == {Q: "false activation"} and not r.perfect


def test_default_mode_unchanged_continues_after_activation():
    e = ScanEngine(bci_home.CONFIG); t = 0.0
    e.start_trial("TV", t)
    while e.active:
        t += 0.1; e.advance(t)
        if e.active:
            e.receive([(t, 0.95 if e.current_device == "TV" and e.phase == "window" else 0.2)], t)
    assert len(e.results[-1].scores) == 3
