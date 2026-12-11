import bci_home
"""Deterministic tests. No tkinter window, sleep, wall clock, or EEG needed."""
import csv
import itertools
import math
import random
from types import SimpleNamespace

import pytest

from bci_home import (CONFIG, EVENT_FIELDS, SAMPLE_FIELDS, SUMMARY_FIELDS,
                      KeyboardSource, LSLSource, ScanEngine, SessionLogger,
                      SignalSource, SourceNotConnected, main, poll_source,
                      voice_is_arabic)


class SimulatedClock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


class SimulatedSource(SignalSource):
    def __init__(self):
        self.pending = []
        self.running = False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def poll(self):
        samples, self.pending = self.pending, []
        return samples if self.running else []


K = CONFIG["K"]


def high(n=None, source_time=-123456.0):
    n = K if n is None else n
    return [(source_time + i, 0.85) for i in range(n)]


def engine_at_window(target="Air conditioner", config=None):
    engine = ScanEngine(config)
    engine.start_trial(target, 0)
    engine.advance(engine.config["ready_seconds"] + engine.config["announce_seconds"])
    assert engine.phase == "window"
    return engine


def run_trial(engine, target, active_devices, start=0.0):
    engine.start_trial(target, start)
    while engine.active:
        engine.advance(engine.deadline)
        if engine.phase == "window" and engine.current_device in active_devices:
            engine.receive(high(engine.config["K"]), engine.deadline - engine.config["window_seconds"])
    return engine.results[-1]


def test_activation_exactly_at_k():
    engine = engine_at_window()
    for i in range(K - 1):
        engine.receive(high(1), 5 + i * 0.5)
        assert engine.on == set()
    engine.receive(high(1), 5 + K * 0.5)
    assert engine.count == K
    assert engine.on == {"Air conditioner"}
    assert engine.phase == "pause"
    assert engine.scores == {"Air conditioner": "hit"}


def test_k_minus_one_times_out_without_activation():
    engine = engine_at_window()
    engine.receive(high(K - 1), 6)
    engine.advance(15)
    assert engine.on == set()
    assert engine.scores["Air conditioner"] == "miss"


def test_nonconsecutive_samples_and_strict_threshold():
    engine = engine_at_window()
    for i in range(K - 1):
        engine.receive([(0, 0.9), (0, 0.1), (0, 0.5)], 5 + i)
    assert engine.count == K - 1
    assert not engine.on
    engine.receive([(0, math.nextafter(0.5, 1.0))], 12)
    assert engine.count == K
    assert "Air conditioner" in engine.on


def test_count_resets_between_windows():
    engine = engine_at_window()
    engine.receive(high(K - 1), 6)
    engine.advance(17)
    assert engine.current_device == "TV"
    assert engine.phase == "window"
    assert engine.count == 0
    engine.receive(high(1), 18)
    assert engine.count == 1
    assert not engine.on


def test_reset_after_activation_too():
    engine = engine_at_window()
    engine.receive(high(), 5)
    engine.advance(9)
    assert (engine.current_device, engine.phase, engine.count) == ("TV", "window", 0)


def test_timeout_moves_directly_to_next_announcement():
    engine = engine_at_window()
    engine.advance(15)
    assert (engine.phase, engine.current_device, engine.deadline) == ("announce", "TV", 17)
    engine.advance(17)
    assert engine.phase == "window"


@pytest.mark.parametrize("received_at,expected_phase", [(1, "ready"), (3, "announce"), (4.99, "announce")])
def test_ready_and_announcement_samples_ignored(received_at, expected_phase):
    engine = ScanEngine()
    engine.start_trial(None, 0)
    context = engine.receive(high(50), received_at)
    assert context.phase == expected_phase
    assert not engine.on
    assert engine.count == 0


def test_pause_samples_ignored():
    engine = engine_at_window()
    engine.receive(high(), 5)
    context = engine.receive(high(50), 6)
    assert context.phase == "pause"
    assert engine.count == K
    engine.advance(9)
    assert engine.count == 0


def test_no_loop_after_light_timeout():
    engine = ScanEngine()
    engine.start_trial(None, 0)
    engine.advance(39)
    assert not engine.active
    assert engine.current_device == "Light"
    assert len(engine.results) == 1
    assert engine.results[0].perfect
    events = engine.drain_events()
    assert [e.device for e in events if e.event == "announce"] == CONFIG["devices"]
    assert [e.at for e in events if e.event == "window_start"] == [5, 17, 29]
    assert events[-1].event == "trial_end"
    engine.receive(high(100), 1000)
    assert not engine.drain_events()
    assert len(engine.results) == 1


def test_light_activation_finishes_after_its_pause():
    engine = engine_at_window("Light")
    engine.advance(29)
    engine.receive(high(), 30)
    assert engine.active and engine.phase == "pause"
    engine.advance(31.999)
    assert engine.active
    engine.advance(32)
    assert not engine.active
    assert engine.results[0].perfect


def test_at_most_one_activation_per_device_even_in_large_batch():
    engine = engine_at_window()
    context = engine.receive(high(1000), 5)
    assert context.phase == "window"
    assert engine.count == K
    engine.receive(high(1000), 5)
    engine.receive(high(1000), 6)
    events = engine.drain_events()
    assert len([e for e in events if e.event == "activated"]) == 1


def test_exact_deadline_excludes_old_window():
    engine = engine_at_window()
    engine.receive(high(K - 1), 14.9)
    context = engine.receive(high(1, source_time=14.99), 15)
    assert context.phase == "announce"
    assert context.device == "TV"
    assert not engine.on
    assert engine.scores["Air conditioner"] == "miss"


def test_exact_window_start_includes_new_sample():
    engine = ScanEngine()
    engine.start_trial(None, 0)
    engine.receive(high(), 5)
    assert engine.on == {"Air conditioner"}


def test_very_late_tick_preserves_scheduled_deadlines():
    engine = ScanEngine()
    engine.start_trial(None, 100)
    engine.advance(117.7)
    assert (engine.phase, engine.current_device, engine.deadline) == ("window", "TV", 127)
    events = engine.drain_events()
    assert [e.at for e in events if e.event == "announce"] == [103, 115]
    assert [e.at for e in events if e.event == "window_start"] == [105, 117]


@pytest.mark.parametrize("source_time", [-1e10, 1e10, 0])
def test_foreign_source_clock_does_not_change_phase(source_time):
    engine = engine_at_window()
    engine.receive(high(source_time=source_time), 6)
    assert engine.on == {"Air conditioner"}


@pytest.mark.parametrize("hz", [0.5, 1, 2, 7, 50, 250])
def test_sample_rate_independent_engine(hz):
    engine = engine_at_window()
    for i in range(1, K + 1):
        received = 5 + i / hz
        engine.receive(high(1), received)
    assert ("Air conditioner" in engine.on) == (K / hz < 10)


@pytest.mark.parametrize("target", [*CONFIG["devices"], None])
@pytest.mark.parametrize("mask", list(itertools.product([False, True], repeat=3)))
def test_all_target_types_and_activation_combinations(target, mask):
    engine = ScanEngine()
    active = {device for device, flag in zip(CONFIG["devices"], mask) if flag}
    result = run_trial(engine, target, active)
    expected = {}
    for device in CONFIG["devices"]:
        if device == target:
            expected[device] = "hit" if device in active else "miss"
        else:
            expected[device] = "false activation" if device in active else "correct rejection"
    assert result.scores == expected
    assert result.perfect == (active == ({target} if target is not None else set()))
    overall = engine.summary()[0]
    assert sum(overall[key] for key in ("hits", "misses", "correct rejections", "false activations")) == 3
    assert overall["completed trials"] == 1
    assert overall["perfect trials"] == int(result.perfect)


def test_aborted_trial_excluded_even_after_scored_window():
    engine = engine_at_window()
    engine.receive(high(), 6)
    engine.abort(6.5)
    assert engine.results[0].scores == {"Air conditioner": "hit"}
    assert engine.results[0].aborted
    assert not engine.results[0].perfect
    assert all(row["completed trials"] == 0 and row["hits"] == 0 for row in engine.summary())
    assert engine.drain_events()[-1].event == "trial_aborted"
    run_trial(engine, None, set(), start=10)
    assert engine.summary()[0]["completed trials"] == 1
    assert engine.summary()[0]["correct rejections"] == 3
    assert engine.trial == 2


def test_summary_per_target_and_none():
    engine = ScanEngine()
    for index, target in enumerate([*CONFIG["devices"], None]):
        run_trial(engine, target, {target} if target else set(), start=index * 100)
    rows = engine.summary()
    assert rows[0] == dict(zip(SUMMARY_FIELDS, ("overall", "All", 3, 0, 9, 0, 4, 4)))
    assert all(row["completed trials"] == row["perfect trials"] == 1 for row in rows[1:])
    assert rows[-1]["hits"] == 0 and rows[-1]["correct rejections"] == 3


def test_devices_reset_only_on_new_trial():
    engine = ScanEngine()
    run_trial(engine, "Light", set(CONFIG["devices"]))
    assert engine.on == set(CONFIG["devices"])
    engine.start_trial(None, 100)
    assert not engine.on and not engine.scores and engine.count == 0


def test_bad_time_and_invalid_sample_rejected_without_partial_activation():
    engine = engine_at_window()
    with pytest.raises(ValueError):
        engine.receive(high() + [(0, float("nan"))], 6)
    assert not engine.on and engine.count == 0
    with pytest.raises(ValueError):
        engine.advance(5)


def test_poll_timestamps_on_return_and_logs_every_batch_member(tmp_path):
    clock = SimulatedClock(14.99)
    source = SimulatedSource()
    source.start()
    source.pending = high(20, source_time=7)
    engine = engine_at_window()
    logger = SessionLogger("TEST", tmp_path)
    original_poll = source.poll

    def delayed_poll():
        clock.now = 15.0  # Return crosses the deadline.
        return original_poll()

    source.poll = delayed_poll
    try:
        received, latest = poll_source(source, engine, logger, clock, lambda: "WALL")
        logger.flush()
        with logger.sample_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert received == 15 and latest == 0.85
        assert len(rows) == 20
        assert {row["phase"] for row in rows} == {"announce"}
        assert {row["current device"] for row in rows} == {"TV"}
        assert {row["receive time (monotonic)"] for row in rows} == {"15.0"}
        assert not engine.on
        assert rows[0]["source timestamp"] == "7"
    finally:
        logger.close()


def test_logs_for_idle_ignored_pause_and_triggering_batch(tmp_path):
    clock, source, engine = SimulatedClock(), SimulatedSource(), ScanEngine()
    source.start()
    logger = SessionLogger("S01", tmp_path)
    try:
        for timestamp in (0, 1, 3, 5, 6):
            clock.now = timestamp
            if timestamp == 1:
                engine.start_trial("Air conditioner", 1)
            source.pending = high(10)
            poll_source(source, engine, logger, clock, lambda: "WALL")
        # At t=6, the window just opened and 10 samples share its context.
        clock.now = 7
        source.pending = high(3)
        poll_source(source, engine, logger, clock, lambda: "WALL")
        for event in engine.drain_events():
            logger.write_event(event)
        engine.abort(7)
        for event in engine.drain_events():
            logger.write_event(event)
        logger.write_summary(engine.summary())
    finally:
        logger.close()
    with logger.sample_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 53
    assert list(rows[0]) == list(SAMPLE_FIELDS)
    assert rows[0]["phase"] == rows[0]["trial"] == ""
    assert rows[10]["phase"] == "ready"
    assert rows[30]["phase"] == "announce"
    assert all(row["phase"] == "window" for row in rows[40:50])
    assert all(row["phase"] == "pause" for row in rows[50:])
    with logger.event_path.open(encoding="utf-8-sig", newline="") as handle:
        events = list(csv.DictReader(handle))
    assert list(events[0]) == list(EVENT_FIELDS)
    assert events[-1]["event"] == "trial_aborted"
    with logger.summary_path.open(encoding="utf-8-sig", newline="") as handle:
        summary = list(csv.DictReader(handle))
    assert len(summary) == 5
    assert all(row["completed trials"] == "0" for row in summary)
    assert all(handle.closed for handle in logger._files)


def test_keyboard_sample_rate_noise_and_start_stop():
    clock = SimulatedClock()
    source = KeyboardSource(clock=clock, rng=random.Random(0))
    assert source.poll() == []
    source.start()
    assert source.poll() == []
    clock.now = 0.5
    assert 0.11 <= source.poll()[0][1] <= 0.19
    assert source.poll() == []
    source.key_press()
    clock.now = 1
    assert 0.81 <= source.poll()[0][1] <= 0.89
    source.stop()
    clock.now = 2
    assert source.poll() == []


def test_keyboard_repeat_and_real_release_debounce():
    clock = SimulatedClock()
    source = KeyboardSource(clock=clock, rng=random.Random(0))
    source.start()
    source.key_press()
    clock.now = 0.49
    source.key_release()
    clock.now = 0.495
    source.key_press()  # Repeat press cancels the pending synthetic release.
    clock.now = 0.5
    assert source.poll()[0][1] > 0.5
    clock.now = 0.8
    source.key_release()
    clock.now = 1
    assert source.poll()[0][1] < 0.5
    source.key_press()
    source.clear_keys()  # Focus loss is immediate, with no stuck SPACE state.
    clock.now = 1.5
    assert source.poll()[0][1] < 0.5


def test_keyboard_does_not_require_repeat_press_to_remain_held():
    clock = SimulatedClock()
    source = KeyboardSource(clock=clock)
    source.start()
    source.key_press()
    clock.now = 0.5  # Initial OS repeat delay can exceed the release grace.
    assert source.poll()[0][1] > 0.5


def test_keyboard_skips_stalled_ticks_instead_of_fabricating_history():
    clock = SimulatedClock()
    source = KeyboardSource(clock=clock)
    source.start()
    clock.now = 10.1
    assert len(source.poll()) == 1
    assert source.next_sample == 10.5
    assert source.poll() == []


@pytest.mark.parametrize("language", ["ar", "ar-SA", b"\x05ar-EG", "0401", "0x0c01", "Arabic"])
def test_arabic_voice_detection(language):
    assert voice_is_arabic(SimpleNamespace(languages=[language], id=""))


def test_english_voice_is_not_selected():
    assert not voice_is_arabic(SimpleNamespace(languages=["en-US"], id="TTS_EN-US"))


def test_lsl_missing_stream_clean_exit(capsys, monkeypatch):
    # The stub was replaced by a real reader; with no stream it must still exit cleanly.
    monkeypatch.setitem(bci_home.CONFIG, "lsl_stream_name", "BCI_CountP_absent_for_test")
    monkeypatch.setitem(bci_home.CONFIG, "lsl_resolve_seconds", 1.0)
    monkeypatch.setitem(bci_home.CONFIG, "threshold", bci_home.CONFIG["threshold"])
    monkeypatch.setitem(bci_home.CONFIG, "K", bci_home.CONFIG["K"])
    assert main(["--source", "lsl", "--no-lamp"]) == 0
    assert "not found" in capsys.readouterr().out


@pytest.mark.parametrize("code", ["../S01", "", "a/b", "=SUM(A1)", "name with spaces"])
def test_invalid_participant_code_rejected(code, tmp_path):
    with pytest.raises(ValueError):
        SessionLogger(code, tmp_path)
