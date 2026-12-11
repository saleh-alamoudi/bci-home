"""Real Tk smoke tests. Skip only if tkinter or a display is unavailable."""
import csv
import time

import pytest

from bci_home import CONFIG, ExperimentApp, KeyboardSource, SessionLogger


class SilentAudio:
    status = "Test audio"

    def __init__(self):
        self.announcements = []

    def announce(self, index, deadline):
        self.announcements.append((index, deadline))

    def cancel(self):
        pass

    def close(self):
        pass


@pytest.fixture
def window():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No graphical display: {exc}")
    yield root
    try:
        root.destroy()
    except tk.TclError:
        pass


def create_app(root, tmp_path, monkeypatch):
    from tkinter import messagebox
    monkeypatch.setattr(messagebox, "showinfo", lambda *a, **k: None)
    # Unexpected GUI exceptions fail the test instead of opening a modal dialog.
    monkeypatch.setattr(messagebox, "showerror", lambda *a, **k: pytest.fail(str(a)))
    config = dict(CONFIG, ready_seconds=0.2, announce_seconds=0.2,
                  window_seconds=0.4, pause_seconds=0.1, tick_ms=5,
                  keyboard_sample_hz=100.0, K=2)
    logger = SessionLogger("GUI_TEST", tmp_path, config)
    source = KeyboardSource(root, config)
    audio = SilentAudio()
    return ExperimentApp(root, "GUI_TEST", source, logger, config, audio=audio)


def pump(root, predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        root.update()
        if time.monotonic() > deadline:
            pytest.fail("GUI did not reach expected state")
        time.sleep(0.002)


def test_tk_rest_trial_and_session_close(window, tmp_path, monkeypatch):
    app = create_app(window, tmp_path, monkeypatch)
    window.update()  # Let initial font loading/layout finish before timing a trial.
    app.target_var.set("None")
    app.start_trial()
    pump(window, lambda: not app.engine.active)
    assert app.engine.results[-1].perfect
    assert len(app.audio.announcements) == 3
    assert "PERFECT" in app.result_label.cget("text")
    assert app.start_button.cget("state") == "normal"
    app.end_session()
    assert app.logger.closed
    assert app._summary_shown


def test_tk_space_activation_green_tile_and_abort_excluded(window, tmp_path, monkeypatch):
    app = create_app(window, tmp_path, monkeypatch)
    window.update()
    window.focus_force()
    app.target_var.set("Air conditioner")
    app.start_trial()
    window.event_generate("<KeyPress-space>")
    pump(window, lambda: "Air conditioner" in app.engine.on)
    assert app.tiles[0].state[0] is True
    assert app.tiles[0].canvas.cget("bg") == CONFIG["colors"]["on"]
    window.event_generate("<KeyRelease-space>")
    app.stop_trial()
    assert app.engine.results[-1].aborted
    assert app.engine.summary()[0]["hits"] == 0
    app.end_session()
    with app.logger.event_path.open(encoding="utf-8-sig", newline="") as handle:
        events = list(csv.DictReader(handle))
    assert any(row["event"] == "activated" for row in events)
    assert events[-1]["event"] == "trial_aborted"


def test_tk_closing_active_trial_aborts_and_closes_logs(window, tmp_path, monkeypatch):
    app = create_app(window, tmp_path, monkeypatch)
    app.start_trial()
    app.end_session()
    assert app.engine.results[-1].aborted
    assert not app.source.running
    assert app.logger.closed
    assert app.engine.summary()[0]["completed trials"] == 0
    assert app.focus_after_id is None
    assert app.source._focus_after_id is None


def test_target_dropdown_focus_does_not_crash_session(window, tmp_path, monkeypatch):
    app = create_app(window, tmp_path, monkeypatch)
    try:
        window.update()
        window.focus_force()
        window.tk.call('ttk::combobox::Post', str(app.target_box))
        popup = window.tk.call('ttk::combobox::PopdownWindow', str(app.target_box))
        window.tk.call('focus', '-force', str(popup) + '.f.l')
        window.update_idletasks()
        app._render(time.monotonic())
        assert not app.closed
    finally:
        if not app.closed:
            window.tk.call('ttk::combobox::Unpost', str(app.target_box))
            app.end_session()


def test_invalid_sample_at_final_deadline_aborts_through_gui(window, tmp_path, monkeypatch):
    from tkinter import messagebox
    errors = []
    app = create_app(window, tmp_path, monkeypatch)
    monkeypatch.setattr(messagebox, 'showerror', lambda *a, **k: errors.append(a))
    window.update()
    app.start_trial()
    pump(window, lambda: app.engine.phase == 'window' and app.engine.current_device == 'Light')
    app.source.poll = lambda: [(0, float('nan'))]
    app.engine.deadline = time.monotonic()
    pump(window, lambda: app.closed)
    assert errors
    assert app.closed and app.logger.closed
    assert app.engine.results[-1].aborted
    assert app.engine.summary()[0]['completed trials'] == 0


def test_shutdown_closes_files_even_when_summary_cannot_be_replaced(window, tmp_path, monkeypatch):
    from tkinter import messagebox
    errors = []
    app = create_app(window, tmp_path, monkeypatch)
    monkeypatch.setattr(messagebox, 'showerror', lambda *a, **k: errors.append(a))
    app.start_trial()

    def fail(_rows):
        raise PermissionError('Summary file locked by another application')

    monkeypatch.setattr(app.logger, 'write_summary', fail)
    app.end_session()
    assert errors and 'locked' in str(errors)
    assert app.logger.closed and all(handle.closed for handle in app.logger._files)
    assert not app.source.running
    assert app.engine.results[-1].aborted


def test_pending_focus_check_is_cancelled_on_close(window, tmp_path, monkeypatch):
    app = create_app(window, tmp_path, monkeypatch)
    app.source._focus_out()
    assert app.source._focus_after_id is not None
    app.end_session()
    assert app.source._focus_after_id is None
