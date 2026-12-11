"""Telegram alert on the Alert option (Saleh, 2026-11-19; replaces the planned SMS).

The Telegram API is faked: FakeTelegram answers like the Bot API, so these tests never
send a real message and never need a token.
"""
import json
import threading

import pytest

import bci_home
from bci_home import AlertNotConfigured, TelegramAlert, main, telegram_setup
from test_gui import pump, window  # noqa: F401  (window is a fixture)
from test_menu_gui import make_app

ALERT = bci_home.CONFIG["alert_device"]
LIGHT = bci_home.CONFIG["lamp_device"]
TOKEN = "123456:SECRET-test-token"


class FakeTelegram(TelegramAlert):
    def __init__(self, fail=None, **kw):
        super().__init__(TOKEN, "42", "help", timeout=1.0, **kw)
        self.fail = fail
        self.calls = []
        self._calls_lock = threading.Lock()

    def _post(self, method, params):
        with self._calls_lock:
            self.calls.append((method, dict(params)))
        if self.fail:
            raise RuntimeError(self._clean(self.fail))
        if method == "getMe":
            return {"username": "bci_home_test_bot"}
        if method == "getUpdates":
            return [{"message": {"chat": {"id": 777, "first_name": "Caregiver"}}}]
        return {"message_id": 1}


def test_alert_belongs_to_the_menu_devices():
    assert ALERT in bci_home.MENU["menu"]["Devices"]
    assert ALERT != LIGHT


def test_missing_secret_refuses_with_instructions(tmp_path):
    with pytest.raises(AlertNotConfigured, match="--no-alert"):
        TelegramAlert.from_file(tmp_path / "telegram_secret.json", "help")
    (tmp_path / "telegram_secret.json").write_text(json.dumps({"token": TOKEN, "chat_id": ""}))
    with pytest.raises(AlertNotConfigured, match="--telegram-setup"):
        TelegramAlert.from_file(tmp_path / "telegram_secret.json", "help")


def test_send_posts_to_the_chat_logs_and_never_blocks(tmp_path):
    log = tmp_path / "alerts.csv"
    alert = FakeTelegram(log_path=log)
    assert alert.check() == "bci_home_test_bot"
    alert.send()
    alert.close()
    method, params = alert.calls[-1]
    assert method == "sendMessage" and params["chat_id"] == "42"
    assert params["text"].startswith("help\n")              # text, then the time on a new line
    assert alert.results[-1][0] is True
    assert alert.status.startswith("Telegram alert: sent (")
    rows = log.read_text(encoding="utf-8-sig").splitlines()
    assert rows[0] == "wall time,ok,seconds to confirmation,error" and rows[1].split(",")[1] == "True"


def test_failure_is_reported_without_the_token(tmp_path):
    alert = FakeTelegram(fail=f"Unauthorized for bot{TOKEN}", log_path=tmp_path / "alerts.csv")
    alert.send()
    alert.close()
    assert alert.results[-1][0] is False
    assert alert.status.startswith("Telegram alert ERROR")
    assert TOKEN not in alert.status
    assert TOKEN not in (tmp_path / "alerts.csv").read_text(encoding="utf-8-sig")


def test_setup_stores_the_chat_id(tmp_path, monkeypatch, capsys):
    secret = tmp_path / "telegram_secret.json"
    secret.write_text(json.dumps({"token": TOKEN, "chat_id": ""}))
    monkeypatch.setattr(TelegramAlert, "_post", FakeTelegram._post)
    monkeypatch.setattr(TelegramAlert, "fail", None, raising=False)
    monkeypatch.setattr(TelegramAlert, "calls", [], raising=False)
    monkeypatch.setattr(TelegramAlert, "_calls_lock", threading.Lock(), raising=False)
    assert telegram_setup(secret) == 0
    assert json.loads(secret.read_text())["chat_id"] == "777"
    out = capsys.readouterr().out
    assert "Caregiver" in out and TOKEN not in out


def isolated_config(monkeypatch):
    """main() edits the module CONFIG (menu, headset rule); give it a private copy."""
    config = dict(bci_home.CONFIG)
    monkeypatch.setattr(bci_home, "CONFIG", config)
    return config


def test_main_menu_refuses_without_the_alert_setup(capsys, monkeypatch, tmp_path):
    config = isolated_config(monkeypatch)
    config["telegram_secret_file"] = str(tmp_path / "absent.json")
    assert main(["--menu", "--source", "keyboard", "--no-lamp"]) == 1
    assert "Telegram alert is not set up" in capsys.readouterr().err


def test_main_no_alert_skips_telegram(capsys, monkeypatch):
    def must_not_read(*_a, **_k):
        raise AssertionError("--no-alert must not read the Telegram secret")
    monkeypatch.setattr(TelegramAlert, "from_file", must_not_read)
    config = isolated_config(monkeypatch)
    config["lsl_stream_name"] = "BCI_CountP_absent_for_test"
    config["lsl_resolve_seconds"] = 1.0
    assert main(["--menu", "--source", "lsl", "--no-lamp", "--no-alert"]) == 0
    assert "Telegram alert: disabled" in capsys.readouterr().out


class RecordingAlert:
    status = "Telegram alert: test"

    def __init__(self):
        self.sent = 0
        self.closed = False

    def send(self, text=None):
        self.sent += 1

    def close(self, timeout=5.0):
        self.closed = True


def test_menu_alert_sends_once_and_light_does_not(window, tmp_path, monkeypatch):
    alert = RecordingAlert()
    app, source = make_app(window, tmp_path, monkeypatch, alert=alert)
    window.update()
    assert app.lamp_label.winfo_ismapped()

    source.path = ("Devices", LIGHT)
    app.target_var.set(f"Devices → {LIGHT}")
    app.start_trial()
    pump(window, lambda: not app.engine.active, timeout=8)
    assert alert.sent == 0                              # the lamp never sends an alert

    source.path = ("Devices", ALERT)
    app.target_var.set(f"Devices → {ALERT}")
    app.start_trial()
    pump(window, lambda: not app.engine.active, timeout=8)
    assert app.engine.results[-1].activated[-1] == ALERT
    assert alert.sent == 1                              # chosen once: one message, no confirmation
    app.end_session()
    assert alert.closed
