"""Audio fallback tests use fake Windows modules; no speakers are required."""
import sys
import threading
import time
from types import SimpleNamespace

import pytest

import bci_home
from bci_home import AudioAnnouncer, CONFIG


def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            pytest.fail("Audio worker did not reach expected state")
        time.sleep(0.005)


class FakeEngine:
    def __init__(self, calls, voices, fail_speech=False, stays_busy=False):
        self.calls = calls
        self.voices = voices
        self.fail_speech = fail_speech
        self.stays_busy = stays_busy
        self.busy = True
        self.callbacks = {}

    def connect(self, topic, callback):
        self.callbacks[topic] = callback
        return topic

    def getProperty(self, key):
        assert key == "voices"
        return self.voices

    def setProperty(self, key, value):
        self.calls.append((key, value))

    def say(self, text):
        self.calls.append(("say", text, threading.get_ident()))
        if self.fail_speech:
            raise RuntimeError("Fake speech failure")
        self.busy = True

    def startLoop(self, use_driver):
        assert use_driver is False

    def isBusy(self):
        return self.busy

    def iterate(self):
        self.busy = self.stays_busy

    def endLoop(self):
        self.calls.append(("endLoop",))

    def stop(self):
        self.busy = False
        self.calls.append(("stop",))


def setup_windows(monkeypatch, voices=(), fail_speech=False, fail_wav=False,
                  fail_beep=False, stays_busy=False):
    calls = []
    engine = FakeEngine(calls, voices, fail_speech, stays_busy)

    def play(path, flags):
        calls.append(("play", path, flags, threading.get_ident()))
        if path is not None and fail_wav:
            raise RuntimeError("Fake invalid WAV")

    def beep(hz, milliseconds):
        calls.append(("beep", hz, milliseconds, threading.get_ident()))
        if fail_beep:
            raise RuntimeError("Fake sound device failure")

    monkeypatch.setattr(bci_home.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "pyttsx3", SimpleNamespace(init=lambda _driver: engine))
    monkeypatch.setitem(sys.modules, "pythoncom", SimpleNamespace(
        CoInitialize=lambda: calls.append(("com_init", threading.get_ident())),
        CoUninitialize=lambda: calls.append(("com_stop", threading.get_ident()))))
    monkeypatch.setitem(sys.modules, "winsound", SimpleNamespace(
        PlaySound=play, Beep=beep, SND_FILENAME=1, SND_ASYNC=2, SND_NODEFAULT=4))
    return calls


def finish(audio):
    audio.close()
    audio._thread.join(timeout=2)
    assert not audio._thread.is_alive()


def test_arabic_voice_first_and_audio_not_on_gui_thread(monkeypatch, tmp_path):
    calls = setup_windows(monkeypatch, voices=[SimpleNamespace(languages=["ar-SA"], id="ArabicVoice")])
    audio = AudioAnnouncer(tmp_path)
    try:
        audio.announce(0, time.monotonic() + 5)
        wait_until(lambda: any(c[0] == "endLoop" for c in calls))
        speech = next(c for c in calls if c[0] == "say")
        assert speech[1] == "مكيف"
        assert speech[2] != threading.get_ident()
        assert not any(c[0] == "beep" or (c[0] == "play" and c[1] is not None) for c in calls)
    finally:
        finish(audio)


@pytest.mark.parametrize("voice_fails", [False, True])
def test_wav_after_no_arabic_voice_or_speech_error(monkeypatch, tmp_path, voice_fails):
    voices = [SimpleNamespace(languages=["ar-SA"], id="ArabicVoice")] if voice_fails else []
    calls = setup_windows(monkeypatch, voices=voices, fail_speech=voice_fails)
    (tmp_path / "sounds").mkdir()
    (tmp_path / "sounds" / "tv.wav").write_bytes(b"test placeholder; mocked playback")
    audio = AudioAnnouncer(tmp_path)
    try:
        audio.announce(1, time.monotonic() + 5)
        wait_until(lambda: any(c[0] == "play" and c[1] is not None for c in calls))
        assert any(c[0] == "play" and str(c[1]).endswith("tv.wav") for c in calls)
        assert not any(c[0] == "beep" for c in calls)
    finally:
        finish(audio)


@pytest.mark.parametrize("broken_wav", [False, True])
def test_beep_fallback(monkeypatch, tmp_path, broken_wav):
    calls = setup_windows(monkeypatch, fail_wav=broken_wav)
    if broken_wav:
        (tmp_path / "sounds").mkdir()
        (tmp_path / "sounds" / "light.wav").write_bytes(b"invalid")
    audio = AudioAnnouncer(tmp_path)
    try:
        audio.announce(2, time.monotonic() + 5)
        wait_until(lambda: any(c[0] == "beep" for c in calls))
        assert next(c for c in calls if c[0] == "beep")[1:3] == (CONFIG["beep_hz"], CONFIG["beep_ms"])
    finally:
        finish(audio)


def test_missing_pyttsx3_still_beeps(monkeypatch, tmp_path):
    calls = setup_windows(monkeypatch)
    monkeypatch.setitem(sys.modules, "pyttsx3", None)
    audio = AudioAnnouncer(tmp_path)
    try:
        audio.announce(0, time.monotonic() + 5)
        wait_until(lambda: any(c[0] == "beep" for c in calls))
    finally:
        finish(audio)


def test_sound_device_errors_do_not_kill_worker(monkeypatch, tmp_path):
    setup_windows(monkeypatch, fail_beep=True)
    audio = AudioAnnouncer(tmp_path)
    try:
        audio.announce(0, time.monotonic() + 5)
        wait_until(lambda: audio.status.startswith("Audio unavailable"))
        assert audio._thread.is_alive()
    finally:
        finish(audio)


def test_expired_announcement_is_not_played(monkeypatch, tmp_path):
    calls = setup_windows(monkeypatch)
    audio = AudioAnnouncer(tmp_path)
    try:
        audio.announce(0, time.monotonic() - 1)
        wait_until(lambda: any(c[0] == "play" for c in calls))
        assert not any(c[0] in ("say", "beep") for c in calls)
    finally:
        finish(audio)


def test_long_speech_can_be_cancelled_without_blocking_caller(monkeypatch, tmp_path):
    calls = setup_windows(monkeypatch, voices=[SimpleNamespace(languages=["ar"], id="ar")], stays_busy=True)
    audio = AudioAnnouncer(tmp_path)
    try:
        audio.announce(0, time.monotonic() + 5)
        wait_until(lambda: any(c[0] == "say" for c in calls))
        audio.cancel()
        wait_until(lambda: any(c[0] == "endLoop" for c in calls))
        assert any(c[0] == "stop" for c in calls)
    finally:
        finish(audio)


def test_callback_reported_speech_failure_uses_beep(monkeypatch, tmp_path):
    calls = setup_windows(monkeypatch, voices=[SimpleNamespace(languages=['ar'], id='ar')])
    engine = sys.modules['pyttsx3'].init('sapi5')

    def report_error():
        callback = engine.callbacks.get('error')
        if callback:
            callback(name=None, exception=RuntimeError('Asynchronous driver failure'))
        engine.busy = False

    engine.iterate = report_error
    audio = AudioAnnouncer(tmp_path)
    try:
        audio.announce(0, time.monotonic() + 5)
        wait_until(lambda: any(c[0] == 'beep' for c in calls))
    finally:
        finish(audio)
