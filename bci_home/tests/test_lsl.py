"""LSLSource against a real local LSL outlet (no EEG headset needed)."""
import time
import pytest
pylsl = pytest.importorskip("pylsl")
import bci_home
from bci_home import LSLSource, SourceNotConnected


def test_reads_published_probabilities():
    name = f"BCI_CountP_test_{time.time_ns()}"
    outlet = pylsl.StreamOutlet(pylsl.StreamInfo(name, "BCI_P", 1, 0, "float32", name))
    src = LSLSource({**bci_home.CONFIG, "lsl_stream_name": name, "lsl_resolve_seconds": 5.0})
    src.start()
    try:
        time.sleep(0.5)
        sent = [0.1, 0.95, 0.5, 0.99]
        for v in sent:
            outlet.push_sample([v])
        got, t0 = [], time.time()
        while len(got) < len(sent) and time.time() - t0 < 5:
            got += src.poll()
            time.sleep(0.05)
        assert [round(p, 3) for _, p in got] == sent
        bci_home.validate_samples(got)
        assert src.poll() == []          # drained exactly once
    finally:
        src.stop()
    assert src.poll() == []              # stopped source is inert


def test_missing_stream_raises_clean_error():
    src = LSLSource({**bci_home.CONFIG, "lsl_stream_name": "definitely_absent_stream", "lsl_resolve_seconds": 0.5})
    with pytest.raises(SourceNotConnected, match="not found"):
        src.start()


def test_headset_settings_match_lamp_rule():
    assert bci_home.CONFIG["lsl_threshold"] == 0.70 and bci_home.CONFIG["lsl_K"] == 7
