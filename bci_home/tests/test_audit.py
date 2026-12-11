"""Regression tests added during the hidden-issue audit."""
import pytest

from bci_home import CONFIG, ScanEngine, SessionLogger, poll_source, validate_config


def test_invalid_batch_at_final_deadline_cannot_complete_trial():
    engine = ScanEngine()
    engine.start_trial(None, 0)
    engine.advance(29)
    with pytest.raises(ValueError):
        engine.receive([(123, float('nan'))], 39)
    engine.abort(39)
    assert engine.results[-1].aborted
    assert engine.summary()[0]['completed trials'] == 0


@pytest.mark.parametrize('key,value', [
    ('tick_ms', 50.5), ('tick_ms', True), ('keyboard_noise', -0.1),
    ('keyboard_noise', float('nan')), ('keyboard_rest_p', -0.1),
    ('keyboard_counting_p', 1.1), ('speech_volume', 2),
    ('speech_rate', 0), ('beep_hz', 10), ('beep_ms', 1.5),
    ('devices', ['', 'TV', 'Light']),
])
def test_invalid_settings_are_rejected_at_start(key, value):
    with pytest.raises(ValueError):
        validate_config(dict(CONFIG, **{key: value}))


@pytest.mark.parametrize('batch', [None, iter([(0, 0.85)]), [(0,)], [(0, 1.1)],
                                  [('bad timestamp', 0.8)], [(0, True)]])
def test_broken_source_contract_cannot_complete_trial(batch, tmp_path):
    class BrokenSource:
        def poll(self):
            return batch
    engine = ScanEngine()
    engine.start_trial(None, 0)
    engine.advance(29)
    logger = SessionLogger('BAD_SOURCE', tmp_path)
    try:
        with pytest.raises(ValueError):
            poll_source(BrokenSource(), engine, logger, clock=lambda: 39)
        engine.abort(39)
        assert engine.results[-1].aborted
        assert engine.summary()[0]['completed trials'] == 0
    finally:
        logger.close()
