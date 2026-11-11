import pytest

from sokurl_platform.combat_capture import decode_event
from soku_rl.rl.weather_settlement import CreatorEvidence


def activation():
    words = [0] * 52
    words[0:10] = [1239, 0, 1, 150, 9, 1, 1, 0x123400, 899, 3]
    words[10:17] = [0, 2, 0, 0x5710A8, 0x58144C, 1239, 0]
    words[30:36] = [55, 75, 1, 0x567800, 2, 76]
    return words


def test_activation_keeps_command_root_separate_from_current_owner_state():
    event = decode_event(activation(), version=12)
    assert event['kind'] == 'OBJECT_ACTIVATED'
    assert event['attack_instance'] == 75
    assert event['source_state_instance'] == 76
    assert event['source_instance'] == 55
    assert event['command'] == 2 and event['sequence'] == 3
    assert event['command_frame'] == 1239
    assert event['command_callsite'] == 0x5710A8
    assert event['activation_callsite'] == 0x58144C
    assert 'native_inputs_before' not in event
    ledger = CreatorEvidence(set(), {(1, 1, 75)})
    ledger.observe(event)
    assert ledger.objects[(1, 1, 55, 0x123400)] == (1, 1, 75)


@pytest.mark.parametrize('version,missing', [(11, None), (12, 30), (12, 31)])
def test_activation_rejects_old_abi_or_missing_native_identity(version, missing):
    words = activation()
    if missing is not None:
        words[missing] = 0
    with pytest.raises(ValueError, match='persistent activation'):
        decode_event(words, version=version)


def test_activation_does_not_invent_an_unseen_attack_root():
    ledger = CreatorEvidence(set(), set())
    ledger.observe(decode_event(activation(), version=12))
    assert ledger.objects == {}


def test_pressure_hit_diagnostic_uses_native_attack_instance_and_deduplicates():
    from soku_rl.rl.pressure_curriculum import PressureLedger
    ledger = PressureLedger(0.)
    contact = dict(defender_seat=1, hit_or_block='HIT', attack_instance=75)
    _, summary = ledger.step(1000, 1000, True, 1, 0, 0,
                             [contact, contact, dict(contact, attack_instance=None)], 0)
    assert summary['hit_contacts'] == 3
    assert summary['identified_hit_roots'] == 1
    assert summary['shaping_sum'] == 0.
