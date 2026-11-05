import gzip
import hashlib
import json
from copy import deepcopy

import pytest
import torch

from soku_rl.policy.action63 import INDEX
from soku_rl.rl.charge_equivalence import accepted_action_nll, charge_options, complete_charges
from soku_rl.rl.chain_label_completion import CompletionConflict
from soku_rl.rl.source_stream import SourceChunkReader, SourceWriter


class Rows:
    def __init__(self):
        self.values = {}
        for f in range(12):
            self.values[f] = dict(record=dict(frame=f,
                consumed=[(0, 1, 0, int(f >= 5), 0, 0, 0, 0), (0,) * 8],
                states=[dict(segment=3, facing=1)] * 2, proposal_consumed=[True, True],
                source_intents=[[dict(entry_id=10, helper='key_on', arguments=[5], command='hold2B')] if f == 5 else [], []]))

    def row(self, frame):
        return self.values[frame]


def fixture():
    reader = Rows()
    keys = (tuple(reader.row(5)['record']['consumed'][0]),)
    op = dict(frame=5, seat=0, entry_id=10, helper='key_on', arguments=[5], source_command='hold2B',
        source_sha256='source', receipt=dict(valid=True, start_frame=5, end_frame=6,
            input_sha256=hashlib.sha256(json.dumps(keys).encode()).hexdigest()))
    parent = dict(category='attack', decision_id='parent', frame=1, native_frame=2, seat=0,
                  action_id=300, native_event=dict(order=1))
    node = dict(category='attack', decision_id='target', frame=8, native_frame=9, seat=0,
                action_id=402, native_event=dict(order=2))
    shard = dict(source_sha256='source', operations=[op], labels=[dict(frame=1, seat=0, attack_root='parent')])
    return shard, dict(decisions=[parent, node]), reader


def test_only_character_supported_charge_variants_are_acceptable():
    assert charge_options('hold2B', 1) == (INDEX['hold2B_24'], INDEX['hold2B_48'])
    assert charge_options('hold2B_48', 1) == charge_options('hold2B', 1)
    assert charge_options('hold2B', 0) == (INDEX['hold2B_24'],)
    assert charge_options('5B', 1) == ()
    assert charge_options('hold2C', 1) == ()


def test_saved_continuous_input_preserves_true_onset_and_no_arbitrary_scalar():
    args = fixture()
    before = deepcopy(args[:2])
    result = complete_charges(*args)
    row = result['additions'][0]
    assert row['frame'] == 5 and row['native_activation_frame'] == 9
    assert row['action'] is None and row['command'] is None
    assert row['acceptable_actions'] == list(charge_options('hold2B', 1))
    assert row['charge_prefix_proof']['verified_held_prefix_frames'] == 4
    assert args[:2] == before and not result['remaining']


@pytest.mark.parametrize('change', ['release', 'direction', 'consumption', 'segment'])
def test_held_prefix_disruption_is_not_a_guessed_charge(change):
    shard, index, reader = fixture()
    record = reader.row(7)['record']
    if change in ('release', 'direction'):
        keys = list(record['consumed'][0]); keys[3 if change == 'release' else 1] = 0
        record['consumed'][0] = tuple(keys)
    elif change == 'consumption':
        record['proposal_consumed'][0] = False
    else:
        record['states'] = [dict(segment=4, facing=1), dict(segment=3, facing=1)]
    result = complete_charges(shard, index, reader)
    assert not result['additions'] and result['remaining'][0]['reasons']


def test_receipt_or_source_entry_corruption_is_a_hard_error():
    shard, index, reader = fixture()
    shard['operations'][0]['receipt']['input_sha256'] = 'wrong'
    with pytest.raises(CompletionConflict, match='INPUT_HASH'):
        complete_charges(shard, index, reader)
    shard, index, reader = fixture()
    reader.row(5)['record']['source_intents'][0][0]['entry_id'] = 11
    with pytest.raises(CompletionConflict, match='SOURCE_ENTRY'):
        complete_charges(shard, index, reader)


def test_motion_helper_own_direction_release_keeps_the_held_attack_intent():
    shard, index, reader = fixture()
    op = shard['operations'][0]
    op.update(source_command='22holdC', helper='lvr22h', arguments=[6])
    target = index['decisions'][1]
    target.update(frame=10, native_frame=11, action_id=543)
    pattern = [(0, 1, 0, 0, 0, 0, 0, 0), (0,) * 8,
               (0, 1, 0, 0, 1, 0, 0, 0), (0, 0, 0, 0, 1, 0, 0, 0)]
    for frame in range(5, 12):
        reader.row(frame)['record']['consumed'][0] = pattern[min(frame - 5, 3)]
    reader.row(5)['record']['source_intents'][0][0].update(
        helper='lvr22h', arguments=[6], command='22holdC')
    op['receipt'].update(end_frame=9, input_sha256=hashlib.sha256(json.dumps(tuple(pattern)).encode()).hexdigest())
    result = complete_charges(shard, index, reader)
    row = result['additions'][0]
    assert row['acceptable_actions'] == list(charge_options('22holdC', 1))
    assert row['charge_prefix_proof']['terminal_direction'] == [0, 0]
    reader.row(10)['record']['consumed'][0] = (1, 0, 0, 0, 1, 0, 0, 0)
    assert not complete_charges(shard, index, reader)['additions']


def test_an_intervening_attack_does_not_reuse_an_old_held_source():
    shard, index, reader = fixture()
    middle = deepcopy(index['decisions'][0])
    middle.update(decision_id='middle', frame=6, native_frame=7)
    index['decisions'].insert(1, middle)
    shard['labels'].append(dict(frame=6, seat=0, attack_root='middle'))
    assert not complete_charges(shard, index, reader)['additions']


def test_either_duration_probability_counts_and_singletons_equal_cross_entropy():
    logits = torch.zeros(2, 63, requires_grad=True)
    choices = list(charge_options('hold2B', 1))
    loss = accepted_action_nll(logits, [choices, [5]])
    assert torch.allclose(loss[0], torch.tensor(63 / 2).log())
    assert torch.allclose(loss[1], torch.nn.functional.cross_entropy(logits[1:2], torch.tensor([5])))
    loss.mean().backward()
    assert logits.grad[0, choices[0]] < 0 and logits.grad[0, choices[1]] < 0
    assert logits.grad[0, INDEX['5A']] > 0
    permuted = accepted_action_nll(logits.detach(), [choices[::-1], [5]])
    assert torch.equal(loss.detach(), permuted)


@pytest.mark.parametrize('choices', [[], [1, 1], [-1], [63]])
def test_invalid_target_sets_fail_without_neutral_fallback(choices):
    with pytest.raises(ValueError):
        accepted_action_nll(torch.zeros(1, 63), [choices])


def test_chunk_interval_reader_matches_existing_rows_and_rejects_corruption(tmp_path):
    path = tmp_path / 'source'
    writer = SourceWriter(path, dict(frame=0), chunk_size=2)
    for frame in range(5):
        writer.append(dict(frame=frame, payload=frame * 2), dict(frame=frame + 1))
    writer.finish('PASS_NATIVE_KO')
    manifest = path / 'stream.json'
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    reader = SourceChunkReader(path, expected_sha256=digest, cache_chunks=1)
    assert [reader.row(frame)['record']['payload'] for frame in (3, 0, 4, 1)] == [6, 0, 8, 2]
    reader.verify_unchanged()
    (path / 'chunk-000000.pkl.gz').write_bytes(gzip.compress(b'corrupt'))
    with pytest.raises(ValueError, match='chunk changed'):
        reader.verify_unchanged()
    with pytest.raises(ValueError, match='manifest changed'):
        SourceChunkReader(path, expected_sha256='wrong')
