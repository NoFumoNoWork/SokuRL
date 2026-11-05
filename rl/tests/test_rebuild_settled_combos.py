"""Frozen-schema integration and corruption controls; no native process."""
import copy
import gzip
import importlib.util
import json
from pathlib import Path

import pytest

from soku_rl.rl.settled_combos import SettlementError

TOOL = Path(__file__).resolve().parents[1] / 'tools/rebuild_settled_combos.py'
spec = importlib.util.spec_from_file_location('settlement_tool', TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.gz':
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            json.dump(value, stream)
    else:
        path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def capture(tmp_path, monkeypatch):
    monkeypatch.setattr(tool, 'ROOT', tmp_path)
    folder = tmp_path / 'frozen'
    folder.mkdir()
    contacts, transitions, rows = [], [], []
    for frame in (1, 2):
        transition = dict(kind='ACTION_TRANSITION', frame=frame, segment=2, order=1,
                          attacker_seat=0, attack_instance=frame*10, accepted=True,
                          independent_action_instance=frame*10, action_after=300,
                          action_before=0)
        event = dict(kind='HIT_RESOLUTION', frame=frame, segment=2, order=2,
                     attacker_seat=0, defender_seat=1, attack_instance=frame*10,
                     lineage='DIRECT', source_address=1234, source_instance=1,
                     hit_or_block='HIT', hp_before=10000-(frame-1)*100,
                     hp_after=10000-frame*100, combo_count_before=frame-1,
                     combo_count_at_damage=frame-1, combo_count_after=frame,
                     rate_read_count=1, native_combo_id=frame)
        transitions.append(transition)
        contacts.append(dict(event=event, damage=100))
        rows.append(dict(frame=frame, events=[transition, event]))
    trace = folder / 'verified-events.jsonl.gz'
    with gzip.open(trace, 'wt', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    index = folder / 'decisions.json.gz'
    write(index, dict(game_id='fixture', contacts=contacts))
    source = tmp_path / 'stream.json'
    write(source, dict(schema='fixture'))
    meta = dict(game_id='fixture', number=0, artifact_root='frozen',
                status='PASS', frames=2, hp_damage=200, execution_source='FRESH_GODAI_NATIVE_KO',
                trace_file=trace.name, trace_sha256=tool.sha(trace), index_file=index.name,
                index_sha256=tool.sha(index), source_manifest='stream.json', source_sha256=tool.sha(source))
    write(folder / 'report.json', meta)
    labels = []
    execution = {}
    for event in transitions:
        root = tool.identity('fixture', event)
        execution[root] = dict(role='OPENING')
        labels.append(dict(group='attack', attack_root=root, command='5A', target_kind='EXACT',
                           strict_attack_role=dict(native_combo=dict(memberships=[dict(role='STARTER')]))))
    label_path = tmp_path / 'labels.json.gz'
    write(label_path, dict(labels=labels, execution_annotations=dict(roots=execution)))
    game = dict(game_id='fixture', number=0, game=meta, labels=label_path.name, labels_sha256=tool.sha(label_path))
    output = tmp_path / 'output'
    output.mkdir()
    return game, tmp_path, output, rows


def test_native_contract_passes_even_when_legacy_labels_disagree(capture):
    game, root, output, _ = capture
    result = tool.rebuild(game, root, output)
    assert result['status'] == 'PASS'
    assert result['counts']['chains'] == 1
    assert result['role_differences'] == 1
    assert result['execution_heads_with_native_followup'] == 1
    assert result['partitions']['only_new_partitions'] == 1
    assert result['partitions']['acceptance_uses_difference'] is False
    saved = tool.load(output / result['file'])
    assert saved['attacks'][1]['damage_combo_roles'] == ['FOLLOWUP']
    assert 'UNKNOWN' not in json.dumps(saved)


def test_byte_changes_fail_hash_binding(capture):
    game, root, output, _ = capture
    with (root / 'frozen/verified-events.jsonl.gz').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(SettlementError, match='FILE_HASH_MISMATCH'):
        tool.rebuild(game, root, output)


def test_missing_root_fails_instead_of_excluding_contact(capture):
    game, root, output, rows = capture
    rows[0]['events'][1]['attack_instance'] = 999
    trace = root / 'frozen/verified-events.jsonl.gz'
    with gzip.open(trace, 'wt', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    game['game']['trace_sha256'] = tool.sha(trace)
    write(root / 'frozen/report.json', game['game'])
    with pytest.raises(SettlementError, match='CONTACT_ACCEPTED_ROOT_MISSING'):
        tool.rebuild(game, root, output)


def test_provenance_rewrite_cannot_change_settlement_fields():
    raw = dict(kind='HIT_RESOLUTION', frame=1, segment=2, order=1)
    for name in tool.NATIVE_FACTS:
        if name not in raw:
            raw[name] = 1
    changed = copy.deepcopy(raw)
    changed['combo_count_at_damage'] = 0
    row = dict(frame=1, captured_events=[raw], resolved_events=[changed])
    with pytest.raises(SettlementError, match='PROVENANCE_CHANGED_NATIVE_FACT_COMBO_COUNT_AT_DAMAGE'):
        tool.events_at(row, 'REEXECUTION_CAPTURED_AND_RESOLVED_V1')


def test_undeclared_layout_is_not_guessed(capture):
    game, root, output, _ = capture
    game['game']['execution_source'] = 'not-a-recognized-capture-schema'
    with pytest.raises(SettlementError, match='UNSUPPORTED_ARTIFACT_LAYOUT'):
        tool.rebuild(game, root, output)


def test_missing_damage_cannot_pass_as_similar_enough(capture):
    game, root, output, _ = capture
    game['game']['hp_damage'] = 201
    write(root / 'frozen/report.json', game['game'])
    with pytest.raises(SettlementError, match='NATIVE_HP_DAMAGE_NOT_CONSERVED'):
        tool.rebuild(game, root, output)
