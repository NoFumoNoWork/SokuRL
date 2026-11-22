"""Watch the actual six-lane identity rather than a single total count."""
import json

import watch_marisa_damage_curriculum as watch


def test_active_state_checks_paired_seed_and_seat(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, 'game_processes', lambda _: 6)
    name = 'frozen-god-baseline'
    folder = tmp_path / name
    folder.mkdir()
    games = []
    for lane in range(6):
        games.append(dict(lane_id=lane, learner_seat=lane % 2,
                          scores=[2, 0] if lane % 2 == 0 else [0, 2],
                          context=dict(match_ordinal=0, world_seed=lane // 2 + 10,
                                       opponent_seed=lane // 2 + 20)))
    report = dict(status='RUNNING', games=games, quota=12, inputs=dict(paired_seeds=True), cycles=[])
    (folder / 'report.json').write_text(json.dumps(report), encoding='utf8')
    state = watch.active_state(tmp_path, {'active_job': name})
    assert state['identity_errors'] == []
    assert state['games'] == 6 and state['wins'] == 6 and state['expected'] == 6
    games[1]['context']['world_seed'] = 99
    (folder / 'report.json').write_text(json.dumps(report), encoding='utf8')
    assert 'lane pair 0 seed mismatch' in watch.active_state(tmp_path, {'active_job': name})['identity_errors']
