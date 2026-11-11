"""Scheduling and receipt recovery only: no native processes or PPO training."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import train_grounded_fixed_ppo as fixed
import train_grounded_ppo as original
from test_grounded_driver import Raw, FakeModel, episode, games_at


def fixed_episode(role, seat, index):
    row = episode(role, 2*index+((seat-role) % 2))
    row['context'].update(seat_rule=fixed.SEAT_RULE, grounded_pair_episode_index=index,
                          grounded_lane_id=2*role+seat)
    return row


def schedule(raw, games=(), target=800, max_lanes=8, **kwargs):
    return fixed.FixedSeatStarts(raw, None, list(games), target, 17,
        opponents=list(range(4)), setups=list(range(4)), max_lanes=max_lanes, **kwargs)


def test_legacy178_leaves_exact622_with_both_seats():
    games = games_at([45,40,43,50])
    counts = fixed.pair_counts(games)
    assert counts == [[23,22],[20,20],[22,21],[25,25]]
    assert sum(100-n for pair in counts for n in pair) == 622
    assert set(fixed.active_pairs(games,800)) == {(r,s) for r in range(4) for s in (0,1)}


def test_eight_native_slots_keep_roles_seats_seeds_and_live_reset_metrics():
    games = games_at([45,40,43,50])
    raw = Raw(8)
    start = schedule(raw, games, process_snapshot=lambda:[[101,1.0],[102,2.0]])
    start.reset(dict.fromkeys(range(8),0))
    first = list(raw.calls)
    assert len({(r,s) for _,r,s,_ in first}) == 8
    contexts = deepcopy(raw.episode_context)
    start.reset(dict.fromkeys(range(8),999))
    assert [(r,s) for _,r,s,_ in first] == [(r,s) for _,r,s,_ in raw.calls[8:]]
    assert len({(r,world) for _,r,_,world in raw.calls}) == 16
    assert all(r['process_set_stable'] for r in start.reset_metrics)
    assert all(r['seconds'] >= 0 for r in start.reset_metrics)
    assert [r['first_in_phase'] for r in start.reset_metrics] == [True]*8+[False]*8
    # Concurrent completions may be out of role-ordinal order; pair order is strict.
    rows = [dict(learner_seat=start.pairs[i][1],context=contexts[i]) for i in reversed(range(8))]
    assert fixed.pair_counts(games+rows) == [[24,23],[21,21],[23,22],[26,26]]


def test_pair_finishes_only_at_final_quota_and_counts_all_same_batch_terminals():
    games = games_at([198]*4)
    raw = Raw(8); start = schedule(raw,games)
    start.reset(dict.fromkeys(range(8),0))
    raw.curriculum.observe(raw.episode_context[0],{})
    assert start.stop_after_step and not raw.auto_reset
    with pytest.raises(RuntimeError,match='quota'):
        start.reset({1:0})
    completed = games+[dict(learner_seat=start.pairs[i][1],context=deepcopy(raw.episode_context[i]))
                       for i in (0,3,5)]
    assert len(fixed.active_pairs(completed,800)) == 5
    raw.lengths[:] = 42
    discarded = start.discarded(completed)
    assert len(discarded) == 5 and all(d['frames'] == 42 for d in discarded)


def test_crossing100_does_not_stop_or_retire():
    games = games_at([24]*4)
    raw = Raw(8); start = schedule(raw,games)
    start.reset(dict.fromkeys(range(8),0))
    for i in range(8):
        raw.curriculum.observe(raw.episode_context[i],{})
    assert not start.stop_after_step and raw.auto_reset


def test_four_lane_fallback_preserves_surviving_seats_and_fills_capacity():
    games = games_at([198,40,42,44])
    pairs = fixed.active_pairs(games,800,4)
    assert len({r for r,s in pairs}) == 4
    # First role finishes one seat; other lanes completed games but keep seats.
    for role, seat in pairs:
        index = fixed.pair_counts(games)[role][seat]
        games.append(fixed_episode(role,seat,index))
    following = fixed.active_pairs(games,800,4,pairs)
    assert set(pairs[1:]) <= set(following)
    assert (pairs[0][0],1-pairs[0][1]) in following
    assert len(following) == 4


@pytest.mark.parametrize('field,value', [('grounded_lane_id',7),('grounded_pair_episode_index',1),
                                         ('grounded_episode_index',3)])
def test_invalid_fixed_identity_rejected(field,value):
    row = fixed_episode(0,0,0); row['context'][field] = value
    with pytest.raises(ValueError):fixed.pair_counts([row])


def test_duplicate_wrong_match_and_overquota_rejected():
    row = fixed_episode(0,0,0)
    with pytest.raises(ValueError):fixed.pair_counts([row,row])
    row['context']['match']['player_0']['character'] = 5
    with pytest.raises(ValueError):fixed.pair_counts([row])
    with pytest.raises(ValueError):fixed.pair_counts([fixed_episode(0,0,i) for i in range(2)],8)


def test_memory_admission_requires_reserve_prefers_eight():
    assert fixed.choose_lanes('auto',int(7.35*fixed.GIB)) == 8
    assert fixed.choose_lanes('auto',int(6.5*fixed.GIB)) == 4
    with pytest.raises(RuntimeError):fixed.choose_lanes('8',6*fixed.GIB)
    with pytest.raises(RuntimeError):fixed.choose_lanes('auto',4*fixed.GIB)


def fake_source(tmp_path):
    from soku_rl.rl.source_stream import atomic_json
    state = dict(training_games=games_at([44,40,42,50]),checkpoints=[],milestones={},
                 parent_games=5000,discarded_native=[],discarded_rollouts=[])
    model = FakeModel(); model.num_timesteps=7493520; model._n_updates=29972
    receipt = original.publish_checkpoint(model,tmp_path,state,'fresh_match_boundary',
        verifier=lambda m,p:original.save_verified(m,p,model_class=FakeModel))
    state['training_games'] += [episode(2,42),episode(0,44)]
    state.update(schema=original.SCHEMA,status='BLOCKED',dll_restored=True,finished=123,
        seed=17,roles=list(fixed.ROLES),course_target=800,cumulative_completed=178,
        lineage_completed=5178,cycles=[dict(transitions=7498128,updates=29996)])
    atomic_json(tmp_path/'report.json',state)
    args = SimpleNamespace(resume_receipt=Path(receipt['receipt']),
        resume_receipt_sha=fixed.digest(receipt['receipt']),stopped_report=tmp_path/'report.json',
        stopped_report_sha=fixed.digest(tmp_path/'report.json'),checkpoint=Path(receipt['path']),
        checkpoint_sha=receipt['sha256'],seed=17,parent_games=5000,target=800)
    return args,state,receipt


def test_recovery_charges_unsaved_games_but_restores_saved_joint_state(tmp_path):
    args,state,receipt = fake_source(tmp_path)
    games,_,saved,recovery = fixed.resume_bundle(args,check_owner=False)
    assert len(games) == 178 and saved['completed_games'] == 176
    assert recovery['lost_update_epochs'] == 24 and recovery['lost_transitions'] == 4608
    assert recovery['unsaved_completed'] == 2 and not recovery['exact_current_state']
    assert saved['updates'] == 29972


@pytest.mark.parametrize('kind', ['ledger','rng','model','report','receipt','prefix','restoration'])
def test_recovery_refuses_unbound_or_inconsistent_state(tmp_path,kind):
    from soku_rl.rl.source_stream import atomic_json
    args,state,receipt = fake_source(tmp_path)
    if kind in ('ledger','rng','model'):
        Path(receipt['path' if kind=='model' else kind]).write_bytes(b'corrupt')
    elif kind in ('report','receipt'):
        path = args.stopped_report if kind=='report' else args.resume_receipt
        path.write_bytes(path.read_bytes()+b' ')
    else:
        if kind=='prefix':state['training_games'][0]['frame'] += 1
        else:state['dll_restored'] = False
        atomic_json(args.stopped_report,state)
        args.stopped_report_sha = fixed.digest(args.stopped_report)
    with pytest.raises(ValueError):fixed.resume_bundle(args,check_owner=False)


def test_fixed_publication_atomic_joint_receipt_and_actual_milestone(tmp_path):
    state = dict(training_games=games_at([50]*4)+[fixed_episode(0,1,25)],
        checkpoints=[],milestones={},course_target=800,parent_games=5000,recovery={'charged_completed':178},
        discarded_native=[],discarded_rollouts=[])
    model = FakeModel()
    receipt = fixed.publish_checkpoint(model,tmp_path,state,'graceful_stop',
        verifier=lambda m,p:original.save_verified(m,p,model_class=FakeModel))
    assert receipt['completed_games'] == 201 and receipt['boundary'] == 'graceful_stop'
    assert state['milestones']['200']['completed_games'] == 201
    assert fixed.read_json(receipt['ledger'])['games'] == state['training_games']
    def fail(m,p):raise RuntimeError('roundtrip failed')
    with pytest.raises(RuntimeError):fixed.publish_checkpoint(model,tmp_path,state,'full_update',verifier=fail)
    assert fixed.read_json(tmp_path/'latest-checkpoint.json') == receipt
    assert not (tmp_path/'checkpoints/000002/receipt.json').exists()
