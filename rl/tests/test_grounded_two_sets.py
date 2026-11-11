"""Offline two-set scheduler tests: no native/game/training execution."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

import train_grounded_fixed_ppo as fixed
import train_grounded_two_sets as two
from test_grounded_fixed_driver import fixed_episode
from test_grounded_driver import Raw, FakeModel


def games_at_pairs(counts):
    return [fixed_episode(r,s,n) for r,pair in enumerate(counts)
            for s,count in enumerate(pair) for n in range(count)]


def complete(games, pair):
    r,s = pair
    games.append(fixed_episode(r,s,fixed.pair_counts(games)[r][s]))


def test_repeated_queries_are_stable_and_visit_caps_ten():
    games = games_at_pairs([[23,22],[20,20],[22,21],[25,25]])
    planner = two.TwoSetPlanner()
    assert planner.select(games,800) == two.SETS[0]
    state = planner.snapshot()
    for _ in range(5):
        assert planner.select(games,800,4,two.SETS[1]) == two.SETS[0]
        assert planner.snapshot() == state
    for _ in range(10):complete(games,(0,0))
    assert planner.select(games,800) == ((0,1),(1,0),(1,1))
    assert planner.set_index == 0
    for pair in ((0,1),(1,0),(1,1)):
        for _ in range(10):complete(games,pair)
    assert planner.select(games,800) == two.SETS[1]
    assert planner.visit == 1
    assert planner.select(games,800) == two.SETS[1] and planner.visit == 1


def test_actual671_prefix_to_exact800_no_extra_games():
    games = games_at_pairs([[93,89],[68,69],[82,82],[95,93]])
    assert len(games) == 671
    planner = two.TwoSetPlanner()
    visits = []
    while pairs := planner.select(games,800):
        if not visits or visits[-1] != (planner.visit,planner.set_index):
            visits.append((planner.visit,planner.set_index))
        assert 1 <= len(pairs) <= 4
        assert set(pairs) <= set(two.SETS[planner.set_index])
        # Complete exactly one batch step, respecting each current local cap.
        for pair in pairs:complete(games,pair)
    assert len(games) == 800
    assert fixed.pair_counts(games) == [[100,100]]*4
    assert visits[:4] == [(0,0),(1,1),(2,0),(3,1)]
    assert planner.select(games,800) == ()


def test_cap_progress_restores_without_granting_another_ten():
    games = games_at_pairs([[50,50]]*4)
    planner = two.TwoSetPlanner(); planner.restore(games,800)
    for _ in range(4):complete(games,(0,0))
    state = planner.snapshot()
    restored = two.TwoSetPlanner(); restored.restore(games,800,state)
    assert restored.snapshot() == state
    assert restored.caps[0][0] == 60
    bad = deepcopy(state); bad['caps'][0][0] += 1
    with pytest.raises(ValueError,match='caps'):two.TwoSetPlanner().restore(games,800,bad)
    complete(games,(2,0))
    with pytest.raises(ValueError,match='escaped'):restored.select(games,800)


def test_fixed_seat_resets_and_cap_suppresses_entire_terminal_batch():
    games = games_at_pairs([[90,90]]*4)
    planner = two.TwoSetPlanner(); planner.restore(games,800)
    old_bindings = (fixed.active_pairs,fixed.FixedSeatStarts,fixed.resume_bundle,fixed.publish_checkpoint)
    with two.scheduling_adapter(planner):
        raw = Raw(4)
        starts = fixed.FixedSeatStarts(raw,None,games,800,17,max_lanes=4,
                                      opponents=list(range(4)),setups=list(range(4)))
        for n in range(10):
            starts.reset(dict.fromkeys(range(4),0))
            for slot in range(4):
                ctx = raw.episode_context[slot]
                ctx['player'] = starts.pairs[slot][1]
                raw.curriculum.observe(ctx,{})
            assert starts.stop_after_step == (n == 9)
        assert [(r,s) for _,r,s,_ in raw.calls[:4]] == [(r,s) for _,r,s,_ in raw.calls[-4:]]
        assert not raw.auto_reset
        with pytest.raises(RuntimeError,match='cap'):starts.reset({0:0})
    assert (fixed.active_pairs,fixed.FixedSeatStarts,fixed.resume_bundle,fixed.publish_checkpoint) == old_bindings


def test_injection_restored_after_error_and_eight_lanes_rejected():
    prior = fixed.active_pairs
    with pytest.raises(RuntimeError):
        with two.scheduling_adapter(two.TwoSetPlanner()):raise RuntimeError('stop')
    assert fixed.active_pairs is prior
    with pytest.raises(ValueError,match='never eight'):two.run(SimpleNamespace(lanes='8'))


def test_initial_publish_keeps_original_milestones_and_visible_contract(tmp_path,monkeypatch):
    games = games_at_pairs([[25,25]]*4)
    model = FakeModel()
    state = dict(training_games=games,checkpoints=[],milestones={},course_target=800,
        parent_games=5000,recovery={},discarded_native=[],discarded_rollouts=[])
    receipt = fixed.publish_checkpoint(model,tmp_path/'old',state,'full_update',
        verifier=lambda m,p:fixed.save_verified(m,p,model_class=FakeModel))
    source = deepcopy(state)
    source['training_games'] = games_at_pairs([[93,89],[68,69],[82,82],[95,93]])
    # Preserve the true original chronological prefix in this fixture.
    source['training_games'] = games + [row for row in source['training_games']
                                       if row['context']['grounded_pair_episode_index'] >= 25]
    monkeypatch.setattr(fixed,'resume_bundle',lambda args,**kw:(source['training_games'],source,receipt,{}))
    out = deepcopy(source); out.update(checkpoints=[],milestones={})
    with two.scheduling_adapter(two.TwoSetPlanner()):
        fixed.resume_bundle(SimpleNamespace(target=800))
        new = fixed.publish_checkpoint(model,tmp_path/'new',out,'resume_boundary',
            verifier=lambda m,p:fixed.save_verified(m,p,model_class=FakeModel))
    assert new['completed_games'] == 671
    assert out['milestones']['200'] == receipt
    assert out['milestones']['200']['completed_games'] == 200
    assert out['scheduling_contract'] == two.CONTRACT
    assert out['two_set_schedule']['active_set'] == 'A'
    assert 'At most4' in out['parallelism_note']


def test_inherited_milestone_tampering_fails(tmp_path,monkeypatch):
    source = dict(course_target=800,parent_games=5000,training_games=[],
        milestones={'200':dict(verified=True,completed_games=671,parent_games=5000)})
    monkeypatch.setattr(fixed,'resume_bundle',lambda args,**kw:([],source,{},{}))
    with two.scheduling_adapter(two.TwoSetPlanner()):
        with pytest.raises(ValueError,match='milestone'):fixed.resume_bundle(SimpleNamespace(target=800))
