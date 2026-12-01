"""Pure BO3 reward/retirement integration; no game, native IPC or source edits."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sokurl_platform.bridge_shared import RawFrameState
from sokurl_platform.human_session import HumanMatchSnapshot
from soku_rl.rl.bo3_training_env import (_start_patch_overwritten, BO3FrameAccounting, BO3World, retire_lanes,
    match_inventory, native_batch, validate_new_match_inventory)
from train_bo3_cards import budget, SETTINGS


def facts(frame=0, hp=(10000,10000), scores=(0,0), round=0, final=False):
    raw = RawFrameState()
    raw.segmentId=1; raw.frameId=frame;raw.sceneId=5;raw.roundId=round;raw.battleMode=3
    raw.p1.hp,raw.p2.hp=hp
    return HumanMatchSnapshot(5,'postmatch' if final else 'battle',1,round,scores,0,0,frame,False),raw


def test_start_patch_allows_small_hp_gain_but_catches_native_intro_reset():
    observed = SimpleNamespace(hp=508, x=40., y=0., facing=1)
    args = dict(frame=7441, patched_frame=7433, edge=True, expected_x=40., expected_facing=1)
    assert not _start_patch_overwritten(observed, **args)
    observed.hp = 10000
    assert _start_patch_overwritten(observed, **args)
    observed.hp = 500
    observed.x = 480.
    assert _start_patch_overwritten(observed, **dict(args, frame=7435))


@pytest.mark.parametrize('seat',[0,1])
def test_signed_hp_includes_healing_without_synthetic_damage(seat):
    book=BO3FrameAccounting(seat,10)
    book.observe(*facts())
    _,reward,_=book.observe(*facts(1,hp=(9000,8000)))
    assert reward == pytest.approx(.1 if seat==0 else -.1)
    _,reward,_=book.observe(*facts(2,hp=(9500,8000)))
    assert reward == pytest.approx(.05 if seat==0 else -.05)


@pytest.mark.parametrize('seat',[0,1])
def test_two_timeouts_charge_minus_three_and_no_hp_loss(seat):
    book=BO3FrameAccounting(seat,10)
    book.observe(*facts())
    assert book.observe(*facts(10))[0].request_forfeit
    hp=[10000,10000];hp[seat]=0
    assert book.observe(*facts(10,hp=tuple(hp)),synthetic=True)[1]==0
    score=[0,0];score[1-seat]=1
    assert book.observe(*facts(11,hp=tuple(hp),scores=tuple(score),round=1))[1]==-1
    assert book.observe(*facts(20,scores=tuple(score),round=1))[1]==0
    assert book.observe(*facts(30,scores=tuple(score),round=1))[0].request_forfeit
    assert book.observe(*facts(30,hp=tuple(hp),scores=tuple(score),round=1),synthetic=True)[1]==0
    score[1-seat]=2
    step,reward,_=book.observe(*facts(31,hp=tuple(hp),scores=tuple(score),round=2,final=True))
    assert step.terminated and reward==-2 and book.total==-3
    assert book.net_hp==book.damage_dealt==book.damage_taken==0


def test_one_round_native_forfeit_charges_once_and_terminates():
    book = BO3FrameAccounting(0, 900, wins_required=1)
    book.observe(*facts(hp=(10000, 500)))
    assert book.observe(*facts(900, hp=(10000, 500)))[0].request_forfeit
    book.observe(*facts(900, hp=(0, 500)), synthetic=True)
    step, reward, _ = book.observe(*facts(901, hp=(0, 500), scores=(0, 1), round=1),
                                   synthetic=True)
    assert step.terminated and reward == -2 and book.total == -2
    assert len(book.adapter.accounting.rounds) == 1


@pytest.mark.parametrize('seat', [0, 1])
def test_800_cap_opponent_only_credit_starts_after_patch_and_repays_on_settlement(seat):
    book = BO3FrameAccounting(seat, 7200, wins_required=1,
                              spirit_cap_recovery_loss=True,
                              opponent_spirit_coefficient=.2)

    def observed(frame, spirit, cap, *, own_spirit=1000, score=False, synthetic=False,
                 recovered=False, ready=True):
        hp = (10000, 500) if seat == 0 else (500, 10000)
        scores = (0, 0)
        round_id = 0
        if synthetic:
            hp = (0, 500) if seat == 0 else (500, 0)
        if score:
            scores = (0, 1) if seat == 0 else (1, 0)
            round_id = 1
        status, raw = facts(frame, hp=hp, scores=scores, round=round_id)
        opponent = raw.p2 if seat == 0 else raw.p1
        learner = raw.p1 if seat == 0 else raw.p2
        opponent.spirit, opponent.maxSpirit = spirit, cap
        learner.spirit, learner.maxSpirit = own_spirit, 1000
        return book.observe(status, raw, synthetic=synthetic,
                            spirit_cap_recovered=recovered, opponent_spirit_ready=ready)

    observed(0, 1000, 1000, ready=False)
    assert observed(60, 800, 800, ready=False)[1] == 0
    assert observed(61, 800, 800, own_spirit=0)[1] == 0
    assert book.opponent_spirit_initial == pytest.approx(.2)
    assert observed(62, 700, 800, own_spirit=1000)[1] == pytest.approx(.02)
    assert observed(63, 650, 800, own_spirit=0)[1] == pytest.approx(.01)
    assert observed(64, 1000, 1000, recovered=True)[0].request_forfeit
    assert observed(64, 1000, 1000, synthetic=True)[1] == 0
    step, reward, _ = observed(65, 1000, 1000, score=True)
    assert step.terminated and reward == -2
    assert book.opponent_spirit_total == pytest.approx(-.2)
    assert book.adapter.accounting.rounds[0]['opponent_spirit_shaping'] == pytest.approx(-.2)
    assert book.total == pytest.approx(-2.2)


def test_native_ko_on_deadline_precedes_forfeit_and_refill_not_healing():
    book=BO3FrameAccounting(0,10);book.observe(*facts())
    step,reward,_=book.observe(*facts(10,hp=(10000,0),scores=(1,0),round=1))
    assert not step.request_forfeit and reward==1
    assert book.observe(*facts(100,scores=(1,0),round=1))[1]==0
    assert book.damage_dealt==10000


def test_global_match_frames_exceed7200_without_global_timeout():
    book=BO3FrameAccounting(0,7200);book.observe(*facts())
    book.observe(*facts(7000,hp=(10000,0),scores=(1,0),round=1))
    book.observe(*facts(7300,scores=(1,0),round=1))
    assert not book.observe(*facts(7400,scores=(1,0),round=1))[0].request_forfeit


def test_compact_cards_transport_requires_explicit_clear_marisa_mirror(monkeypatch):
    monkeypatch.setenv('SOKURL_COMPACT_OBSERVATION', '32')
    marisa = dict(character=1, palette=0, deck=0)
    visibility = dict(pixel_quantum=1, minimum_alpha=.1, hp_quantum=.01, spirit_quantum=.01,
                      player_width=32, player_height=64, object_diameter=8, minimum_visible_fraction=.1)
    config = dict(mode='animation', visibility=visibility, max_frames=31600,
                  shared_teacher_context=True, match=dict(player_0=marisa, player_1=marisa))
    standard = native_batch(7200)
    standard.fixed_weather = 'clear'
    with pytest.raises(ValueError, match='explicit Marisa mirror'):
        standard.configure_observation(config)

    compact = native_batch(7200, compact_observations=True)
    compact.fixed_weather = 'clear'
    compact.configure_observation(config)
    config['match']['player_1'] = dict(marisa, character=0)
    with pytest.raises(ValueError, match='explicit Marisa mirror'):
        compact.configure_observation(config)
    compact.fixed_weather = None
    with pytest.raises(ValueError, match='requires Clear'):
        compact.configure_observation(config)


def test_retirement_preserves_unfinished_world_and_history():
    batch=SimpleNamespace(_close_slots=Mock())
    raw=SimpleNamespace(slots=[0,1,2,3],retire={1},world=SimpleNamespace(batch=batch),reset_infos=[0,1,2,3])
    base=SimpleNamespace(venv=raw,reset_infos=[0,1,2,3],controllers=list('abcd'),builders=list('ABCD'),
        current=[10,11,12,13],policy_observations=np.arange(8).reshape(4,2),last_durations=np.ones(4),
        native_frames=np.arange(4),terminal_context={1:'terminal'})
    view=SimpleNamespace(venv=base,reset_infos=[0,1,2,3],rings=list('wxyz'),terminals={})
    history=SimpleNamespace(histories=[[0],[1],[2],[3]])
    obs,starts=retire_lanes(view,history,None,np.arange(8).reshape(4,2),[False,True,False,False])
    batch._close_slots.assert_called_once_with({1})
    assert raw.slots==[0,2,3] and base.controllers==list('acd') and history.histories==[[0],[2],[3]]
    assert view.rings==list('wyz') and obs.tolist()==[[0,1],[4,5],[6,7]] and not starts.any()


def test_pilot_budget_is_explicit_and_settings_unchanged():
    assert budget(SimpleNamespace(mode='pilot'))==(8,320)
    with pytest.raises(ValueError, match='calibrated LfO manifest'):
        budget(SimpleNamespace(mode='train'))
    assert budget(SimpleNamespace(mode='train', ppo_only_control=True))==(100,7200)
    assert SETTINGS['n_steps']==SETTINGS['batch_size']==256
    assert SETTINGS['n_epochs']==4 and SETTINGS['gamma']==1


def test_serial_plan_seals_exact_homogeneous_batches_and_balances_seats():
    from train_bo3_cards import phase_plan

    for total, size in ((100, 25), (800, 200)):
        phases = phase_plan(total, serial=True)
        assert [p['target'] for p in phases] == [size] * 4
        assert [p['role'] for p in phases] == ['MarisaGod', 'MarisaPassive'] * 2
        assert all(sum(p['quotas']) == size and {role for role, _ in p['lanes']} == {p['role']} for p in phases)
        assert [sum(p['quotas'][slot] for p in phases) for slot in range(4)] == [total//4]*4
        for role in ('MarisaGod', 'MarisaPassive'):
            counts = [sum(n for p in phases if p['role'] == role
                          for (_, seat), n in zip(p['lanes'], p['quotas']) if seat == player)
                      for player in (0, 1)]
            assert counts == [total//4]*2
    assert [p['target'] for p in phase_plan(16, serial=True, pilot=True)] == [8, 8]


def test_world_consumes_existing_control_queue_each_frame():
    from soku_rl.env.control import DelayedControls, ControlConfig
    from soku_rl.env.encoding import AGENTS, decode_action
    controls = DelayedControls(ControlConfig(1,0))
    class Episode:
        frame=0
        def submit(self, commands):controls.submit(self.frame, commands)
        def inputs(self):return controls.inputs(self.frame)
        def step(self, state):
            self.frame += 1
            return ({a:'obs' for a in AGENTS}, {}, {}, {}, {a:{} for a in AGENTS})
    world=BO3World.__new__(BO3World)
    world.interface=SimpleNamespace(command=lambda action:action)
    world.actors={0:SimpleNamespace(act=lambda obs:SimpleNamespace(command=256))}
    world.episodes={0:Episode()}
    world.transforms={0:SimpleNamespace(step=lambda commands,result:result)}
    world.observations={0:{a:'obs' for a in AGENTS}};world.infos={};world.on_frame=None
    sent=[]
    def step(commands):sent.append(commands);return {0:None}
    world.batch=SimpleNamespace(step=step)
    world.step([0],[256]);world.step([0],[320])
    assert controls.next_frame==2 and len(controls.pending)==0
    assert sent[1][0]==(decode_action(320),decode_action(256))


def test_new_match_inventory_matches_cold_but_rejects_retained_upgrade_or_hand():
    from copy import deepcopy
    players=[dict(char=1,cards=[0]*10,skills=[0]*16) for _ in range(2)]
    cold=match_inventory(players)
    assert validate_new_match_inventory(players,cold)==cold
    for key,index in [('skills',3),('cards',0)]:
        changed=deepcopy(players);changed[1][key][index]=1
        with pytest.raises(RuntimeError,match='hand/skill'):
            validate_new_match_inventory(changed,cold)


@pytest.mark.parametrize('seat', [0, 1])
def test_corner_task_deadline_is_terminal_with_actual_native_score_and_no_hp_reward(seat):
    from soku_rl.pomg import Outcome, TimeStep
    batch = native_batch(None, lanes=(('MarisaPassive', seat),), wins_required=1,
                         opponent_start_edge=True, corner_opening_distance=600, corner_break_task=True)
    for frame in range(662):
        if frame == 61:
            batch.hp_patch_receipts[0] = {'opening_placed_frame': frame}
        hp = [10000, 10000]
        if frame > 61:
            hp[1-seat] = 9900
        native_status, raw = facts(frame, hp=tuple(hp))
        opponent = raw.p2 if seat == 0 else raw.p1
        opponent.spirit = opponent.maxSpirit = 1000
        observed = TimeStep(frame, (None, None), (0., 0.), Outcome.ONGOING,
                            {'native_combat_events': ()})
        step = batch._corner_task_step(0, native_status, raw, observed, None)
        assert step.rewards == (0., 0.)
        assert step.ended == (frame == 661)
    assert step.terminated and not step.truncated and step.outcome == Outcome.TASK_COMPLETE
    assert step.diagnostics['corner_break_task']['reason'] == 'break_timeout'
    assert step.diagnostics['bo3_damage']['damage_dealt'] == 100
    assert step.diagnostics['bo3']['scores'] == (0, 0) and step.diagnostics['bo3_rounds'] == []
    assert batch.forfeits == []
