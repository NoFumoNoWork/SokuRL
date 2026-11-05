"""Normal-input diagnostics never manufacture native command refusal."""
import copy
import json

import pytest
import numpy as np

from soku_rl.policy.action63 import INDEX
from soku_rl.rl.action63 import Action63Controller,Action63View
from soku_rl.rl.danger_commands import DangerCommandView
from soku_rl.env.encoding import decode_action
from test_command_panel import compiler
from test_delayed_intents import state
from test_intent_acceptance import event


def actor():
    return Action63Controller(compiler(),audit_feedback=True)


def current(frame=0,**changes):
    return dict(state(frame,**changes),character=1)


def finish(c):
    for frame in range(64):
        c.tick(current(frame));c.observe((),0,current(frame+1))
        if c.execution is None:return
    pytest.fail('Finite input program did not finish')


def test_program_end_is_pending_not_native_refusal():
    c=actor();c.select(INDEX['623B'],current());finish(c)
    row=c.attempts[-1]['feedback']
    assert row['status']=='PENDING' and row['closed_by']=='PROGRAM_END'
    assert row['submitted_frames']>0
    assert not row['reward_eligible'] and not row['rejection_proven']
    c.select(INDEX['5B'],current(70))
    assert c.attempts[0]['feedback']['status']=='UNKNOWN'
    assert c.attempts[0]['feedback']['reason']=='NEXT_COMMAND_WITHOUT_FURTHER_ATTRIBUTION'


def test_native_false_is_preserved_but_not_a_command_rejection():
    c=actor();c.select(INDEX['5A'],current());c.tick(current())
    failed=dict(event(0),accepted=False,lineage='UNKNOWN',segment=1,frame=1)
    c.observe([failed,failed],0,current(1))
    row=c.attempts[-1]['feedback']
    assert len(row['native_calls'])==1
    assert row['native_calls'][0]['accepted'] is False
    assert row['native_calls'][0]['requested_action_available'] is False
    assert row['status']=='PENDING' and not row['rejection_proven']
    assert not row['reward_eligible']
    assert json.loads(json.dumps(row))==row


def test_existing_intent_match_is_not_a_new_legality_claim():
    c=actor();c.select(INDEX['5A'],current());c.tick(current())
    accepted=dict(event(301),segment=1,frame=1)
    c.observe([accepted],0,current(1))
    row=c.attempts[-1]['feedback']
    assert c.attempts[-1]['accepted']
    assert row['status']=='MATCHED_EXISTING_ACCEPTANCE_CHECK'
    assert row['acceptance_checks'][0]['status']=='MATCHED'
    assert not row['reward_eligible']


def test_wrong_native_action_is_not_refusal():
    c=actor();c.select(INDEX['623B'],current())
    for f in range(32):
        keys=decode_action(c.tick(current(f))).inputs
        if keys[3]:break
    else:pytest.fail('No B press in the actual input program')
    wrong=dict(event(402,inputs=keys),segment=1,frame=f+1)
    c.observe([wrong],0,current(f+1))
    row=c.attempts[-1]['feedback']
    assert row['status']=='OTHER_OR_UNRESOLVED_NATIVE_ACCEPTANCE'
    assert row['acceptance_checks'][0]['status']=='MISMATCH'
    assert not row['rejection_proven']


@pytest.mark.parametrize('change',[dict(attacker_seat=1),dict(segment=2),dict(frame=-1),dict(frame=8)])
def test_other_seat_episode_past_or_future_is_not_a_temporal_call(change):
    c=actor();c.select(INDEX['5A'],current());c.tick(current())
    foreign=dict(event(0),accepted=False,segment=1,frame=1,**{})
    foreign.update(change)
    c.observe([foreign],0,current(1))
    assert c.attempts[-1]['feedback']['native_calls']==[]


def test_forced_continuation_is_not_another_attempt():
    c=actor();c.select(INDEX['22holdB_48'],current())
    feedback=c.command_feedback
    c.select(INDEX['5move'],current())
    assert c.command_feedback is feedback and len(c.attempts)==1
    assert c.attempts[-1]['feedback']['submitted_frames']==0


@pytest.mark.parametrize('change,reason',[(dict(facing=-1),'FACING_CHANGED'),
                                         (dict(action=150),'INTERRUPTED')])
def test_interruption_never_becomes_refusal(change,reason):
    c=actor();c.select(INDEX['623B'],current());c.tick(current())
    if reason=='FACING_CHANGED':c.tick(current(1,**change))
    else:c.observe((),0,current(1,**change))
    assert c.attempts[-1]['feedback']['status']=='UNKNOWN'
    assert c.attempts[-1]['feedback']['closed_by']==reason
    assert not c.attempts[-1]['feedback']['reward_eligible']


def test_reset_finalizes_old_reference_without_carrying_state():
    c=actor();c.select(INDEX['623B'],current());old=c.attempts
    c.reset()
    assert old[0]['feedback']['reason']=='EPISODE_RESET'
    assert old[0]['feedback']['status']=='UNKNOWN'
    assert c.attempts==[] and c.command_feedback is None


def test_audit_on_off_emit_identical_keys_and_original_receipts():
    plain=Action63Controller(compiler());audited=actor()
    for name in ('5A','623B','22holdB_48','6D'):
        plain.reset();audited.reset()
        for c in (plain,audited):c.select(INDEX[name],current())
        for f in range(64):
            assert plain.tick(current(f))==audited.tick(current(f))
            for c in (plain,audited):c.observe((),0,current(f+1))
            left=copy.deepcopy(plain.attempts);right=copy.deepcopy(audited.attempts)
            for row in right:row.pop('feedback',None)
            assert left==right
            if plain.execution is None:
                assert audited.execution is None
                break


@pytest.mark.parametrize('terminal',[False,True])
def test_frame_export_survives_episode_reset_without_changing_reward(monkeypatch,terminal):
    c=actor();c.select(INDEX['5A'],current());c.tick(current())
    def base_observe(self,observations,rewards,dones,infos):
        c.observe([dict(event(301),segment=1,frame=1)],0,current(1))
        if dones[0]:c.reset()
    monkeypatch.setattr(DangerCommandView,'_observe_native',base_observe)
    view=object.__new__(Action63View)
    view.__dict__.update(subframe=1,frames=4,forced=[False],controllers=[c],
        audit_feedback=True,previous_feedback=[None],attack_entry_ledgers=[])
    infos=[{}];rewards=np.array([.125])
    Action63View._observe_native(view,None,rewards,np.array([terminal]),infos)
    row=infos[0]['command_feedback_updates'][0]
    assert row['status']=='MATCHED_EXISTING_ACCEPTANCE_CHECK'
    assert (row['closed_by']=='EPISODE_RESET')==terminal
    assert rewards.tolist()==[.125]
    assert not row['reward_eligible']


def test_callback_exports_only_enabled_diagnostics(monkeypatch,tmp_path):
    from train_action63 import AuditCallback,StudentEpisodeCallback
    monkeypatch.setattr(StudentEpisodeCallback,'_on_step',lambda self:True)
    callback=AuditCallback(tmp_path);callback.proposals=[]
    row=dict(status='PENDING',rejection_proven=False,reward_eligible=False)
    info=dict(actor_source='student',decision_action=0,
        decision_frame_infos=[dict(command_feedback_updates=[row])])
    callback.locals=dict(actions=np.array([0]),infos=[info])
    assert callback._on_step()
    path=tmp_path/'command-feedback.jsonl'
    assert json.loads(path.read_text())==dict(lane=0,feedback=row)
    before=path.read_bytes();info['decision_frame_infos']=[{}]
    callback._on_step()
    assert path.read_bytes()==before
