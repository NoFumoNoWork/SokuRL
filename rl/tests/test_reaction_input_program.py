import pytest
from sokurl_platform.command_input import Keys
from soku_rl.env.v3c import CommandExecution
from soku_rl.rl.action63 import Action63Controller
from soku_rl.policy.action63 import INDEX
from test_command_panel import compiler


def state(action=70,frame=0):
    return dict(action=action,frame=frame,facing=1,segment=2,frame_flags=0,hitstop=0,character=1)


@pytest.mark.parametrize('action',[70,150,180])
def test_preexisting_reaction_does_not_cut_finite_input(action):
    e=CommandExecution((Keys(2,(),2,1),Keys(3,(),2,1),Keys(6,('B',),2,1)),state(action),
        interruption_mode='reaction_transition_v2')
    for frame in range(6):
        e.action(frame,state(action,frame));e.observe([],0,state(action,frame+1))
        assert not e.interrupted
        assert e.done==(frame==5)


def test_legacy_still_cuts_and_new_contact_still_interrupts():
    program=(Keys(2,('B',),24,1),)
    legacy=CommandExecution(program,state())
    legacy.action(0,state());legacy.observe([],0,state(frame=1))
    assert legacy.interrupted
    new=CommandExecution(program,state(),interruption_mode='reaction_transition_v2')
    new.action(0,state());new.observe([dict(kind='HIT_RESOLUTION',hit_or_block='HIT',defender_seat=0)],0,state(frame=1))
    assert new.interrupted and new.interruption_reason=='NEW_REACTION_CONTACT'


def test_new_reaction_and_same_frame_transition_interrupt():
    e=CommandExecution((Keys(6,('B',),24,1),),state(0),interruption_mode='reaction_transition_v2')
    e.action(0,state(0));e.observe([],0,state(70,1));assert e.interrupted
    e=CommandExecution((Keys(6,('B',),24,1),),state(70),interruption_mode='reaction_transition_v2')
    e.action(0,state(70));e.observe([dict(kind='ACTION_TRANSITION',attacker_seat=0,accepted=True,
        action_before=0,action_after=70)],0,state(70,1));assert e.interrupted


def test_attack_remains_exclusive_until_program_complete():
    c=Action63Controller(compiler());s=state();c.select(INDEX['236B'],s)
    c.tick(s);c.observe([],0,state(frame=1));assert c.attack_busy
    with pytest.raises(RuntimeError):c.select(INDEX['5A'],state(frame=1))
    execution=c.execution;c.select(INDEX['5move'],state(frame=1));assert c.execution is execution
    for f in range(1,30):
        if c.execution is None:break
        c.tick(state(frame=f));c.observe([],0,state(frame=f+1))
    assert c.execution is None and c.attempts[-1]['closed_by']=='PROGRAM_END'


def test_movement_can_be_replaced_and_no_recovery_wait_added():
    c=Action63Controller(compiler());c.select(INDEX['6move'],state());c.tick(state())
    c.select(INDEX['4move'],state(frame=1));assert c.active==INDEX['4move']
    for f in range(1,20):
        if c.execution is None:break
        c.tick(state(frame=f));c.observe([],0,state(frame=f+1))
    assert c.execution is None
