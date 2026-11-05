"""Panel control and display contracts; native smoke is separately required."""
from types import SimpleNamespace
import os
from pathlib import Path
import pytest
from soku_rl.play.command_panel import PracticeCommands,AttachedInstance,key_text,command_groups,LEGACY_CATALOG as CATALOG
from soku_rl.policy.action63 import ACTIONS,INDEX
from soku_rl.rl.immediate_commands import RELEASE
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.policy.god.package import ScriptPackage


def compiler():
    root = Path(os.environ.get('SOKURL_PROJECT_ROOT', Path(__file__).resolve().parents[2]))
    api = root/'third_party/th123_ai/source/th123_ai/api.ai'
    if not api.is_file():
        pytest.skip('external pinned Lua source unavailable')
    return SourceCommandCompiler(ScriptPackage(root/'third_party/th123_ai/package/th123ai/script', api))


class FakeInstance:
    def __init__(self):
        self.frame=0;self.closed=False;self.inputs=[]
        self.state=SimpleNamespace(frameId=0,segmentId=1,p1=SimpleNamespace(characterId=1,facing=1,actionId=0,
            hitstop=0,frameFlags=0,sequenceId=0,subsequenceId=0,animationFrame=0),p2=SimpleNamespace(characterId=0))
        self.client=SimpleNamespace(release=lambda:1,wait_for_ack=lambda *a,**k:None)
    def step(self,pair):
        self.inputs.append(pair);self.frame+=1;self.state.frameId=self.frame
        return self.state
    def close(self):self.closed=True


class FakeCapture:
    def __init__(self,instance):self.instance=instance;self.closed=False
    def drain(self):
        return [dict(kind='NATIVE_INPUT_SAMPLE',attacker_seat=0,native_inputs_before=self.instance.inputs[-1].p1)]
    def close(self):self.closed=True


def test_single_owner_neutral_opponent_and_complete_program():
    instance=FakeInstance();capture=FakeCapture(instance)
    session=PracticeCommands(compiler(),instance,capture)
    index=next(i for i,e in enumerate(CATALOG) if e['name']=='623B')
    session.select(index);owner=session.controller.execution
    with pytest.raises(RuntimeError):session.select(index)
    assert owner is session.controller.execution
    for _ in range(7):row=session.tick()
    assert row['busy'] is False and row['requested']=='623B'
    assert row['last_acceptance']=='None observed'
    assert all(p.p2==(0,)*8 for p in instance.inputs)
    session.close();assert instance.closed and capture.closed


def test_hold_has_explicit_release_not_replacement():
    instance=FakeInstance();capture=FakeCapture(instance)
    session=PracticeCommands(compiler(),instance,capture)
    session.select(next(i for i,e in enumerate(CATALOG) if e['name']=='hold2B'))
    assert session.tick()['can_release']
    session.select(RELEASE);row=session.tick()
    assert not row['busy'] and row['consumed']==(0,)*8


def test_missing_consumption_is_not_faked():
    instance=FakeInstance();capture=SimpleNamespace(drain=lambda:[])
    session=PracticeCommands(compiler(),instance,capture)
    with pytest.raises(RuntimeError,match='No native'):session.tick()


def test_catalog_and_input_labels():
    entries=[i for group in command_groups().values() for i in group]
    assert len(entries)==len(set(entries))==63
    assert sorted(entries)==list(range(63))
    assert key_text((1,1,0,1,0,0,0,0))=='3B'
    assert key_text((0,0,0,0,0,0,0,0))=='5'


@pytest.mark.parametrize('running',[False,True])
def test_detach_preserves_game_and_previous_run_state(running):
    calls=[];instance=AttachedInstance.__new__(AttachedInstance)
    instance.was_running=running
    instance.client=SimpleNamespace(run=lambda:calls.append('run') or 1,
        wait_for_ack=lambda *a,**k:calls.append('ack'),close=lambda:calls.append('close'))
    instance.close()
    assert calls==(['run','ack','close'] if running else ['close'])


def test_read_only_worker_never_pauses_steps_or_consumes_events(tmp_path,monkeypatch):
    import queue,threading,json
    import soku_rl.play.command_panel as panel
    state=FakeInstance().state
    class ReadClient:
        def __init__(self,pid):self.pid=pid;self.closed=False
        def snapshot(self):return SimpleNamespace(game_frame=12,latest=state)
        def close(self):self.closed=True
    clients=[]
    def create(pid):
        client=ReadClient(pid);clients.append(client);return client
    monkeypatch.setattr(panel,'BridgeClient',create)
    requests=queue.Queue();updates=queue.Queue();stop=threading.Event()
    requests.put(dict(kind='attach',pid=1234))
    thread=threading.Thread(target=panel.worker,args=(requests,updates,stop,tmp_path));thread.start()
    for _ in range(8):
        kind,row=updates.get(timeout=3)
        if kind=='frame':break
    assert kind=='frame' and row['consumed'] is None and not row['controlled']
    stop.set();thread.join(timeout=3);assert not thread.is_alive()
    assert clients[0].closed
    result=json.loads((tmp_path/'session.json').read_text())
    assert result['status']=='PASS' and not result['game_started'] and not result['game_terminated']


def test_other_panel_cannot_claim_same_pid():
    from soku_rl.play.command_panel import InputOwnership
    first=InputOwnership(987654321)
    try:
        with pytest.raises(RuntimeError,match='Another command panel'):InputOwnership(987654321)
    finally:first.close()
    second=InputOwnership(987654321);second.close()


def test_realtime_clicks_enqueue_even_while_previous_program_runs():
    from soku_rl.play.command_panel import RealtimeCommands
    instance=FakeInstance();calls=[]
    realtime=SimpleNamespace(enqueue=lambda program,facing,**kw:calls.append((program,facing,kw)) or len(calls),
        release_active=lambda:calls.append('release'))
    client=SimpleNamespace(snapshot=lambda:SimpleNamespace(latest=instance.state))
    session=RealtimeCommands(compiler(),client,None,realtime,None)
    skill=INDEX['623B']
    session.select(skill);session.select(skill)
    assert len(calls)==2 and calls[0]==calls[1]
    with pytest.raises(ValueError):session.select(RELEASE)
    assert calls[0][2]==dict(replace_movement=True)


def test_realtime_close_only_stops_injection_never_pauses_or_steps():
    from soku_rl.play.command_panel import RealtimeCommands
    calls=[]
    obj=lambda label:SimpleNamespace(close=lambda:calls.append(label))
    realtime=obj('mapping');realtime.stop=lambda:calls.append('stop')
    session=RealtimeCommands(None,obj('bridge'),obj('capture'),realtime,obj('guard'))
    session.close();assert calls==['stop','mapping','capture','bridge','guard']


def test_stop_discards_not_yet_sent_panel_clicks():
    import queue
    from soku_rl.play.command_panel import CommandPanel
    panel=CommandPanel.__new__(CommandPanel)
    panel.requests=queue.Queue(maxsize=128);panel.pending=True;panel.closing=False
    panel.requests.put(dict(kind='command',command=1));panel.requests.put(dict(kind='command',command=2))
    panel.request(dict(kind='stop'))
    assert panel.requests.get_nowait()==dict(kind='stop') and panel.requests.empty()


@pytest.mark.parametrize('name',['623holdB','22holdB','236holdC','hold2B'])
def test_panel_holds_have_explicit_finite_tail_and_release(name):
    from soku_rl.play.command_panel import panel_program
    entry=next(e for e in CATALOG if e['name']==name)
    source=compiler();program=panel_program(source,entry,12)
    assert program[-2].frames==12 and program[-1].direction==5
    assert program[-1].buttons=='' and program[-1].frames==1
    assert all(s.frames<10000 for s in program)
    if entry['kind']=='source_hold':
        original=source.program(entry)
        assert original[-1].frames==10000  # The training contract is untouched.
        assert program[:-2]==original[:-1]


def test_all_panel_hold_recipes_terminate_without_native_acceptance():
    from soku_rl.play.command_panel import panel_program
    from sokurl_platform.command_input import CommandPlayer
    source=compiler()
    entries=[e for e in CATALOG if e['kind'] in ('hold','source_hold')]
    assert len(entries)==37
    for entry in entries:
        program=panel_program(source,entry,3);player=CommandPlayer(program)
        duration=sum(s.frames for s in program)
        for frame in range(duration):player.next(frame,1,segment=1,state={'action':0})
        assert player.done,entry['name']
        assert not player.feedback  # No ACCEPTED signal needed to end the input.


def test_fixed_hold_then_5b_enqueues_finite_inputs_without_replacement():
    from soku_rl.play.command_panel import RealtimeCommands
    from sokurl_platform.command_input import CommandPlayer
    instance=FakeInstance();programs=[]
    realtime=SimpleNamespace(enqueue=lambda program,facing,**kw:programs.append(program) or len(programs))
    client=SimpleNamespace(snapshot=lambda:SimpleNamespace(latest=instance.state))
    session=RealtimeCommands(compiler(),client,None,realtime,None)
    for name in ('236holdB_24','5B'):
        session.select(INDEX[name])
    frame=0
    for program in programs:
        player=CommandPlayer(program)
        for _ in range(sum(s.frames for s in program)):
            player.next(frame,1,segment=1,state={'action':0});frame+=1
        assert player.done
    assert frame<40 and len(programs)==2


def test_nonhold_programs_and_immutable_queued_tail():
    from soku_rl.play.command_panel import panel_program
    source=compiler();normal=next(e for e in CATALOG if e['name']=='623B')
    assert panel_program(source,normal,30)==tuple(source.program(normal))
    hold=next(e for e in CATALOG if e['name']=='623holdB')
    first=panel_program(source,hold,30);second=panel_program(source,hold,2)
    assert first[-2].frames==30 and second[-2].frames==2


@pytest.mark.parametrize('duration',[0,601,True,1.5,'30'])
def test_bad_hold_duration_is_rejected_without_enqueuing(duration):
    from soku_rl.play.command_panel import panel_program
    with pytest.raises(ValueError,match='Hold tail'):
        panel_program(None,next(e for e in CATALOG if e['kind']=='hold'),duration)
