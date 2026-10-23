"""Panel control and display contracts; native smoke is separately required."""
from types import SimpleNamespace
import os
from pathlib import Path
import pytest
from soku_rl.play.command_panel import PracticeCommands,AttachedInstance,key_text,command_groups,CATALOG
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
    assert len(entries)==len(set(entries))==153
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
