import json
import pytest
from soku_rl.rl.source_stream import SourceWriter,source_rows,load_prefix
from soku_rl.rl.source_stream import atomic_json
from collect_pool_ko import assignments,ko_terminal,owned_game_pid,remaining_assignments,reset_source,verified_game
from soku_rl.rl.state_pool import candidates


def test_chunks_cover_every_input_without_holding_whole_game(tmp_path):
    folder=tmp_path/'source';writer=SourceWriter(folder,dict(frame=0,digest='zero'),chunk_size=2)
    for f in range(5):writer.append(dict(frame=f,proposed=[1,2]),dict(frame=f+1,digest=str(f+1)))
    assert len(writer.pending)==1 and len(writer.chunks)==2
    writer.finish('PASS_NATIVE_KO')
    rows=list(source_rows(folder));assert len(rows)==5
    assert [r['record']['frame'] for r in rows]==list(range(5))
    prefix=load_prefix(folder,3)
    assert len(prefix['records'])==3 and len(prefix['references'])==4
    assert prefix['references'][0]['digest']=='zero'
    assert prefix['references'][-1]['frame']==3
    assert load_prefix(folder,0)['records']==[]
    with pytest.raises(ValueError):load_prefix(folder,6)


def test_changed_chunk_is_rejected(tmp_path):
    folder=tmp_path/'source';w=SourceWriter(folder,dict(frame=0),chunk_size=1)
    w.append(dict(frame=0),dict(frame=1));w.finish('PASS_NATIVE_KO')
    (folder/'chunk-000000.pkl.gz').write_bytes(b'bad')
    with pytest.raises(RuntimeError,match='changed'):list(source_rows(folder))


def test_chunk_cannot_skip_frame(tmp_path):
    w=SourceWriter(tmp_path/'s',dict(frame=0))
    with pytest.raises(ValueError,match='Consecutive'):w.append(dict(frame=1),dict(frame=2))


def test_six_partitions_cover_exactly1000_disjoint_games():
    groups=[assignments(1000,6,s) for s in range(6)]
    assert [len(g) for g in groups]==[167,167,167,167,166,166]
    flat=[i for g in groups for i in g]
    assert len(set(flat))==1000 and sorted(flat)==list(range(1000))


def test_only_real_ko_counts_as_complete():
    assert not ko_terminal({'p0':False,'p1':False},{'p0':False,'p1':False},[5000,6000])
    assert ko_terminal({'p0':True,'p1':True},{'p0':False,'p1':False},[0,6000])
    with pytest.raises(RuntimeError,match='Truncation'):
        ko_terminal({'p0':False},{'p0':True},[5000,5000])
    with pytest.raises(RuntimeError,match='without native KO'):
        ko_terminal({'p0':True},{'p0':False},[5000,5000])


def test_pid_comes_from_backend_status_not_episode_info():
    from types import SimpleNamespace
    calls=[]
    def request(operation,payload):
        calls.append((operation,payload));return {0:{'pid':123}}
    assert owned_game_pid(SimpleNamespace(request=request))==123
    assert calls==[('status',[0])]


def test_candidate_frames_remain_absolute_in_stream_chunks():
    row=dict(frame=900,events=[dict(kind='ACTION_TRANSITION',accepted=True,action_after=400,
        attacker_seat=0,frame=901)],states=[dict(action=400,hitstop=0)]*2)
    assert candidates([row],'g','train')==[]
    nodes=candidates([row],'g','train',end_frame=1000)
    assert {n['frame'] for n in nodes}=={889,897,901,905,913}


def test_resume_partitions_only_missing_ids_without_recounting():
    completed={0,1,2,3,4,5,7,11}
    groups=[remaining_assignments(1000,6,s,completed) for s in range(6)]
    flat=[i for group in groups for i in group]
    assert len(flat)==992 and len(set(flat))==992
    assert set(flat).isdisjoint(completed)
    assert set(flat)|completed==set(range(1000))


def test_source_reset_reuses_session_and_reports_pid_change_explicitly():
    from types import SimpleNamespace
    calls=[];pid=[123]
    raw=SimpleNamespace(seed=lambda seed:calls.append(('seed',seed)),reset=lambda:calls.append(('reset',)))
    backend=SimpleNamespace(request=lambda *args:{0:{'pid':pid[0]}})
    first=reset_source(raw,backend,7)
    second=reset_source(raw,backend,8,first['game_pid'])
    assert first['reset_method']=='INITIAL_LAUNCH'
    assert second['reset_method']=='FAST_RESET_SAME_PID' and second['previous_game_pid']==123
    pid[0]=456
    recovered=reset_source(raw,backend,9,second['game_pid'])
    assert recovered['reset_method']=='PLATFORM_RESET_RECOVERY_RESTART'
    assert calls==[('seed',7),('reset',),('seed',8),('reset',),('seed',9),('reset',)]


def test_resume_requires_complete_hash_bound_native_ko(tmp_path):
    import hashlib
    source=tmp_path/'source';writer=SourceWriter(source,dict(frame=0),chunk_size=1)
    writer.append(dict(frame=0),dict(frame=1))
    terminal=dict(terminated=True,truncated=False,hp=[0,1000],frame=1)
    writer.finish('PASS_NATIVE_KO',terminal=terminal)
    game=dict(game_id='marisa-mirror-000007',god_seed=17+7*1009,frames=1,terminal=terminal,
        stream_sha256=hashlib.sha256((source/'stream.json').read_bytes()).hexdigest())
    (tmp_path/'pool-game.json').write_text(json.dumps(dict(game=game,nodes=[])))
    progress=tmp_path/'progress.json';progress.write_text(json.dumps(dict(status='PASS_NATIVE_KO')))
    assert verified_game(tmp_path,7,17)[0]['game']==game
    with pytest.raises(RuntimeError,match='Invalid completed'):verified_game(tmp_path,7,18)
    progress.write_text(json.dumps(dict(status='BLOCKED')))
    with pytest.raises(RuntimeError,match='Invalid completed'):verified_game(tmp_path,7,17)
    progress.write_text(json.dumps(dict(status='PASS_NATIVE_KO')))
    (source/'chunk-000000.pkl.gz').write_bytes(b'changed')
    with pytest.raises(RuntimeError,match='chunk changed'):verified_game(tmp_path,7,17)


def test_atomic_progress_recovers_transient_windows_replace_denial(tmp_path,monkeypatch,capsys):
    from pathlib import Path
    original=Path.replace;calls=[]
    def replace(source,target):
        calls.append(str(target))
        if len(calls)<3:raise PermissionError(13,'temporarily held by a reader')
        return original(source,target)
    monkeypatch.setattr(Path,'replace',replace)
    path=tmp_path/'progress.json'
    atomic_json(path,dict(frames=256),attempts=4,delay=0)
    assert json.loads(path.read_text())==dict(frames=256)
    assert len(calls)==3 and not path.with_suffix('.pending.json').exists()
    assert 'JSON_REPLACE_RETRY recovered attempts=3' in capsys.readouterr().err


def test_atomic_progress_permanent_denial_fails_without_overwriting_evidence(tmp_path,monkeypatch):
    from pathlib import Path
    path=tmp_path/'progress.json';path.write_text('{"frames": 0}')
    calls=[]
    def deny(source,target):
        calls.append(str(target));raise PermissionError(13,'permanent denial')
    monkeypatch.setattr(Path,'replace',deny)
    with pytest.raises(PermissionError):atomic_json(path,dict(frames=256),attempts=3,delay=0)
    assert len(calls)==3 and json.loads(path.read_text())==dict(frames=0)
    assert json.loads(path.with_suffix('.pending.json').read_text())==dict(frames=256)
