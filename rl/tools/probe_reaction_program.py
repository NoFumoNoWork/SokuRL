"""Bounded reproduction of pre-existing reaction input truncation."""
import argparse,json,os,time
from pathlib import Path
from event_bc import private_game
from soku_rl.rl.action63 import Action63Controller
from soku_rl.policy.action63 import INDEX
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.env.encoding import decode_action
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_stream import atomic_json
from sokurl_platform.command_input import CommandPlayer,compile_commands,NEUTRAL

ROOT=Path(__file__).resolve().parents[2]


def consumed(events,keys):
    for lane in range(len(events)):
        samples=[e for e in events[lane] if e['kind']=='NATIVE_INPUT_SAMPLE' and e['attacker_seat']==0]
        if len(samples)!=1:raise ValueError('One existing native sample per step required')
        actual=tuple(1 if v>0 else -1 if v<0 else 0 for v in samples[0]['native_inputs_before'][:2])+tuple(int(v>0) for v in samples[0]['native_inputs_before'][2:])
        if actual!=tuple(keys[lane]):raise ValueError('Program input not consumed')


def hurt_fixture(probe):
    probe.reset();probe.place('hit','5A');states=probe.snapshot()
    opponents=[CommandPlayer(compile_commands('5A')) for _ in states]
    for _ in range(90):
        other=[p.next(s['frame'], -s['facing'],segment=s['segment']) for p,s in zip(opponents,states)]
        states,events=probe.step([NEUTRAL]*2,other)
        if all(s['hp']<10000 and 50<=s['action']<200 for s in states):return states
    raise RuntimeError('Existing near-5A hurt fixture not reached')


def run_command(probe,source,states,mode,name):
    controllers=[Action63Controller(source,audit_feedback=True,interruption_mode=mode) for _ in states]
    for c,s in zip(controllers,states):c.select(INDEX[name],s)
    length=max(sum(k.frames for k in c.execution.player.queue) for c in controllers)
    first=states;rows=[]
    for _ in range(length+2):
        keys=[decode_action(c.tick(s)).inputs for c,s in zip(controllers,states)]
        following,events=probe.step(keys,[NEUTRAL]*2);consumed(events,keys)
        for c,s,ev in zip(controllers,following,events):c.observe(ev,0,s)
        rows.append(dict(keys=keys,actions=[s['action'] for s in following]))
        states=following
    return dict(mode=mode,command=name,initial=first,expected_program_frames=length,
        attempts=[c.attempts[-1] for c in controllers],rows=rows,remaining=[c.execution is not None for c in controllers]),states


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh local output required')
    import psutil
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):raise RuntimeError('Game already active')
    out.mkdir(parents=True);runtime=out/'game';private_game(ROOT/'rl/runs/event-bc-features-final-20261026/game',runtime)
    dll=runtime/'modules/SokuRLBridge/SokuRLBridge.dll';baseline=sha256(dll)
    os.environ.update(SOKURL_GAME_DIR=str(runtime),TEMP=str(out),TMP=str(out),
        SOKURL_COMBAT_EVENTS='1',SOKURL_NATIVE_INPUT_COUNTERS='1',SOKURL_FRESH_RESET='1',
        SOKURL_HEADLESS_RENDER='1',SOKURL_UNLIMITED_PACING='1',SOKURL_MUTE_AUDIO='1',
        SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMPACT_FAST='0',SOKURL_REPLAY_INPUT_CAPTURE='0')
    from probe_action_opportunities import Probe
    from sokurl_platform import sokurl
    if Path(sokurl.GAME_DIR).resolve()!=runtime.resolve():
        raise RuntimeError('Native launcher imported before private game routing')
    source=SourceCommandCompiler(ScriptPackage(ROOT/'third_party/th123_ai/package/th123ai/script',ROOT/'third_party/th123_ai/source/th123_ai/api.ai'))
    probe=Probe();report=dict(status='RUNNING',cases=[],training_updates=0);started=time.perf_counter()
    try:
        probe.launch()
        for mode in ('legacy_state','reaction_transition_v2'):
            states=hurt_fixture(probe)
            case,states=run_command(probe,source,states,mode,'236B');report['cases'].append(case)
        old,new=report['cases']
        fields=('character','frame','action','sequence','subsequence','elapsed','hp','x','y','facing')
        if any(any(a[k]!=b[k] for k in fields) for a,b in zip(old['initial'],new['initial'])):
            raise ValueError('Legacy/new reproduction start differs')
        if any(x['submitted_frames']!=1 or x['closed_by']!='INTERRUPTED' for x in old['attempts']):
            raise ValueError('Legacy1Ffault not reproduced')
        if any(x['submitted_frames']!=new['expected_program_frames'] or x['closed_by']!='PROGRAM_END' for x in new['attempts']):
            raise ValueError('New finite program did not complete')
        # Reuse the known neutral acceptance fixture; no timing-window scan.
        probe.reset();probe.place('whiff','236B');states=probe.snapshot()
        free,states=run_command(probe,source,states,'reaction_transition_v2','236B');report['cases'].append(free)
        if any(not a['native_action_accepted'] for a in free['attempts']):raise ValueError('Existing free236B acceptance regressed')
        report['status']='PASS_PREEXISTING_REACTION_PROGRAM_REPRODUCTION'
        report['limitation']='Full consumed input is not proof of buffered skill acceptance in hurt state. No recovery-window scan or new timing rule.'
    except BaseException as e:report.update(status='FAIL',error=repr(e));raise
    finally:
        probe.close();report.update(seconds=time.perf_counter()-started,native_frames=probe.total_frames,
            private_dll_restored=sha256(dll)==baseline)
        atomic_json(out/'report.json',report)
    if not report['private_dll_restored']:raise RuntimeError('Private DLL not restored')
    print(dict(status=report['status'],frames=report['native_frames'],seconds=report['seconds']))


if __name__=='__main__':main()
