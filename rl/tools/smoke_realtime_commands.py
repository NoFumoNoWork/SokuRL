"""Bounded existing-command verification; own game only, no new rule measurement."""
import argparse
import json
import os
import time
from pathlib import Path
from sokurl_platform import sokurl
from sokurl_platform.bridge_shared import BridgeClient
from sokurl_platform.combat_capture import CombatCaptureClient
from sokurl_platform.command_input import Keys
from sokurl_platform.realtime_input import RealtimeInputClient
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.policy.god.command_intents import SourceCommandCompiler,intent_catalog
from soku_rl.play.command_panel import RealtimeCommands


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    root=Path(os.environ['SOKURL_PROJECT_ROOT'])
    compiler=SourceCommandCompiler(ScriptPackage(root/'third_party/th123_ai/package/th123ai/script',
        root/'third_party/th123_ai/source/th123_ai/api.ai'))
    os.environ['SOKURL_NATIVE_INPUT_COUNTERS']='1'
    os.environ['SOKURL_COMBAT_EVENTS']='1'
    process=client=capture=realtime=None;events=[];report={'status':'RUNNING'}
    def drain():
        result=capture.drain();events.extend(result)
        with (args.output/'events.jsonl').open('a',encoding='utf-8') as log:
            for e in result:log.write(json.dumps(e)+'\n')
        return result
    def until(condition,timeout=5,heartbeat=True):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            drain()
            if heartbeat:realtime.snapshot()
            if condition():return
            time.sleep(.005)
        raise TimeoutError('Realtime validation boundary not reached')
    try:
        process=sokurl._launch_vs_from_title(40,headless=True,seed=1732,pause_at_start=True,
            characters=(1,0),cards_disabled=True)
        client=BridgeClient(process.pid);capture=CombatCaptureClient(process.pid)
        deadline=time.monotonic()+10
        while not client.snapshot().in_gameplay:
            if time.monotonic()>deadline:raise TimeoutError('Gameplay not ready')
            time.sleep(.01)
        # Existing settled fixture, not a production delay or automatic fallback.
        for _ in range(6):
            before=client.snapshot().game_frame
            seq=client.step(100);client.wait_for_ack(seq)
            while client.snapshot().game_frame<before+100:
                drain();time.sleep(.002)
            drain()
        report['legacy_step_frame']=client.snapshot().game_frame
        seq=client.run();client.wait_for_ack(seq)
        realtime=RealtimeInputClient(process.pid);realtime.enable()
        start=client.snapshot().game_frame
        # Native advance must continue with no Python Step calls.
        until(lambda:client.snapshot().game_frame>=start+8)
        entry=next(e for e in intent_catalog() if e['name']=='623B')
        program=(Keys(5,'',20,1),*compiler.program(entry))
        facing=int(client.snapshot().latest.p1.facing)
        first=realtime.enqueue(program,facing);second=realtime.enqueue(compiler.program(entry),facing)
        until(lambda:realtime.snapshot()['completed']==second)
        samples=[e for e in events if e['kind']=='NATIVE_INPUT_SAMPLE' and e.get('attacker_seat')==0]
        normalized=[tuple((int(v>0)-int(v<0)) if i<2 else int(v>0) for i,v in
            enumerate(e['native_inputs_before'])) for e in samples]
        from sokurl_platform.realtime_input import encode_program
        expected=[]
        for stages in (program,compiler.program(entry)):
            packet=encode_program(stages,1,facing)
            for s in packet.stages[:packet.count]:expected.extend([tuple(s.keys)]*s.frames)
        starts=[i for i in range(len(normalized)-len(expected)+1) if normalized[i:i+len(expected)]==expected]
        assert starts,'Queued key streams were not consumed in exact contiguous FIFO order'
        accepted=[e for e in events if e['kind']=='ACTION_TRANSITION' and e.get('attacker_seat')==0
            and e.get('accepted') and e.get('action_after')==520]
        assert accepted,'Known settled Marisa 623B -> 520 regression failed'
        assert client.snapshot().run_state_name=='RUNNING'
        panel_session=RealtimeCommands(compiler,client,capture,realtime,None)
        from soku_rl.policy.action63 import INDEX
        panel_session.select(INDEX['5B'])
        panel_id=realtime.serial
        until(lambda:realtime.snapshot()['completed']==panel_id)
        panel_row=panel_session.tick();events.extend(panel_row['events'])
        assert panel_row['controlled'] and client.snapshot().run_state_name=='RUNNING'
        # Clear pending must not cancel the active hold; release must finish it.
        hold=realtime.enqueue([Keys(2,'B',10000,1)],facing)
        until(lambda:realtime.snapshot()['active']==hold)
        queued=realtime.enqueue(compiler.program(entry),facing)
        realtime.clear_pending();assert realtime.snapshot()['pending']==0
        assert realtime.snapshot()['active']==hold
        realtime.release_active();until(lambda:realtime.snapshot()['active']==0)
        # A dead client cannot leave a 10000F input stuck down.
        realtime.enqueue([Keys(2,'B',10000,1)],facing)
        until(lambda:realtime.snapshot()['active']!=0)
        until(lambda:not realtime.block.enabled,timeout=4.5,heartbeat=False)
        assert client.snapshot().run_state_name=='RUNNING'
        seq=client.pause();client.wait_for_ack(seq)
        before=client.snapshot().game_frame
        seq=client.step_with_inputs((0,)*8,(0,)*8);client.wait_for_ack(seq)
        deadline=time.monotonic()+3
        while client.snapshot().game_frame!=before+1:
            if time.monotonic()>deadline:raise TimeoutError('Legacy Step regression failed')
        report.update(status='PASS',pid=process.pid,fifo_ids=[first,second],cancelled_pending=queued,
            exact_fifo_frames=len(expected),native_skill_acceptances=len(accepted),
            realtime_kept_running=True,watchdog_release=True,legacy_step_after=True,
            real_panel_session_queue=True)
    except BaseException as error:
        report.update(status='FAIL',error=repr(error));raise
    finally:
        if realtime:
            try:realtime.stop()
            finally:realtime.close()
        if capture:capture.close()
        if client:client.close()
        if process and process.is_running():sokurl.shutdown(5,process.pid)
        (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
