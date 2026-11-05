"""Finite existing-interface command acceptance gate. No unknown timing sweep."""
import argparse
import json
import os
import re
import time
from pathlib import Path
import numpy as np
from probe_action_opportunities import Probe
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.policy.action63 import ACTIONS,HOLDS,INDEX,character_mask,Action63Compiler,contract
from soku_rl.rl.action63 import Action63Controller
from soku_rl.env.encoding import decode_action
from soku_rl.env.intent_acceptance import COMMON,MOTION_SHIFTS
from sokurl_platform.command_input import CommandPlayer,compile_commands,NEUTRAL


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=Path(os.environ['SOKURL_PROJECT_ROOT'])
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(root/'rl/runs'):raise ValueError('Fresh project-local output required')
    out.mkdir(parents=True)
    os.environ.update(SOKURL_COMBAT_EVENTS='1',SOKURL_NATIVE_INPUT_COUNTERS='1',SOKURL_FRESH_RESET='1',
        SOKURL_HEADLESS_RENDER='1',SOKURL_UNLIMITED_PACING='1',SOKURL_MUTE_AUDIO='1',
        SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMPACT_FAST='0',SOKURL_REPLAY_INPUT_CAPTURE='0')
    source=SourceCommandCompiler(ScriptPackage(root/'third_party/th123_ai/package/th123ai/script',
        root/'third_party/th123_ai/source/th123_ai/api.ai'))
    probe=Probe();report=dict(status='RUNNING',contract=contract(),cases=[],training_updates=0)
    started=time.monotonic()
    try:
        probe.launch()
        for index,name in enumerate(ACTIONS):
            probe.reset();probe.place('hit' if name=='4A' else 'whiff',name)
            current=probe.snapshot()
            air=[name=='8A' or name in ('1D','2D','3D') or
                 (s['character']==1 and name=='hold2A_24') or
                 (s['character']==0 and name in ('hold2B_24','hold2C_24')) for s in current]
            if any(air):
                prep=[CommandPlayer(compile_commands('8 (12)')) if flag else None for flag in air]
                for _ in range(16):
                    current,_=probe.step([p.next(s['frame'],s['facing'],segment=s['segment']) if p else NEUTRAL
                        for p,s in zip(prep,current)],[NEUTRAL]*2)
            controllers=[Action63Controller(source) for _ in current]
            enabled=[bool(character_mask(s['character'])[index]) for s in current]
            for c,s,valid in zip(controllers,current,enabled):
                if valid:c.select(index,s)
            initial=current;events_by_lane=[[],[]];actions=[set(),set()];consumed=[[],[]]
            total=max(sum(x.frames for x in c.execution.player.queue) if c.execution else 0 for c in controllers)
            for _ in range(total+5):
                keys=[decode_action(c.tick(s)).inputs if valid else NEUTRAL for c,s,valid in zip(controllers,current,enabled)]
                following,events=probe.step(keys,[NEUTRAL]*2)
                for lane,(c,valid) in enumerate(zip(controllers,enabled)):
                    events_by_lane[lane].extend(events[lane]);actions[lane].add(following[lane]['action'])
                    samples=[e for e in events[lane] if e['kind']=='NATIVE_INPUT_SAMPLE' and e.get('attacker_seat')==0]
                    if not samples:raise RuntimeError('Missing native input-consumption evidence')
                    for sample in samples:
                        actual=tuple(int(np.sign(v)) if j<2 else int(v>0) for j,v in enumerate(sample['native_inputs_before']))
                        if actual!=keys[lane]:raise RuntimeError('Submitted/consumed input mismatch')
                    consumed[lane].append(keys[lane])
                    if valid:c.observe(events[lane],0,following[lane])
                current=following
            for lane,(s,valid) in enumerate(zip(initial,enabled)):
                if not valid:continue
                base=name.split('_')[0].removeprefix('hold').replace('hold','')
                accepted=[e for e in events_by_lane[lane] if e['kind']=='ACTION_TRANSITION' and e.get('attacker_seat')==0 and e.get('accepted')]
                skill=re.fullmatch(r'(236|623|214|421|22)([BC])',base)
                expected=None
                if skill:
                    bit=1<<(MOTION_SHIFTS[skill[1]]+'ABCD'.index(skill[2]))
                    ok=any(e['action_after']>=500 and (e.get('command_combination_before') or 0)&bit for e in accepted)
                    proof='DEFAULT_LV0_NATIVE_SKILL_ACTION_AND_BUTTON_SPECIFIC_MOTION'
                elif base in ('66A','66B','66C'):
                    expected={'66A':[305],'66B':[408],'66C':[418]}[base]
                    ok=bool(set(expected)&actions[lane]);proof='SOKULIB_DASH_ATTACK_ACTION'
                elif base in COMMON or base=='4A':
                    expected=list(COMMON.get(base,(300,330)))
                    ok=bool(set(expected)&actions[lane]);proof='SOKULIB_COMMON_ATTACK_ACTION'
                else:
                    expected=({'1move':[1,2],'2move':[1,2],'3move':[1,2],'4move':[5],'5move':[0],
                        '6move':[4],'7move':[8],'8move':[6],'9move':[7],
                        '1D':[214],'2D':[214],'3D':[214],'4D':[201],'6D':[200],
                        '7D':[210],'8D':[208],'9D':[209]})[base]
                    ok=bool(set(expected)&actions[lane]);proof='SOKULIB_MOVEMENT_ACTION'
                row=dict(name=name,index=index,character=s['character'],air_fixture=air[lane],
                    status='PASS' if ok else 'FAIL_NATIVE_RESPONSE',proof=proof,expected=expected,
                    actions=sorted(actions[lane]),input_program_ended=controllers[lane].execution is None,
                    consumed_keys=consumed[lane],accepted=[dict(action=e['action_after'],motion=e.get('command_combination_before')) for e in accepted])
                if not row['input_program_ended']:row['status']='FAIL_INPUT_NOT_TERMINATED'
                report['cases'].append(row)
            (out/'progress.json').write_text(json.dumps(dict(completed=index+1,total=63,latest=name)),encoding='utf-8')
        failed=[r for r in report['cases'] if r['status']!='PASS']
        report.update(status='BLOCKED_NATIVE_COMMAND_GATE' if failed else 'PASS_ALL_ENABLED_COMMANDS',
            failures=[dict(name=r['name'],character=r['character'],status=r['status']) for r in failed],
            enabled_cases=len(report['cases']))
    except BaseException as error:
        report.update(status='FAIL',error=repr(error));raise
    finally:
        probe.close();report.update(seconds=time.monotonic()-started,frames=probe.total_frames)
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if report['status']!='PASS_ALL_ENABLED_COMMANDS':raise RuntimeError('BLOCKED: native command acceptance gate failed; no training')


if __name__=='__main__':main()
