"""Actual 155-choice controller, 4F choices and 1F native execution."""
import gzip
import hashlib
import json

from sokurl_platform.command_input import CommandPlayer, NEUTRAL
from soku_rl.env.encoding import decode_action
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.rl.intent_commands import IntentController
from probe_action_opportunities import ROOT, program, save
from opportunity_window_trials import first_window, stable, TARGETS


def run_controller(probe,out,report):
    package=ScriptPackage(ROOT/'third_party/th123_ai/package/th123ai/script',
                          ROOT/'third_party/th123_ai/source/th123_ai/api.ai')
    compiler=SourceCommandCompiler(package)
    catalog=IntentController(compiler).catalog;names={e['name']:i for i,e in enumerate(catalog)}
    report.update(status='RUNNING_CONTROLLER',results=[],executor='UNCHANGED_INTENT_CONTROLLER_155')
    # Per-character exact flag-4 and flag, both represented as a 4F decision
    # grid anchored at submission; CONTINUE at every subsequent 4F boundary.
    tasks=[('5A','hit','5A'),('5A','block','5B'),('5A','hit','2B'),
           ('5B','whiff','5C'),('5B','whiff','22B'),('5B','whiff','623B'),
           ('5C','whiff','5B')]
    baseline=ROOT/'rl/runs/action-opportunities-20261020/windows2/run'
    index=0
    for source,condition,next_command in tasks:
        with gzip.open(baseline/f'baseline-{source}-{condition}.json.gz','rt') as f:base=json.load(f)
        for delta in (-4,0):
            ages=[first_window(r)+delta for r in base]
            probe.reset();probe.place(condition,source)
            defender=(1,1,0,0,0,0,0,0) if condition=='block' else NEUTRAL
            states=probe.snapshot();players=[CommandPlayer(program(source)) for _ in (0,1)]
            controllers=[IntentController(compiler) for _ in (0,1)]
            rows=[dict(character=s['character'],source=source,condition=condition,successor=next_command,
                delta=delta,submit_age=age,states=[s],events=[],submitted=[],decisions=[],start=s['frame'])
                for s,age in zip(states,ages)]
            for tick in range(100):
                keys=[]
                for i,(s,row,controller) in enumerate(zip(states,rows,controllers)):
                    if tick<ages[i]:values=players[i].next(s['frame'],s['facing'],segment=s['segment'])
                    else:
                        if (tick-ages[i])%4==0:
                            choice=names[next_command] if tick==ages[i] else names['CONTINUE']
                            controller.select(choice,s)
                            row['decisions'].append(dict(frame=s['frame'],choice=choice,name=catalog[choice]['name']))
                        values=tuple(decode_action(controller.tick(s)).inputs)
                    row['submitted'].append(list(values));keys.append(values)
                states,events=probe.step(keys,[defender,defender])
                for i,row in enumerate(rows):
                    row['states'].append(states[i]);row['events'].extend(events[i])
                    if tick>=ages[i]:controllers[i].observe(events[i],0,states[i])
            for row,b,controller,age in zip(rows,base,controllers,ages):
                if [stable(s) for s in row['states'][:age+1]]!=[stable(s) for s in b['states'][:age+1]]:
                    raise RuntimeError('controller trial prefix differs from baseline')
                transitions=[e for e in row['events'] if e['kind']=='ACTION_TRANSITION'
                    and e['attacker_seat']==0 and e['frame']>row['start']+age
                    and e['action_after'] in TARGETS[next_command] and e['action_before']!=e['action_after']]
                if next_command=='22B' and row['character']!=1:transitions=[]
                accepted=transitions[0] if transitions else None
                row['controller_attempts']=controller.attempts
                report['results'].append(dict(character=row['character'],source=source,condition=condition,
                    successor=next_command,window_delta=delta,submit_age=age,
                    accepted_action=accepted['action_after'] if accepted else None,
                    accepted_age=accepted['frame']-row['start'] if accepted else None,
                    prefix_equal=True,choices_every_4f=True,file=f'controller-{index:03d}.json.gz'))
            with gzip.open(out/f'controller-{index:03d}.json.gz','wt') as f:json.dump(rows,f)
            index+=1;save(out/'report.json',report)
            print(json.dumps(report['results'][-2:]),flush=True)
    report['status']='COMPLETE_NATIVE_CONTROLLER_TRIALS_NOT_COMPLETE_ACTION_COVERAGE'
    report['source_helper_sha256']=hashlib.sha256(package.files['function_command.txt']).hexdigest()
