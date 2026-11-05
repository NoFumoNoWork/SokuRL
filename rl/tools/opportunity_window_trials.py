"""Controlled command-window experiments; no native readers or legal masks."""
import gzip
import hashlib
import json

from sokurl_platform.command_input import Keys
from probe_action_opportunities import program, save


TARGETS={'5A':{300,301,304,305,306,307,308,320,321,322,323,324,325},
         '5B':{400,404},'2B':{402,406},'5C':{410,414},'28':{208,211},
         '22B':{540},'623B':{560,520}}


def stable(state):
    return {k:v for k,v in state.items() if k!='segment'}


def first_window(row):
    start=row['command_start']
    entered=False
    for s in row['states'][1:]:
        if s['action']>=300:entered=True
        if entered and s['frame_flags']&(0x20|0x200000) and not s['hitstop']:
            return s['frame']-start
    raise RuntimeError('no structural source window observed')


def analyze(row, baseline):
    age=row['submit_age'];command=row['successor'];start=row['command_start']
    if [stable(s) for s in row['states'][:age+1]] != [stable(s) for s in baseline['states'][:age+1]]:
        raise RuntimeError('pre-submission fixture differs from neutral-followup baseline')
    recipe=program(command,row['recipe_tap'])
    offset=0;button_offsets=[]
    for stage in recipe:
        if not isinstance(stage,Keys):raise RuntimeError('explicit finite command required')
        if stage.buttons:button_offsets.extend(range(offset,offset+stage.frames))
        offset+=stage.frames
    transitions=[e for e in row['events'] if e['kind']=='ACTION_TRANSITION'
        and e['attacker_seat']==0 and e['frame']>row['actual_submission']
        and e['action_after'] in TARGETS[command]]
    # A source-to-idle return is not a successor acceptance. For repeated A,
    # require a real action transition away from the submitted source action.
    transitions=[e for e in transitions if e['action_after']!=e['action_before']]
    if command=='22B' and row['character']!=1:transitions=[]
    entry=next(s for s in baseline['states'][1:] if s['action']>=300)
    recovery=next((s['frame'] for s in baseline['states']
        if s['frame']>entry['frame'] and s['action']<300),None)
    event=transitions[0] if transitions else None
    accepted=event['frame'] if event else None
    classification='NO_ACCEPTANCE_OBSERVED'
    if event:
        classification='TRANSITION_BEFORE_BASELINE_RECOVERY' if recovery and accepted<recovery else 'RECOVERY_OR_DELAYED_TRANSITION'
        # Button release before acceptance supports delayed acceptance, but is
        # not sufficient to prove which original buffer or motion matcher fired.
        if button_offsets and accepted>row['actual_submission']+max(button_offsets)+1:
            classification+='__AFTER_BUTTON_RELEASE_BUFFER_MECHANISM_UNRESOLVED'
    feedback=sorted({e['hit_or_block'] for e in row['contacts'] if e['frame']<=row['actual_submission']})
    return dict(character=row['character'],source=row['source'],condition_requested=row['condition_requested'],
        feedback_before_submission=feedback or ['NO_CONTACT_YET'],successor=command,
        source_action=row['submission_state']['action'],sequence=row['submission_state']['sequence'],
        pose=row['submission_state']['subsequence'],flags=row['submission_state']['frame_flags'],
        hitstop=row['submission_state']['hitstop'],submit_age=age,recipe_tap=row['recipe_tap'],
        command_frames=offset,first_button_offset=button_offsets[0] if button_offsets else None,
        structural_window_age=first_window(baseline),baseline_recovery_age=recovery-start if recovery else None,
        accepted_age=accepted-start if event else None,accepted_action=event['action_after'] if event else None,
        native_transition_accepted_marker=event.get('accepted') if event else None,
        classification=classification,outcome='OBSERVED_EXPECTED_ACTION_TRANSITION' if event else 'NO_ACCEPTANCE_OBSERVED',
        prefix_equal=True,states_sha256=row['states_sha256'])


def run_windows(probe,out,report):
    pairs=[('5A',c,n) for c in ('whiff','hit','block') for n in ('5A','5B','2B')]
    pairs += [('5B','whiff',n) for n in ('5C','28','22B','623B')]
    pairs += [('5C','whiff',n) for n in ('28','5B')]+[('2B','whiff','5C')]
    baselines={};report.update(status='RUNNING_WINDOWS',results=[],window_definition='FIRST_NONSTOP_CANCEL_OR_HJ_FLAG_NOT_CANDIDATE_LEGALITY')
    def persist(name,rows):
        path=out/name
        with gzip.open(path,'wt',encoding='utf-8') as f:json.dump(rows,f)
        return hashlib.sha256(path.read_bytes()).hexdigest()
    for source,condition,_ in pairs:
        if (source,condition) in baselines:continue
        rows=probe.trial(source,condition,horizon=150)
        name=f'baseline-{source}-{condition}.json.gz'
        sha=persist(name,rows);baselines[source,condition]=rows
        report['cases'].append(dict(file=name,sha256=sha,source=source,condition=condition))
    # Verify batching neutral warmup preserved the earlier 1F preflight fixture.
    old=out.parents[1]/'baseline1/run/baseline-000-5A-whiff.json.gz'
    with gzip.open(old,'rt',encoding='utf-8') as f:previous=json.load(f)
    for a,b in zip(previous,baselines['5A','whiff']):
        if [stable(s) for s in a['states']] != [stable(s) for s in b['states']]:
            raise RuntimeError('batched neutral warmup differs from established 1F baseline')
    report['neutral_warmup_equivalence']='PASS_ALL_151_PROJECTED_STATES_BOTH_CHARACTERS'
    trial=0
    for source,condition,successor in pairs:
        base=baselines[source,condition]
        windows=[first_window(r) for r in base]
        # Both character-specific flag boundaries, -4F plus adjacent boundaries.
        ages=sorted({max(3,w+d) for w in windows for d in (-5,-4,-3,-1,0,1)})
        for tap in ((1,2) if successor in ('2B','28','22B','623B') else (2,)):
            for age in ages:
                rows=probe.trial(source,condition,successor,age,tap,horizon=max(100,age+45))
                name=f'trial-{trial:04d}.json.gz';sha=persist(name,rows)
                for row,b in zip(rows,base):
                    result=analyze(row,b);result.update(file=name,sha256=sha)
                    report['results'].append(result)
                trial+=1;save(out/'report.json',report)
                print(json.dumps(dict(trial=trial,source=source,condition=condition,successor=successor,age=age,tap=tap,
                    accepted=[r['accepted_action'] for r in report['results'][-2:]])),flush=True)
    report.update(status='COMPLETE_FLAG_WINDOW_EXPERIMENT_NOT_COMPLETE_LEGALITY',trial_pairs=trial,
        limitations=['Flag boundary is not a per-successor earliest legal boundary.',
        'Accepted marker is lineage attribution, not sole proof of native setAction success.',
        'Projection equality does not establish equality of all hidden engine state.',
        'Only default skills, Clear, cards disabled, fixed seed and one facing tested.'])
