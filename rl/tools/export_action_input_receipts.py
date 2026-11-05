"""Export existing verified source-command -> consumed-input -> native-action receipts.

Uses recorded native facts and existing dataset associations. Does not infer
exclusive ownership of a particular buffered key or relabel unassociated roots.
"""
from pathlib import Path
import argparse,gzip,json,hashlib
from collections import Counter
from soku_rl.rl.source_stream import SourceChunkReader

ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def input_receipt(label,fact,reader):
    seat=label['seat'];activation=label['native_activation_frame'];receipt=label['receipt']
    require(seat==fact['token'][1],'Native root seat differs from source seat')
    start,end=receipt['start_frame'],receipt['end_frame']
    require(seat in (0,1) and receipt['valid'] is True and 0<=start<end,'Invalid input receipt')
    source=label.get('source_call',label.get('source_operation'))
    require(source is not None,'Missing original source operation')
    require(source['frame']==label['frame'],'Source decision frame differs')
    raw=[reader.row(f)['record'] for f in range(start,max(end,activation))]
    segment=raw[0]['states'][seat]['segment']
    require(all(row['proposal_consumed'][seat] and row['states'][seat]['segment']==segment for row in raw),'Input continuity/consumption differs')
    keys=[tuple(row['consumed'][seat]) for row in raw[:end-start]]
    require(hashlib.sha256(json.dumps(tuple(keys)).encode()).hexdigest()==receipt['input_sha256'],'Consumed input SHA differs')
    events=reader.row(activation-1)['record']['events'];token=fact['token']
    matches=[e for e in events if e['kind']=='ACTION_TRANSITION' and e.get('attacker_seat')==seat and e.get('attack_instance')==token[2] and e.get('action_after')==fact['native_action'] and e.get('accepted') is True]
    require(len(matches)==1,'Native activation identity differs from saved source')
    event=matches[0];require(event['frame']==activation and fact['frame']==activation,'Native frame differs')
    require(event.get('native_input_scope') is not None,'Native input scope absent')
    calls=reader.row(source['frame'])['record']['source_intents'][seat]
    exact=[e for e in calls if e['entry_id']==source['entry_id']]
    require(len(exact)==1 and exact[0]['helper']==source['helper'] and exact[0]['arguments']==source['arguments'],'Original Lua call identity differs')
    runs=[]
    for offset,row in enumerate(raw):
        f=start+offset;k=list(row['consumed'][seat]);face=row['states'][seat]['facing']
        if runs and runs[-1]['keys']==k and runs[-1]['facing']==face:runs[-1]['end_exclusive']=f+1
        else:runs.append(dict(start=f,end_exclusive=f+1,keys=k,facing=face))
    return dict(root=fact['root'],seat=seat,source_decision_frame=source['frame'],source_entry_id=source['entry_id'],source_helper=source['helper'],source_arguments=source['arguments'],source_file=source['source'],source_line=source['line'],command=label.get('command'),acceptable_commands=label['acceptable_commands'],native_action=fact['native_action'],native_activation_frame=activation,native_input_frame=activation-1,activation_delay_frames=activation-source['frame'],source_receipt=receipt,consumed_input_interval=[start,max(end,activation)],input_runs=runs,native_event=event,intervening_source_calls=[dict(frame=row['frame'],entries=row['source_intents'][seat]) for row in raw if row['source_intents'][seat]],association_evidence=label['evidence'],exclusive_buffer_event_attribution=label.get('exclusive_buffer_event_attribution','NOT_ESTABLISHED_BY_THIS_EXPORT'),policy_input='Only pre-decision observation; all acceptance and suffix evidence is diagnostic after the fact')
def recover_missing(fact,reader):
    # Reuse reviewed original Lua helper compiler and existing target mapping.
    # Search source identities, not a nearest-frame tolerance or button guess.
    from event_bc import package
    from soku_rl.policy.god.command_intents import SourceCommandCompiler
    from soku_rl.rl.event_command_receipts import source_name,semantic_candidates,actual_source_receipt,helper_parameter
    from soku_rl.rl.event_dataset import native_target_matches
    class Records:
        def __len__(self):return reader.manifest['frames']
        def __getitem__(self,i):return reader.row(i)['record']
    records=Records();seat=fact['token'][1];F=fact['frame'];compiler=SourceCommandCompiler(package(ROOT/'rl/runs/event-bc-features-final-20261026/effective.yaml'));proposals=[]
    for f in range(F):
        for entry in records[f]['source_intents'][seat]:
            name,_=source_name(entry)
            if name is None:continue
            actions=[a for a in semantic_candidates(entry,name) if native_target_matches(a,dict(action_id=fact['native_action']))]
            if not actions:continue
            receipt=actual_source_receipt(entry,records,seat,compiler)
            if not receipt['valid']:
                # Explicitly verify lost-prefix cases; never pretend all submitted
                # frames reached the game or move the original decision timestamp.
                from soku_rl.env.encoding import decode_action
                try:expected=compiler.frames(entry['helper'],helper_parameter(entry),entry['facing'],entry['is_dir_front'],tuple(entry['requested']))
                except (ValueError,KeyError):continue
                begin=entry['frame']+entry['input_delay'];end=begin+len(expected)
                if not begin<=F-1<end or end>len(records):continue
                actual=[records[k] for k in range(begin,end)]
                if any(tuple(decode_action(row['proposed'][seat]).inputs)!=tuple(keys) for row,keys in zip(actual,expected)):continue
                matches=[row['proposal_consumed'][seat] and tuple(row['consumed'][seat])==tuple(keys) for row,keys in zip(actual,expected)]
                bad=[i for i,ok in enumerate(matches) if not ok]
                if not bad:raise ValueError('Original helper receipt inconsistent with saved stream')
                suffix=bad[-1]+1
                if begin+suffix>F-1 or not any(expected[F-1-begin][2:5]):continue
                keys=tuple(tuple(row['consumed'][seat]) for row in actual[suffix:])
                receipt=dict(valid=True,reason='VERIFIED_ACTUAL_SUFFIX_AFTER_EXPLICIT_LOST_INPUT_PREFIX',start_frame=begin+suffix,end_frame=end,frames=len(keys),input_sha256=hashlib.sha256(json.dumps(keys).encode()).hexdigest(),original_decision_frame=entry['frame'],original_helper_receipt_failure=receipt,source_program_start=begin,source_program_end=end,program_comparison=[dict(frame=begin+i,expected=list(expected[i]),proposed=list(decode_action(row['proposed'][seat]).inputs),consumed=list(row['consumed'][seat]),proposal_consumed=row['proposal_consumed'][seat]) for i,row in enumerate(actual)])
            if not receipt['start_frame']<=F-1<receipt['end_frame']:continue
            from soku_rl.policy.action63 import ACTIONS
            proposals.append(dict(seat=seat,frame=f,source_call=entry,receipt=receipt,native_activation_frame=F,command=name,acceptable_commands=[ACTIONS[a] for a in actions],evidence='UNIQUE_VERIFIED_ORIGINAL_HELPER_RECEIPT_COVERS_NATIVE_INPUT_FRAME'))
    require(len(proposals)==1,'Original helper receipts covering native input frame not unique: '+str(len(proposals)))
    return proposals[0]

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--dataset',type=Path,default=ROOT/'rl/runs/settlement-labels720-20261027/dataset.json');ap.add_argument('--numbers',type=int,nargs='+',required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();require(out.is_relative_to(ROOT/'rl/runs') and not out.exists(),'Fresh project-local output required');out.mkdir(parents=True)
    dataset=json.loads(args.dataset.read_text());reports=[]
    for number in args.numbers:
        g=next(x for x in dataset['games'] if x['number']==number);require(g['split']=='train','Only train records allowed');path=args.dataset.parent/g['labels'];require(sha(path)==g['labels_sha256'],'Labels changed');shard=json.loads(gzip.decompress(path.read_bytes()));manifest=ROOT/g['game']['source_manifest'];reader=SourceChunkReader(manifest.parent,expected_sha256=g['game']['source_sha256']);labels={x['attack_root']:x for x in shard['labels'] if x['group']=='attack'};rows=[];gaps=[]
        for root,fact in shard['attacks'].items():
            try:
                label=labels[root] if root in labels else recover_missing(fact,reader)
                row=input_receipt(label,fact,reader);row['recovered_missing_dataset_label']=root not in labels
                if any('hold' in c for c in row['acceptable_commands']):
                    # Native activation can precede the end of a held-button run.
                    # Preserve actual duration/release, never substitute24/48F.
                    first=next((f for f in range(*row['consumed_input_interval']) if any(reader.row(f)['record']['consumed'][row['seat']][2:5])),None)
                    require(first is not None,'Held action has no consumed attack button')
                    seat=row['seat'];buttons=[b for b in (2,3,4) if reader.row(first)['record']['consumed'][seat][b]>0];require(len(buttons)==1,'Held button is not unique');column=buttons[0];held=[];f=first
                    while f<reader.manifest['frames']:
                        record=reader.row(f)['record'];keys=list(record['consumed'][seat]);held.append(dict(frame=f,keys=keys,proposal_consumed=record['proposal_consumed'][seat],source_calls=record['source_intents'][seat]))
                        if keys[column]==0:break
                        f+=1
                    row['actual_hold_trace']=dict(button_column=column,start_frame=first,held_frames=f-first,release_frame=f if f<reader.manifest['frames'] else None,ended_at_recording_boundary=f>=reader.manifest['frames'],records=held,meaning='Actual continuous held-input run through release, not proof all intervening helpers belong to the first decision')
                rows.append(row)
            except ValueError as error:gaps.append(dict(root=root,reason=str(error),native_fact=fact))
        reader.verify_unchanged();require(len(rows)+len(gaps)==len(shard['attacks']),'Root coverage mismatch')
        artifact=dict(game_id=g['game_id'],source_manifest=str(manifest),source_sha256=g['game']['source_sha256'],labels_sha256=g['labels_sha256'],rows=rows,gaps=gaps)
        (out/(g['game_id']+'.json')).write_text(json.dumps(artifact,indent=2));rep=dict(game_id=g['game_id'],native_attacks=len(shard['attacks']),verified_input_segments=len(rows),gaps=len(gaps),commands=dict(Counter(c for row in rows for c in row['acceptable_commands'])),max_source_to_activation_delay=max((row['activation_delay_frames'] for row in rows),default=None));reports.append(rep);print(rep,flush=True)
    report=dict(status='PASS_RECORDED_INPUT_SEGMENT_EXPORT' if not any(x['gaps'] for x in reports) else 'INCOMPLETE_INPUT_SEGMENT_EXPORT',games=reports,dataset_sha256=sha(args.dataset),tool_sha256=sha(Path(__file__)),no_new_game_or_hook=True,meaning='Verified original helper receipt and actually consumed bytes plus matching native activation; not a counterfactual causality test or unique buffered-button-consumption proof. Every native attack retained, no fallback/nearest-frame assignment.')
    (out/'report.json').write_text(json.dumps(report,indent=2));print(report['status'],flush=True)
if __name__=='__main__':main()
