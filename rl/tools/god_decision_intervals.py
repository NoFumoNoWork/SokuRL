"""Audit existing trusted-local selfplay helper onsets, not latent intentions."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import re
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def family(entry):
    name=entry.get('command')
    if entry.get('choice') is None or not name:return None
    if name=='RELEASE':return 'release'
    if re.search('[ABC]',name):return 'attack'
    if 'D' in name or name in ('66','44'):return 'dash_flight'
    if re.fullmatch('[1-9]move',name):return 'neutral' if name=='5move' else 'direction'
    return 'other'


def intervals(onsets):
    unique=sorted(set(onsets));values=np.diff(unique)
    if not len(values):return dict(onsets=len(unique),intervals=0)
    return dict(onsets=len(unique),intervals=len(values),mean_frames=float(values.mean()),
        p25_frames=float(np.percentile(values,25)),median_frames=float(np.median(values)),
        p75_frames=float(np.percentile(values,75)),p90_frames=float(np.percentile(values,90)),
        p95_frames=float(np.percentile(values,95)),max_frames=int(values.max()),
        mean_policy4F_steps=float(values.mean()/4),
        fractions_le={str(n):float(np.mean(values<=n)) for n in (1,2,4,8,16,32,64,128)},
        histogram=dict(Counter(map(int,values))))


def audit(records):
    output=[];all_events=[]
    for seat in (0,1):
        scans=[];actions=[];attacks=[];mapped=[];seen=set();helper_counts=Counter()
        selection_runs=[];previous_operation=None;previous_frame=None
        for row in records:
            frame=row['frame']
            for entry in row['source_intents'][seat]:
                if entry['entry_id'] in seen:raise ValueError('Duplicate source entry')
                seen.add(entry['entry_id']);helper_counts[entry['helper']]+=1
                if entry['line']==51 and entry['helper']=='key_resetEX' and entry['source'].endswith('_main.ai'):
                    scans.append(frame)
                kind=family(entry)
                if kind is None:continue
                mapped.append(frame)
                all_events.append(dict(seat=seat,frame=frame,kind=kind,command=entry['command'],
                    helper=entry['helper'],line=entry['line'],entry_id=entry['entry_id'],
                    input_sample_matches=bool(row['proposal_consumed'][seat])))
                if kind not in ('release','neutral'):
                    actions.append(frame)
                    signature=(entry['helper'],entry['line'],entry['command'])
                    repeated_hold=(kind=='direction' and entry['helper']=='key_on'
                        and signature==previous_operation and previous_frame==frame-1)
                    if not repeated_hold:selection_runs.append(frame)
                    previous_operation=signature;previous_frame=frame
                if kind=='attack':attacks.append(frame)
        output.append(dict(seat=seat,character='Marisa' if seat==0 else 'Reimu',
            main_scan=intervals(scans),operation_onset=intervals(actions),attack_onset=intervals(attacks),
            repeated_direction_collapsed=intervals(selection_runs),
            all_mapped_effects=intervals(mapped),helper_counts=dict(helper_counts),
            attack_onset_exact4F=sum(f%4==0 for f in set(attacks))))
    return output,all_events


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--frames',type=Path,required=True,help='Trusted local collector frames.pkl.gz only')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();source=args.frames.resolve();out=args.output.resolve()
    if not source.is_relative_to(ROOT/'rl/runs') or not out.is_relative_to(ROOT/'rl/runs') or out.exists():
        raise ValueError('Trusted project-local input and fresh runs output required')
    with gzip.open(source,'rb') as f:records=pickle.load(f)
    if [r['frame'] for r in records]!=list(range(len(records))):raise ValueError('One continuous episode required')
    stats,events=audit(records);out.mkdir(parents=True)
    result=dict(status='PASS_EXISTING_TRACE_AUDIT',frames=len(records),seats=stats,
        definitions=dict(main_scan='Pinned main.ai line51 key_resetEX loop entry; not every helper call',
            operation_onset='Fresh mapped root operation excluding release/neutral; deduplicated within same native frame',
            repeated_direction_collapsed='Only suppress identical key_on direction from the same source line on adjacent frames; an operation proxy, not inferred tactical purpose',
            attack_onset='Fresh mapped ABC root operation, not attack animation duration or confirmed native acceptance'),
        input=str(source),input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['One selfplay game, not a stable population estimate.',
            'Mapped source operations can occur within one tactical branch; no complete tactical-purpose boundaries inferred.',
            'Intervals are real native frames, not PPO decisions. Expert samples are BC/off-policy data, not student PPO rollouts.',
            '26 known opening input-mismatch seat frames retained, not silently replaced.'])
    (out/'intervals.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (out/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events),encoding='utf-8')
    print(json.dumps(dict(frames=len(records),seats=[{k:v for k,v in s.items() if k!='helper_counts'} for s in stats]),indent=2))


if __name__=='__main__':main()
