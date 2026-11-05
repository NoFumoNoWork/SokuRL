"""Complete manifest-bound command admission audit, without native execution."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import time

from soku_rl.rl.event_dataset import label_game, load_game, read_json, sha256, whole_game_split
from soku_rl.rl.source_stream import atomic_json
from event_bc import ROOT, fresh, package, pin_identity


def one_game(game, config, output):
    from soku_rl.policy.god.command_intents import SourceCommandCompiler, IntentSourceTeacher, intent_catalog
    from types import SimpleNamespace
    data=load_game(ROOT,game)
    started=time.perf_counter()
    result=label_game(data,SourceCommandCompiler(package(config)),audit=True)
    result.update(split=whole_game_split(game['game_id']),source_sha256=game['source_sha256'],
                  index_sha256=game['index_sha256'])
    # Independently rederive 5A from the recorded original helper and arguments.
    # Do not trust ppo_mapping merely because it happens to contain action ID5.
    cat=intent_catalog(); mapper=SimpleNamespace(by_name={e['name']:i for i,e in enumerate(cat)})
    proof=[]
    for label in result['audit']['admitted_5a_sources']:
        entry=label['source_call']
        choice,reason=IntentSourceTeacher.map_entry(mapper,entry,strict_program=False)
        derived=None if choice is None else cat[choice]['name']
        if derived!='5A':raise RuntimeError(f'FALSE_5A_SOURCE:{game["game_id"]}:{label["frame"]}:{derived}')
        proof.append(dict(frame=label['frame'],seat=label['seat'],helper=entry['helper'],
                          arguments=entry['arguments'],line=entry['line'],derived=derived))
    result['audit']['independent_5a_source_proof']=proof
    path=Path(output)/(game['game_id']+'.json.gz')
    with gzip.open(path,'wt',encoding='utf-8',compresslevel=1) as stream:
        json.dump(result,stream,separators=(',',':'))
    return dict(game_id=game['game_id'],number=game['number'],split=result['split'],
                labels=path.name,labels_sha256=sha256(path),counts=result['counts'],
                source_commands=result['audit']['source_commands'],candidate_losses=result['audit']['candidate_losses'],
                native_attacks=len(result['audit']['native_attacks']),
                source_5a_verified=len(proof),seconds=time.perf_counter()-started,game=game)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3,choices=range(1,7))
    p.add_argument('--numbers')
    args=p.parse_args();out=fresh(args.output);pin_identity(out)
    games=read_json(args.manifest)['games']
    if args.numbers:
        wanted=set(map(int,args.numbers.split(',')))
        games=[g for g in games if g['number'] in wanted]
        if len(games)!=len(wanted):raise ValueError('Missing requested IDs')
    started=time.perf_counter();cases=[];failure=None
    pool=ProcessPoolExecutor(max_workers=args.workers)
    try:
        pending={pool.submit(one_game,g,str(args.config),str(out)):g['number'] for g in games}
        for future in as_completed(pending):
            case=future.result();cases.append(case)
            atomic_json(out/'progress.json',dict(status='RUNNING',completed=len(cases),total=len(games),
                seconds=time.perf_counter()-started,last_game=case['number']))
            print(case['number'],case['counts'].get('valid_labels',0),flush=True)
    except BaseException as error:
        failure=repr(error)
        for future in pending:future.cancel()
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        sums={key:Counter() for key in ('counts','source_commands','candidate_losses')}
        for case in cases:
            for key in sums:sums[key].update(case[key])
        atomic_json(out/'dataset.json',dict(status='BLOCKED' if failure else 'PASS_FULL_LABEL_AUDIT_NOT_FEATURE_EXPORT',
            error=failure,schema='actual_event_bc63_phase_v2',games=sorted(cases,key=lambda x:x['number']),
            totals={key:dict(c) for key,c in sums.items()},completed=len(cases),requested=len(games),
            manifest=str(args.manifest.resolve()),manifest_sha256=sha256(args.manifest),
            seconds=time.perf_counter()-started,workers=args.workers,
            native_changes=False,training=False,fallback=False))


if __name__=='__main__':main()
