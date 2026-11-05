"""Convert every manifest game to explicit source-operation/native-outcome labels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import json
from pathlib import Path
import shutil
import time

from event_bc import ROOT,fresh,package,pin_identity
from soku_rl.rl.event_dataset import load_game,read_json,sha256,whole_game_split
from soku_rl.rl.event_command_receipts import convert_game,SCHEMA
from soku_rl.rl.source_stream import atomic_json


def one_game(game,config,output):
    from soku_rl.policy.god.command_intents import SourceCommandCompiler
    started=time.perf_counter();data=load_game(ROOT,game)
    result=convert_game(data,SourceCommandCompiler(package(config)))
    result.update(source_manifest=game['source_manifest'],source_sha256=game['source_sha256'],
                  index_sha256=game['index_sha256'],split=whole_game_split(game['game_id']))
    path=Path(output)/(game['game_id']+'.json.gz')
    with gzip.open(path,'wt',encoding='utf-8',compresslevel=1) as stream:
        json.dump(result,stream,separators=(',',':'))
    return dict(game_id=game['game_id'],number=game['number'],split=result['split'],
        labels=path.name,labels_sha256=sha256(path),counts=result['counts'],
        source_commands=result['source_commands'],rejection_counts=result['rejection_counts'],
        seconds=time.perf_counter()-started,game=game)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--numbers')
    p.add_argument('--workers',type=int,default=3,choices=range(1,7));args=p.parse_args()
    out=fresh(args.output);pin_identity(out)
    for relative in ('rl/tools/convert_event_commands.py','rl/src/soku_rl/rl/event_command_receipts.py'):
        target=out/'code'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
        if sha256(target)!=sha256(ROOT/relative):raise RuntimeError('Code snapshot changed')
    atomic_json(out/'converter-identity.json',{rel:sha256(ROOT/rel) for rel in
        ('rl/tools/convert_event_commands.py','rl/src/soku_rl/rl/event_command_receipts.py')})
    games=read_json(args.manifest)['games']
    if args.numbers:
        wanted=set(map(int,args.numbers.split(',')));games=[g for g in games if g['number'] in wanted]
        if len(games)!=len(wanted):raise ValueError('Missing IDs')
    cases=[];error=None;started=time.perf_counter();pool=ProcessPoolExecutor(max_workers=args.workers)
    pending={}
    try:
        pending={pool.submit(one_game,g,str(args.config),str(out)):g['number'] for g in games}
        for future in as_completed(pending):
            case=future.result();cases.append(case)
            atomic_json(out/'progress.json',dict(status='RUNNING',completed=len(cases),total=len(games),
                seconds=time.perf_counter()-started,last_game=case['number']))
            print(case['number'],case['counts'].get('valid_labels',0),flush=True)
    except BaseException as exc:
        error=repr(exc)
        for future in pending:future.cancel()
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        totals={k:Counter() for k in ('counts','source_commands','rejection_counts')}
        for case in cases:
            for key in totals:totals[key].update(case[key])
        atomic_json(out/'dataset.json',dict(status='BLOCKED' if error else 'PASS_COMPLETE_SOURCE_SEMANTIC_CONVERSION',
            schema=SCHEMA,error=error,completed=len(cases),requested=len(games),
            games=sorted(cases,key=lambda c:c['number']),totals={k:dict(c) for k,c in totals.items()},
            manifest=str(args.manifest.resolve()),manifest_sha256=sha256(args.manifest),
            seconds=time.perf_counter()-started,workers=args.workers,fallback=False,
            native_changes=False,training=False,canonical_counterfactual_replay='NOT_TESTED'))


if __name__=='__main__':main()
