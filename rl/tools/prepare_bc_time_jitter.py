"""Prepare opt-in train-only +/-2F observation replacement sidecars; no training."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from train_hit_guard import Data
from train_first_stage_bc import PREPARED, SUPPLEMENT, ROOT
from soku_rl.rl.factual_history_training import FactualData
from soku_rl.rl.first_stage_bc import FirstStageData
from soku_rl.rl.bc_time_jitter import SCHEMA, SHIFTS, candidates, augment, timeline
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_stream import atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--probe-strength',type=float,default=.8)
    args=parser.parse_args();out=args.output.resolve()
    permitted=(out.is_relative_to(ROOT/'rl/runs') or out.is_relative_to(Path('P:/SokuRL/datasets/god1600-20261105').resolve()))
    if not permitted or out.exists():raise ValueError('Fresh authorized dataset output required')
    out.mkdir(parents=True)
    raw=Data();data=FirstStageData(FactualData(raw,PREPARED),SUPPLEMENT)
    if args.limit is not None and not 1<=args.limit<=len(raw.train):raise ValueError('Invalid preparation limit')
    games=raw.train if args.limit is None else raw.train[:args.limit]
    config=ROOT/'rl/config/bc_time_jitter.json'
    paths=[Path(__file__),ROOT/'rl/src/soku_rl/rl/bc_time_jitter.py',config]
    identity=dict(schema=SCHEMA,files={str(p.relative_to(ROOT)):sha256(p) for p in paths},
                  train_games=games,validation_games_unchanged=raw.validation,sealed_test_read=False,
                  supplemental_report_sha256=data.report_sha256,training=False,
                  feature_scope='Existing569 training games only; new880 factual/features/defense preparation pending')
    atomic_json(out/'identity.json',identity)
    entries=[];total=Counter();started=time.time()
    try:
        for game in games:
            episodes=list(data.episodes(game));allowed,stats=candidates(episodes,max_shift=2)
            original,_=timeline(episodes)
            rng=np.random.default_rng(20261106);state=rng.bit_generator.state
            augmented=augment(episodes,rng,allowed=allowed,strength=args.probe_strength)
            again=np.random.default_rng();again.bit_generator.state=state
            restored=augment(episodes,again,allowed=allowed,strength=args.probe_strength)
            changed=0;attempts=0;volume=0;label_attempts=0;label_changed=0;rejections=Counter()
            for ep,jit,rep in zip(episodes,augmented,restored):
                for key in ('valid','actions','acceptable_actions'):
                    if not np.array_equal(ep[key],jit[key]):raise RuntimeError('Original labels changed')
                if ep['contexts']!=jit['contexts']:raise RuntimeError('Original label source changed')
                if not np.array_equal(jit['obs'],original[ep['seat'],jit['observation_frames']]):raise RuntimeError('Partial or synthetic frame replacement')
                if not np.array_equal(jit['observation_frames'],rep['observation_frames']):raise RuntimeError('RNG restore mismatch')
                changed+=int(np.count_nonzero(jit['observation_frames']!=jit['label_frames']))
                attempts+=int(jit['jitter_attempted'].sum())
                label_attempts+=int(jit['jitter_attempted'][ep['valid']].sum())
                label_changed+=int(jit['jitter_accepted'][ep['valid']].sum())
                volume+=int(np.abs(jit['observation_frames']-jit['label_frames']).sum())
                rejections.update({str(i):int((jit['jitter_rejection']==i).sum()) for i in (1,2,3)})
            name=game+'.npz';np.savez_compressed(out/name,allowed=allowed,shifts=SHIFTS)
            with np.load(out/name) as z:
                if not np.array_equal(z['allowed'],allowed):raise RuntimeError('Sidecar roundtrip mismatch')
            row=dict(game_id=game,split='train',path=name,sha256=sha256(out/name),stats=stats,
                     smoke_changed_observations=changed,smoke_attempts=attempts,
                     smoke_absolute_shift_volume=volume,smoke_rejections=dict(rejections),
                     smoke_label_attempts=label_attempts,smoke_label_changed=label_changed,
                     smoke_strength=args.probe_strength,frames=allowed.shape[1],
                     labels_sha256=raw.entries[game]['labels_sha256'],
                     factual_sidecar_sha256=data.factual.cases[game]['sha256'])
            entries.append(row);total.update(stats)
            atomic_json(out/'progress.json',dict(status='RUNNING',completed=len(entries),total=len(games),counts=dict(total),seconds=time.time()-started))
            print(len(entries),game,stats['labels'],stats['labels_with_neighbor'],flush=True)
        for path,h in identity['files'].items():
            if sha256(ROOT/path)!=h:raise RuntimeError('Preparation source changed')
        atomic_json(out/'report.json',dict(status='PASS_PREPARATION_NO_TRAINING',schema=SCHEMA,
                    completed=len(entries),target=len(games),games=entries,counts=dict(total),
                    config=str(config),config_sha256=sha256(config),training=False,
                    labels_removed=0,labels_duplicated=0,weights_changed=False,
                    validation_augmented=False,checkpoint_rng_smoke=True,seconds=time.time()-started,
                    limitation='Conservative augmentation eligibility is not native executability proof.'))
        atomic_json(out/'progress.json',dict(status='PASS',completed=len(entries),total=len(games),counts=dict(total),seconds=time.time()-started))
    except BaseException as error:
        atomic_json(out/'failure.json',dict(status='FAIL',completed=len(entries),error=repr(error)));raise


if __name__=='__main__':main()
