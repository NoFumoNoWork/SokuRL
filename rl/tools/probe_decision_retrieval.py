"""Bounded frozen-encoder retrieval against existing non-test teacher games."""
import argparse
from collections import Counter
import json
import os
import re
from pathlib import Path
import time
import numpy as np
import torch

from train_hit_guard import Data, FEATURES, DATASET
from soku_rl.rl.event_feature_store import observations
from soku_rl.rl.combat_branch_bc import label_branch,guard_block_frames
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.decision_retrieval import causal_keys,DecisionIndex,neighbor_distribution
from soku_rl.rl.settlement_labels import sha256,check_file
from soku_rl.rl.source_stream import atomic_json
from soku_rl.policy.action63 import ACTIONS,HAS_ATTACK

ROOT=Path(__file__).resolve().parents[2]
CHECKPOINT=ROOT/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922/model.zip'
DIGEST='a5396922bac9b19e9ecd6111ae8d016b0573e035875c03029df74c22d4b0abd0'


def encode(policy, obs, device):
    result=[]
    with torch.inference_mode():
        for at in range(0,len(obs),512):
            x=torch.as_tensor(obs[at:at+512],device=device)
            result.append(policy.features_extractor(x).cpu().numpy())
    return np.concatenate(result)


def samples(data, game, policy, device):
    case=data.cases[game];entry=data.entries[game]
    check_file(FEATURES/case['shard'],case['sha256'])
    shard=data.shard(game); blocks=guard_block_frames(shard)
    allobs=[np.empty((case['frames'],1481),np.float32) for _ in (0,1)]
    for phase,seat,array in observations(FEATURES/case['shard'],case['frames']):
        allobs[seat][phase::4]=array
    for seat,obs in enumerate(allobs):
        labels=[x for x in shard['labels'] if x['seat']==seat]
        frames=np.array([x['frame'] for x in labels],np.int64)
        candidates=np.concatenate((frames,np.arange(12,len(obs),64)))
        needed=np.unique((candidates[:,None]+np.array([-9,-6,-3,0])).reshape(-1))
        needed=needed[(needed>=0)&(needed<len(obs))]
        z=np.zeros((len(obs),128),np.float32)
        z[needed]=encode(policy,obs[needed],device)
        keys,gates=causal_keys(z,obs,frames)
        targets=np.zeros((len(labels),63),bool)
        for i,x in enumerate(labels): targets[i,x['acceptable_actions']]=True
        groups=[label_branch(x,shard,blocks) for x in labels]
        chain=[x['attack_context']['execution']['chain_id'] if x['group']=='attack'
               else f'movement-{seat}-{x["frame"]}' for x in labels]
        yield dict(keys=keys,gates=gates,targets=targets,frame=frames,
            seat=np.full(len(labels),seat,np.int8),group=np.array(groups),chain=np.array(chain),
            action=np.array([x['acceptable_actions'][0] for x in labels],np.int16)),obs,z


def pack(rows):
    return {key:np.concatenate([x[key] for x in rows]) for key in rows[0]}


def metrics(q, targets, available, distances, radius, groups):
    prediction=q.argmax(1); correct=targets[np.arange(len(q)),prediction]
    supported=available & (distances<=radius)
    result={}
    for name,mask in [('all',np.ones(len(q),bool)),*[(g,groups==g) for g in sorted(set(groups))]]:
        n=int(mask.sum());covered=mask&available;accepted=mask&supported
        hit5=np.array([bool(t[np.argsort(p)[-5:]].any()) for t,p in zip(targets,q)])
        result[name]=dict(labels=n,compatible_neighbors=int(covered.sum()),
            coverage=float(accepted.sum()/n) if n else None,
            top1_all=float((correct&covered)[mask].mean()) if n else None,
            top1_supported=float(correct[accepted].mean()) if accepted.any() else None,
            top5_supported=float(hit5[accepted].mean()) if accepted.any() else None,
            target_probability=float((q*targets).sum(1)[accepted].mean()) if accepted.any() else None)
    per_action={}
    for a in range(63):
        mask=targets[:,a]&supported
        if mask.any():per_action[ACTIONS[a]]=dict(n=int(mask.sum()),recall=float(correct[mask].mean()))
    result['per_action']=per_action
    result['macro_supported_recall']=float(np.mean([x['recall'] for x in per_action.values()])) if per_action else None
    return result,prediction,supported


def evaluate(bank,query,device,radius,out):
    index=DecisionIndex(bank,device);probs=[];ds=[];neighbors=[]
    for at in range(0,len(query['keys']),128):
        ids,d=index.query(query['keys'][at:at+128],query['gates'][at:at+128])
        q,ok=neighbor_distribution(bank,ids,d);probs.append(q);ds.append(d[:,0]);neighbors.append(ids)
    q=np.concatenate(probs);distance=np.concatenate(ds);ids=np.concatenate(neighbors)
    result,pred,supported=metrics(q,query['targets'],np.isfinite(distance),distance,radius,query['group'])
    frequency=bank['targets'].astype(float);frequency/=frequency.sum(1,keepdims=True)
    constant=int(frequency.sum(0).argmax())
    result['training_majority']=dict(action=ACTIONS[constant],accuracy=float(query['targets'][:,constant].mean()))
    attack=np.array([any(HAS_ATTACK[a] for a in np.flatnonzero(t)) for t in query['targets']])
    complex_input=np.array([any(len(re.match(r'\d+',ACTIONS[a].replace('hold','')).group())>1
        for a in np.flatnonzero(t)) for t in query['targets']]) & attack
    for category,mask in [('attack',attack),('movement',~attack),('complex_input',complex_input)]:
        # complex command group is a diagnostic spelling category, not engine semantics.
        if mask.any():result[category]=dict(n=int(mask.sum()),supported=int((mask&supported).sum()),
            top1_all=float(((query['targets'][np.arange(len(q)),pred])&np.isfinite(distance))[mask].mean()))
    np.savez_compressed(out,probability=q.astype(np.float32),nearest_distance=distance,
        neighbors=ids,prediction=pred,supported=supported,targets=query['targets'],
        frames=query['frame'],games=query['game'],seats=query['seat'],groups=query['group'])
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train-games',type=int,default=569);p.add_argument('--validation-games',type=int,default=74)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');args=p.parse_args()
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh local run required')
    out.mkdir(parents=True)
    for key in ('TEMP','TMP','TORCH_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):
        folder=out/key;folder.mkdir();os.environ[key]=str(folder)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.perf_counter();data=Data();check_file(CHECKPOINT,DIGEST)
    model=Action63RecurrentPPO.load(CHECKPOINT,device=args.device);model.policy.set_training_mode(False)
    initial={k:v.detach().clone() for k,v in model.policy.state_dict().items()}
    selected=dict(train=data.train[:args.train_games],validation=data.validation[:args.validation_games])
    if any(x<=0 for x in (args.train_games,args.validation_games)):raise ValueError('Positive quotas required')
    mapping={name:i for i,name in enumerate(selected['train']+selected['validation'])}
    result=dict(status='BUILDING',checkpoint_sha256=DIGEST,seed=20261030,selected=selected,
        sealed_test_used=False,training_updates=0,offsets=[-9,-6,-3,0],key_width=532,
        encoder='frozen protectedBC spatial128; four L2-normalized past embeddings +16 current geometry +4presence bits',
        thresholds='95th percentile train-only leave-whole-game-out nearest distance; not a correctness guarantee',
        gate='exact current own action and existing air/reaction/guard/hitstop hints; not native legality')
    arrays={};background=[]
    for split,games in selected.items():
        rows=[]
        for at,game in enumerate(games):
            for row,obs,z in samples(data,game,model.policy,args.device):
                row['game']=np.full(len(row['frame']),mapping[game],np.int32);rows.append(row)
                if split=='validation':
                    # Outside +/-9F of every recorded label, not claimed to be non-decision/wait.
                    frames=np.arange(12,len(obs),64);lab=row['frame']
                    if len(lab):frames=frames[np.min(abs(frames[:,None]-lab[None]),axis=1)>9]
                    keys,gates=causal_keys(z,obs,frames)
                    background.append(dict(keys=keys,gates=gates))
            atomic_json(out/'status.json',dict(status='EXTRACTING',split=split,completed_games=at+1,total=len(games),seconds=time.perf_counter()-start))
            if (at+1)%10==0:print(split,at+1,len(games),flush=True)
        arrays[split]=pack(rows);np.savez_compressed(out/(split+'.npz'),**arrays[split])
        del rows
    bank=arrays['train'];query=arrays['validation'];index=DecisionIndex(bank,args.device)
    rng=np.random.default_rng(20261030);cal=rng.choice(len(bank['keys']),min(2048,len(bank['keys'])),replace=False)
    distance=[]
    for at in range(0,len(cal),128):
        ix=cal[at:at+128];_,d=index.query(bank['keys'][ix],bank['gates'][ix],excluded_games=bank['game'][ix]);distance.extend(d[:,0].tolist())
    finite=np.array(distance);finite=finite[np.isfinite(finite)]
    if not len(finite):raise ValueError('No cross-game compatible training calibration')
    radius=float(np.quantile(finite,.95));result['radius']=radius
    result['calibration']=dict(samples=len(cal),with_compatible=len(finite))
    result['validation']=evaluate(bank,query,args.device,radius,out/'validation-predictions.npz')
    bg=pack(background);ds=[]
    for at in range(0,len(bg['keys']),128):
        _,d=index.query(bg['keys'][at:at+128],bg['gates'][at:at+128]);ds.extend(d[:,0].tolist())
    d=np.array(ds);result['unlabelled_frames']=dict(n=len(d),compatible=int(np.isfinite(d).sum()),
        within_radius=int((d<=radius).sum()),fraction=float((d<=radius).mean()),
        interpretation='Not a false-positive rate: these frames lack decision/nondecision ground truth. No neutral labels fabricated.')
    assert all(torch.equal(v,model.policy.state_dict()[k]) for k,v in initial.items())
    result.update(status='PASS_OFFLINE_RETRIEVAL_MEASUREMENT',bank_labels=len(bank['keys']),query_labels=len(query['keys']),
        seconds=time.perf_counter()-start,model_unchanged=True,
        sources=dict(features=sha256(FEATURES/'report.json'),dataset=sha256(DATASET),tool=sha256(__file__)))
    atomic_json(out/'report.json',result);atomic_json(out/'status.json',dict(status=result['status']))
    print(json.dumps({k:result[k] for k in ('status','bank_labels','query_labels','validation','unlabelled_frames','seconds')},indent=2),flush=True)


if __name__=='__main__':main()
