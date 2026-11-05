"""Recheck a fresh capture using existing semantic receipts and full vector bank."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import time
import json
import numpy as np
import torch

from probe_decision_retrieval import CHECKPOINT,DIGEST,encode,evaluate
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.decision_retrieval import causal_keys,DecisionIndex
from soku_rl.rl.event_command_receipts import convert_game
from soku_rl.rl.attack_sequences import execution_chains
from soku_rl.rl.attack_roles import classify_attacks
from soku_rl.rl.chain_label_completion import complete_labels
from soku_rl.rl.charge_equivalence import complete_charges,charge_options
from soku_rl.rl.source_stream import source_rows,SourceChunkReader,atomic_json
from soku_rl.rl.settlement_labels import read_json,sha256,check_file
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from event_bc import package
from soku_rl.policy.action63 import ACTIONS

ROOT=Path(__file__).resolve().parents[2]


def gate_baseline(bank,query):
    """Control for action/air/reaction hints without any embedding similarity."""
    table=defaultdict(lambda:np.zeros(63))
    for g,t in zip(bank['gates'],bank['targets']):table[tuple(g)]+=t/t.sum()
    hit=[];coverage=[]
    for g,t in zip(query['gates'],query['targets']):
        distribution=table.get(tuple(g));coverage.append(distribution is not None)
        hit.append(False if distribution is None else bool(t[distribution.argmax()]))
    return dict(top1_all=float(np.mean(hit)),compatible=int(sum(coverage)),n=len(hit))


def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();capture=a.capture.resolve();bankdir=a.bank.resolve();out=a.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output')
    out.mkdir(parents=True);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    started=time.perf_counter();raw=capture/'source-game';source=raw/'source';original=read_json(capture/'report.json')
    if not original['private_dll_restored']:raise ValueError('Capture restoration not verified')
    records=[row['record'] for row in source_rows(source)];index=read_json(raw/'decisions.json')
    game=dict(game_id=index['game_id'],records=records,index=index,source_sha256=sha256(source/'stream.json'))
    compiler=SourceCommandCompiler(package(capture/'source-config.yaml'))
    shard=convert_game(game,compiler);shard['source_sha256']=game['source_sha256']
    execution=execution_chains(index);shard['execution_annotations']=execution
    shard['role_annotations']=classify_attacks(index,shard['labels'])
    completed=complete_labels(shard,index,execution)
    shard['labels'].extend(completed['additions']);shard['completion']=completed
    reader=SourceChunkReader(source,expected_sha256=game['source_sha256'],cache_chunks=2)
    charge=complete_charges(shard,index,reader);shard['labels'].extend(charge['additions']);shard['charge_completion']=charge
    for label in shard['labels']:
        if 'acceptable_actions' not in label:
            choices=charge_options(label['command'],1)
            label['acceptable_actions']=list(choices) if choices else [label['action']]
    shard['labels'].sort(key=lambda x:(x['frame'],x['seat']))
    if len({(x['frame'],x['seat']) for x in shard['labels']})!=len(shard['labels']):
        raise ValueError('Duplicate source decision position')
    atomic_json(out/'semantic-labels.json',shard)
    check_file(CHECKPOINT,DIGEST);model=Action63RecurrentPPO.load(CHECKPOINT,device='cuda');model.policy.set_training_mode(False)
    frozen={k:v.detach().clone() for k,v in model.policy.state_dict().items()}
    features=np.memmap(capture/'pre-action-features.f32',dtype='<f4',mode='r',shape=(original['frames'],2,1481))
    bank=dict(np.load(bankdir/'train.npz',allow_pickle=False));bankreport=read_json(bankdir/'report.json');rows=[]
    for seat in (0,1):
        ls=[x for x in shard['labels'] if x['seat']==seat];frames=np.array([x['frame'] for x in ls],np.int64)
        obs=features[:,seat];needed=np.unique((frames[:,None]+[-9,-6,-3,0]).reshape(-1));needed=needed[needed>=0]
        z=np.zeros((len(obs),128),np.float32);z[needed]=encode(model.policy,obs[needed],'cuda')
        keys,gates=causal_keys(z,obs,frames);targets=np.zeros((len(ls),63),bool)
        for i,x in enumerate(ls):targets[i,x['acceptable_actions']]=True
        rows.append(dict(keys=keys,gates=gates,targets=targets,frame=frames,
            game=np.full(len(ls),-1,np.int32),seat=np.full(len(ls),seat,np.int8),
            group=np.array([x['group'] for x in ls])))
    query={k:np.concatenate([x[k] for x in rows]) for k in rows[0]};np.savez_compressed(out/'query.npz',**query)
    result=evaluate(bank,query,'cuda',bankreport['radius'],out/'predictions.npz')
    validation=dict(np.load(bankdir/'validation.npz',allow_pickle=False))
    baseline=dict(validation=gate_baseline(bank,validation),fresh=gate_baseline(bank,query))
    idx=DecisionIndex(bank,'cuda');times=[]
    for i in range(min(len(query['keys']),72)):
        torch.cuda.synchronize();t=time.perf_counter()
        idx.query(query['keys'][i:i+1],query['gates'][i:i+1])
        torch.cuda.synchronize()
        if i>=8:times.append((time.perf_counter()-t)*1000)
    assert all(torch.equal(v,model.policy.state_dict()[k]) for k,v in frozen.items())
    counts=Counter(x['command'] for x in shard['labels'])
    roots={x['attack_root'] for x in shard['labels'] if x.get('attack_root') is not None}
    attacks=[x for x in index['decisions'] if x['category']=='attack']
    report=dict(status='PASS_FULL_BANK_FRESH_CAPTURE_RECHECK',comparison=result,gate_only_baseline=baseline,
        frames=original['frames'],teacher_seeds=original['teacher_seeds'],bank_labels=len(bank['keys']),
        admitted_labels=len(shard['labels']),command_counts=dict(counts),
        native_attack_nodes=len(attacks),labelled_attack_roots=len(roots),
        same_frame_additions=len(completed['additions']),charge_additions=len(charge['additions']),
        remaining_attack_roots=charge['remaining'],raw_native_nodes=original['raw_native_nodes'],
        proposal_consumption_mismatches=original['proposal_consumption_mismatches'],
        query_only_ms=dict(zip(('p50','p95','p99'),np.percentile(times,[50,95,99]).tolist())),
        timing_scope='Precomputed532key, single CUDA query including CPU neighbor selection; excludes observation encoding and teacher/game execution.',
        policy_updates=0,model_unchanged=True,sealed_test_used=False,seconds=time.perf_counter()-started,
        caveat='One fresh game, not proof of generalization; retrieval agreement not combat performance. Fresh labels use existing semantic receipts, chain completion and approved24/48equivalence, not rebuilt damage Combo labels.',
        source_hashes={str(path.relative_to(ROOT)):sha256(path) for path in [CHECKPOINT,bankdir/'train.npz',
            capture/'pre-action-features.f32',source/'stream.json',Path(__file__)]})
    atomic_json(out/'report.json',report)
    print(json.dumps({k:report[k] for k in ['status','admitted_labels','native_attack_nodes','labelled_attack_roots','comparison','gate_only_baseline','query_only_ms','seconds']},indent=2))


if __name__=='__main__':main()
