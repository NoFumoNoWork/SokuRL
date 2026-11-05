"""One fresh original-Lua mirror KO, read-only retrieval, no student control."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import os
import time
import numpy as np
import torch
from omegaconf import OmegaConf

from event_bc import private_game,package
from collect_pool_ko import one_game
from probe_decision_retrieval import CHECKPOINT,DIGEST,encode,evaluate
from soku_rl.rl.event_dataset import label_game,recipe_receipt
from soku_rl.rl.source_stream import source_rows,atomic_json
from soku_rl.rl.actual_execution import SCHEMA as ACTUAL
from soku_rl.rl.settlement_labels import read_json,sha256,check_file
from soku_rl.rl.danger_tokens import DangerBuilder,DangerLayout
from soku_rl.rl.decision_retrieval import causal_keys
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.env.encoding import AGENTS
from soku_rl.env.observation.shared_native import SCHEMA,PUBLIC_FEATURES,decode_shared

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=202610301)
    args=p.parse_args();out=args.output.resolve();bankdir=args.bank.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh local run required')
    import psutil
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Existing game: do not deploy')
    out.mkdir(parents=True)
    for k in ('TEMP','TMP','TORCH_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):
        target=out/k;target.mkdir();os.environ[k]=str(target)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    source_cfg=ROOT/'rl/runs/event-bc-features-final-20261026/effective.yaml'
    template=ROOT/'rl/runs/event-bc-features-final-20261026/game'
    runtime=out/'game';private_game(template,runtime)
    baseline=sha256(runtime/'modules/SokuRLBridge/SokuRLBridge.dll')
    # Same existing validated capture configuration used by the source collector.
    os.environ['SOKURL_COMBAT_PROVENANCE_V10']='1'
    cfg=OmegaConf.to_container(OmegaConf.load(source_cfg),resolve=True)
    config=out/'source-config.yaml';OmegaConf.save(OmegaConf.create(cfg),config)
    builders=[[DangerBuilder(DangerLayout(0,combat_state=True,current_only=True)) for _ in (0,1)] for _ in range(4)]
    total=[0];started=time.perf_counter();feature_path=out/'pre-action-features.f32'
    with feature_path.open('xb') as stream:
        def sink(frame,observations,segment):
            if frame!=total[0]:raise ValueError('Nonconsecutive pre-input state')
            for seat in (0,1):
                raw=observations[AGENTS[seat]];native=decode_shared(raw,schema=SCHEMA)
                value=builders[frame%4][seat].build(raw[:PUBLIC_FEATURES],native,segment=segment,control=(0.,0.,0.,0.))
                stream.write(value.tobytes())
            total[0]+=1
        request=SimpleNamespace(config=config,output=out/'source-game',game_directory=runtime,
            index_mode='actual',seed=args.seed,game_index=0)
        capture=one_game(request,observation_sink=sink)
    if sha256(runtime/'modules/SokuRLBridge/SokuRLBridge.dll')!=baseline:
        raise RuntimeError('Private DLL restoration failed')
    records=[row['record'] for row in source_rows(out/'source-game/source')]
    index=read_json(out/'source-game/decisions.json')
    assert index['schema']==ACTUAL and len(records)==total[0]==capture['frames']
    compiler=SourceCommandCompiler(package(config))
    labels=label_game(dict(game_id='fresh-retrieval',records=records,index=index),compiler,audit=True)
    atomic_json(out/'admission.json',labels)
    # Fresh labels use the unchanged source-program/native-acceptance verifier.
    # They are not claimed to have the corpus's later settlement/charge re-enrichment.
    check_file(CHECKPOINT,DIGEST);model=Action63RecurrentPPO.load(CHECKPOINT,device='cuda');model.policy.set_training_mode(False)
    frozen={k:v.detach().clone() for k,v in model.policy.state_dict().items()}
    bank=dict(np.load(bankdir/'train.npz',allow_pickle=False));bank_report=read_json(bankdir/'report.json')
    rows=[];all_features=np.memmap(feature_path,dtype='<f4',mode='r',shape=(total[0],2,1481))
    for seat in (0,1):
        obs=all_features[:,seat];ls=[x for x in labels['labels'] if x['seat']==seat]
        frames=np.array([x['frame'] for x in ls],np.int64)
        needed=np.unique((frames[:,None]+np.array([-9,-6,-3,0])).reshape(-1));needed=needed[needed>=0]
        z=np.zeros((len(obs),128),np.float32);z[needed]=encode(model.policy,obs[needed],'cuda')
        keys,gates=causal_keys(z,obs,frames);targets=np.zeros((len(ls),63),bool)
        for i,x in enumerate(ls):targets[i,x['action']]=True
        rows.append(dict(keys=keys,gates=gates,targets=targets,frame=frames,
            game=np.full(len(ls),-1,np.int32),seat=np.full(len(ls),seat,np.int8),
            group=np.array([x['group'] for x in ls])))
    query={k:np.concatenate([x[k] for x in rows]) for k in rows[0]}
    np.savez_compressed(out/'query.npz',**query)
    result=evaluate(bank,query,'cuda',bank_report['radius'],out/'predictions.npz')
    assert all(torch.equal(v,model.policy.state_dict()[k]) for k,v in frozen.items())
    atomic_json(out/'report.json',dict(status='PASS_FRESH_TEACHER_RETRIEVAL_MEASUREMENT',
        seed=args.seed,teacher_seeds=capture['teacher_seeds'],frames=total[0],terminal=capture['terminal'],
        labels=len(query['frame']),admission_counts=labels['counts'],comparison=result,
        raw_native_nodes=index['counts'],proposal_consumption_mismatches=capture['proposal_consumption_mismatches'],
        private_dll_restored=True,model_unchanged=True,training_updates=0,new_hooks=False,
        seconds=time.perf_counter()-started,bank_sha256=sha256(bankdir/'train.npz'),
        feature_sha256=sha256(feature_path),collector_sha256=sha256(ROOT/'rl/tools/collect_pool_ko.py'),
        limitation='Fresh labels verify exact consumed recipes and native activation; not full corpus settlement/charge re-enrichment. Ordinary frames have no wait/nondecision truth.'))
    print(json.dumps(dict(status='PASS',frames=total[0],labels=len(query['frame']),comparison=result),indent=2))


if __name__=='__main__':main()
