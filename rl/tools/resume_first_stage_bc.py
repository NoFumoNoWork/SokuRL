"""Strict full-game-boundary continuation of the balanced factual BC run."""
import copy
from collections import Counter
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from train_first_stage_bc import ROOT, INITIAL, INITIAL_SHA, PREPARED, SUPPLEMENT
from train_hit_guard import Data
from train_factual_history_bc import pin_sources
from soku_rl.rl.action_state_history_bc import load_actor, optimizer_for, save_actor
from soku_rl.rl.factual_history_training import FactualData, score
from soku_rl.rl.first_stage_bc import FirstStageData, GROUPS, CONTRACT, balanced_step
from soku_rl.rl.settlement_labels import check_file, sha256, read_json
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.source_training import tree_equal


def resume(parent, out):
    parent, out = parent.resolve(), out.resolve()
    if not out.is_relative_to(ROOT/'rl/runs') or out.exists():
        raise ValueError('Fresh project-local output required')
    out.mkdir()
    for name in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        p=out/name;p.mkdir();os.environ[name]=str(p)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    path=parent/'latest.pt';receipt=read_json(parent/'latest.pt.receipt.json')
    check_file(path,receipt['sha256']);check_file(INITIAL,INITIAL_SHA)
    actor,payload=load_actor(path,'cuda');progress=payload['progress']
    if not progress['complete_game_boundary'] or progress['initial_checkpoint_sha256']!=INITIAL_SHA:
        raise ValueError('Unverified resume boundary')
    for name,h in progress['source_files'].items():check_file(ROOT/name,h)
    epoch,cursor=progress['epoch'],progress['next_game'];orders=progress['orders']
    if receipt['epoch']!=epoch or receipt['game']!=cursor or epoch!=2 or len(orders)!=2:
        raise ValueError('Receipt/order boundary mismatch')
    cfg=progress['config'];report=copy.deepcopy(progress['report'])
    if report['updates']!=receipt['updates'] or report['games_completed']!=sum(len(x) for x in orders[:epoch-1])+cursor:
        raise ValueError('Saved counters differ from boundary')
    raw=Data();data=FirstStageData(FactualData(raw,PREPARED),SUPPLEMENT)
    if (cfg['train_games']!=raw.train or cfg['validation_games']!=raw.validation
            or cfg['training_counts']!=data.training_counts or cfg['class_weights']!=data.class_weights
            or cfg['window_normalizer']!=data.window_normalizer or cfg['supplementary_report_sha256']!=data.report_sha256
            or any(sorted(o)!=sorted(raw.train) for o in orders)):
        raise ValueError('Data, loss or order changed')
    optimizer=optimizer_for(actor);optimizer.load_state_dict(payload['optimizer'])
    def cpu_tree(value):
        if isinstance(value,torch.Tensor):return value.detach().cpu()
        if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
        if isinstance(value,list):return [cpu_tree(v) for v in value]
        if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
        return value
    if not tree_equal(cpu_tree(optimizer.state_dict()),cpu_tree(payload['optimizer'])):raise RuntimeError('Adam restore mismatch')
    for name,v in actor.state_dict().items():
        if not torch.equal(v.cpu(),payload['actor'][name].cpu()):raise RuntimeError('Actor restore mismatch')
    initial,_=load_actor(INITIAL,'cuda')
    frozen={k:v.detach().cpu().clone() for k,v in initial.base.state_dict().items()
            if not k.startswith(('lstm_actor.','mlp_extractor.policy_net.','action_net.','state_branch.'))}
    def verify():
        if any(not torch.equal(v,actor.base.state_dict()[k].cpu()) for k,v in frozen.items()):
            raise RuntimeError('Frozen encoder/Critic changed')
    verify()
    best=float(report['best_macro_nll'])
    best_path=parent/report['best_checkpoint'];check_file(best_path,read_json(Path(str(best_path)+'.receipt.json'))['sha256'])
    report.update(status='RESTORE_CHECK',pid=os.getpid(),resumed_at=time.time(),
                  resume_parent=str(parent),resume_sha256=receipt['sha256'],best_checkpoint=str(best_path))
    atomic_json(out/'report.json',report);atomic_json(out/'config.json',cfg)
    # Recover original retention baseline, never use restored weights as baseline.
    _,baseline=score(initial,data,cfg['validation_games'],'cuda');del initial
    rng=np.random.default_rng();rng.bit_generator.state=progress['numpy_rng']
    def restore_rng():
        torch.set_rng_state(progress['torch_rng'].cpu());torch.cuda.set_rng_state_all(progress['cuda_rng'])
    # Two independently deserialized copies must produce an identical next Adam step.
    next_game=orders[epoch-1][cursor]
    ep=next(e for e in data.episodes(next_game) if e['valid'].any())
    start=next(i for i in range(0,len(ep['obs']),256) if ep['valid'][i:i+256].any())
    a,pa=load_actor(path,'cuda');b,pb=load_actor(path,'cuda')
    oa,ob=optimizer_for(a),optimizer_for(b)
    oa.load_state_dict(pa['optimizer']);ob.load_state_dict(pb['optimizer'])
    for model,opt in ((a,oa),(b,ob)):
        restore_rng();balanced_step(model,opt,ep,start,min(start+256,len(ep['obs'])),data.class_weights,data.window_normalizer,'cuda')
    if any(not torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()) or not tree_equal(oa.state_dict(),ob.state_dict()):
        raise RuntimeError('Independent restored-step parity failed')
    if not any(not torch.equal(v.cpu(),payload['actor'][k].cpu()) for k,v in a.state_dict().items()):
        raise RuntimeError('Smoke step did not update Actor')
    del a,b,oa,ob,pa,pb,ep
    # Smoke clones discarded; the real model still equals the saved checkpoint.
    restore_rng();pins=pin_sources(out)
    atomic_json(out/'restore-check.json',dict(status='PASS',actor_exact=True,adam_exact=True,
        two_independent_next_steps_equal=True,smoke_steps_consumed_by_training=0,
        epoch=epoch,next_game=cursor,games=report['games_completed'],updates=report['updates'],
        remaining_games=len(orders[epoch-1])-cursor,source_sha256=receipt['sha256']))
    def checkpoint(name, e, c):
        saved=dict(config=cfg,report=copy.deepcopy(report),orders=orders,epoch=e,next_game=c,
            numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            source_files=pins,initial_checkpoint_sha256=INITIAL_SHA,complete_game_boundary=True)
        save_actor(out/name,actor,Path(payload['source']),optimizer,saved)
        atomic_json(out/(name+'.receipt.json'),dict(sha256=sha256(out/name),epoch=e,game=c,updates=report['updates'],contract=CONTRACT))
    def validate(e,c):
        nonlocal best
        report['status']='FIXED_VALIDATION';atomic_json(out/'report.json',report)
        val,_=score(actor,data,cfg['validation_games'],'cuda',baseline)
        probe,_=score(actor,data,cfg['train_probes'],'cuda')
        macro=float(np.mean([val['groups'][g]['nll'] for g in GROUPS]));name=f'epoch-{e}-game-{c:03d}.pt'
        report['metrics'].append(dict(epoch=e,game=c,updates=report['updates'],validation=val,train_probe=probe,macro_nll=macro))
        if macro<best:best=macro;report.update(best_macro_nll=best,best_checkpoint=str(out/name))
        checkpoint(name,e,c);verify();atomic_json(out/'report.json',report)
    log=(out/'updates.jsonl').open('x')
    try:
        visits=Counter(report['class_visits'])
        expected=Counter()
        for game in orders[epoch-1][:cursor]:expected.update(data.counts[game])
        if visits!=expected:raise RuntimeError('Saved class coverage mismatch')
        checkpoint('resumed-initial.pt',epoch,cursor)
        for at in range(cursor,len(orders[epoch-1])):
            game=orders[epoch-1][at];report['status']='TRAINING';atomic_json(out/'report.json',report)
            local=Counter()
            for ep in data.episodes(game):
                for start in range(0,len(ep['obs']),256):
                    value=balanced_step(actor,optimizer,ep,start,min(start+256,len(ep['obs'])),data.class_weights,data.window_normalizer,'cuda')
                    if value is None:continue
                    report['updates']+=1;report['labels']+=value['labels']
                    for g,row in value['groups'].items():visits[g]+=row['labels'];local[g]+=row['labels']
                    if report['updates']%100==0:
                        log.write(json.dumps(dict(update=report['updates'],game=game,epoch=epoch,**value))+chr(10));log.flush()
            if local!=data.counts[game]:raise RuntimeError('Coverage mismatch')
            c=at+1;report['games_completed']+=1;report['class_visits']=dict(visits)
            if c%20==0 or c==len(orders[epoch-1]):verify();checkpoint('latest.pt',epoch,c)
            if c%100==0 or c==len(orders[epoch-1]):validate(epoch,c)
            atomic_json(out/'report.json',report);print('TRAINED',epoch,c,report['updates'],flush=True)
        if visits!=Counter(data.training_counts):raise RuntimeError('Full-pass coverage mismatch')
        report['epochs_completed'].append(dict(epoch=epoch,class_visits=dict(visits)))
        checkpoint('final.pt',epoch,len(orders[epoch-1]));verify()
        restored,rp=load_actor(out/'final.pt','cuda');ro=optimizer_for(restored);ro.load_state_dict(rp['optimizer'])
        if not tree_equal(optimizer.state_dict(),ro.state_dict()) or any(not torch.equal(v,restored.state_dict()[k]) for k,v in actor.state_dict().items()):raise RuntimeError('Final roundtrip mismatch')
        for name,h in pins.items():check_file(ROOT/name,h)
        report.update(status='PASS_BC',finished=time.time(),frozen_verified=True,checkpoint_restore=True)
    except BaseException as error:
        report.update(status='FAIL',error=repr(error),traceback=traceback.format_exc());raise
    finally:
        log.close();atomic_json(out/'report.json',report)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();resume(args.parent,args.output)
