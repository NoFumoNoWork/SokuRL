"""Full fixed74 causal phase comparison; no learning and no sealed-test reads."""
import argparse,json,time,os
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from train_hit_guard import Data,DATASET,FEATURES
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.combat_branch_bc import GROUPS

ROOT=Path(__file__).resolve().parents[2]

def score_episodes(policy, episodes, device, batch_frames, sequence_batch):
    """Batch independent same-length episodes; recurrent states never cross episodes."""
    results=[None]*len(episodes)
    lengths={len(ep['obs']) for ep in episodes}
    for length in sorted(lengths):
        selected=[i for i,ep in enumerate(episodes) if len(ep['obs'])==length]
        for offset in range(0,len(selected),sequence_batch):
            ids=selected[offset:offset+sequence_batch];batch=len(ids)
            x=torch.as_tensor(np.stack([episodes[i]['obs'] for i in ids]),device=device)
            zero=lambda:tuple(torch.zeros(1,batch,256,device=device) for _ in range(2))
            state=RNNStates(zero(),zero());parts=[{k:[] for k in ('nll','correct','mode','value')} for _ in ids]
            for at in range(0,length,batch_frames):
                end=min(length,at+batch_frames);width=end-at
                # SB3 expects sequence-major flattened observations, then transposes internally.
                obs=x[:,at:end].reshape(batch*width,-1)
                pi,vf,state=policy._latents(obs,state,torch.zeros(batch*width,device=device))
                lp=policy._distribution(obs,pi).distribution.logits.reshape(batch,width,-1).cpu().numpy()
                values=policy.value_net(vf).reshape(batch,width).cpu().numpy()
                for lane,i in enumerate(ids):
                    ep=episodes[i];indices=np.flatnonzero(ep['valid'][at:end])+at
                    if not len(indices):continue
                    logits=lp[lane,indices-at];target=ep['acceptable_actions'][indices];mode=logits.argmax(1)
                    nll=-np.logaddexp.reduce(np.where(target,logits.astype(np.float64),-np.inf),axis=1)
                    value=values[lane,indices-at]
                    if not np.isfinite(nll).all() or not np.isfinite(value).all():raise RuntimeError('Nonfinite validation result')
                    for key,val in dict(nll=nll,mode=mode.astype(np.int16),correct=target[np.arange(len(mode)),mode],value=value).items():parts[lane][key].append(val)
            for lane,i in enumerate(ids):
                results[i]={k:np.concatenate(v) if v else np.empty(0) for k,v in parts[lane].items()}
    return results

def rows_metric(nll,correct,mode,value,group):
    return {name:dict(labels=int((group==i).sum()),nll=float(nll[group==i].mean()),
        accuracy=float(correct[group==i].mean()),mean_value=float(value[group==i].mean())) for i,name in enumerate(GROUPS)}

def compare(a,b,group):
    result={}
    for i,g in enumerate(GROUPS):
        selected=group==i;d=b['nll'][selected]-a['nll'][selected];v=b['value'][selected]-a['value'][selected]
        result[g]=dict(labels=int(selected.sum()),nll_before=float(a['nll'][selected].mean()),nll_after=float(b['nll'][selected].mean()),
            accuracy_before=float(a['correct'][selected].mean()),accuracy_after=float(b['correct'][selected].mean()),
            top1_changed=float((a['mode'][selected]!=b['mode'][selected]).mean()),
            correct_lost=int((a['correct'][selected]&~b['correct'][selected]).sum()),
            correct_gained=int((~a['correct'][selected]&b['correct'][selected]).sum()),
            nll_delta_quantiles={str(q):float(np.quantile(d,q)) for q in [0,.1,.25,.5,.75,.9,.95,1]},
            nll_worse_fraction=float((d>0).mean()),nll_worse_over_001=float((d>.01).mean()),
            nll_worse_over_01=float((d>.1).mean()),nll_worse_over_1=float((d>1).mean()),
            value_delta_mean=float(v.mean()),value_delta_rms=float(np.sqrt(np.mean(v*v))),value_delta_max=float(abs(v).max()))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--groups',nargs='+',choices=('A','B','C'),default=['A','B','C'],help='Independent frozen groups may be audited while others train')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--batch-frames',type=int,default=512,help='Offline inference execution batch only; no policy/schema change')
    p.add_argument('--sequence-batch',type=int,default=1,help='Independent causal histories per inference batch')
    args=p.parse_args();campaign=args.campaign.resolve();out=args.output.resolve()
    if not 1<=args.batch_frames<=4096:raise ValueError('Explicit1..4096 offline batch required')
    if not 1<=args.sequence_batch<=8:raise ValueError('Explicit1..8 independent histories required')
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs') or not campaign.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    out.mkdir(parents=True)
    for k in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        q=out/k;q.mkdir();os.environ[k]=str(q)
    torch.set_num_threads(1)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Explicit CUDA unavailable; no fallback')
    torch.backends.cuda.matmul.allow_tf32=False
    started=time.perf_counter();models={};aliases={};sources={}
    if len(set(args.groups))!=len(args.groups):raise ValueError('Distinct treatment names required')
    for treatment in args.groups:
        run=campaign/treatment;report=json.loads((run/'report.json').read_text())
        if not report['status'].startswith('PASS_BOUNDED_'):raise ValueError('Completed training required')
        records=json.loads((run/'phase-models/records.json').read_text());sources[treatment]=sha256(run/'report.json')
        for row in records:
            for phase,item in row['models'].items():
                if item is None:continue
                key=f'{treatment}/{row["cycle"]}/{phase}';h=item['parameter_hash'];aliases[key]=h
                if h not in models:
                    path=run/'phase-models'/item['path'];m=Action63RecurrentPPO.load(path,device=args.device);m.policy.set_training_mode(False)
                    if parameter_hash(m.policy)!=h:raise ValueError('Frozen phase model hash mismatch')
                    models[h]=dict(model=m,path=str(path),nll=[],correct=[],mode=[],value=[])
    data=Data()
    if len(data.train)!=569 or len(data.validation)!=74:raise ValueError('Original split changed')
    groups=[];node_ids=[];target_sets=[]
    with torch.inference_mode(),torch.backends.cudnn.flags(allow_tf32=False):
        for number,game in enumerate(data.validation):
            if data.entries[game]['split']!='validation':raise ValueError('Non-validation game supplied')
            episodes=list(data.episodes(game))
            for ep in episodes:
                valid=np.flatnonzero(ep['valid'])
                if not len(valid):continue
                group=np.array([GROUPS.index(str(ep['branch_groups'][i])) for i in valid],np.int8)
                groups.append(group);target_sets.append(ep['acceptable_actions'][valid])
                node_ids.extend((number,ep['seat'],ep['phase'],int(i)) for i in valid)
            for item in models.values():
                for result in score_episodes(item['model'].policy,episodes,args.device,args.batch_frames,args.sequence_batch):
                    for key,value in result.items():item[key].append(value)
            atomic_json(out/'status.json',dict(status='FIXED74',games=number+1,total=74,models=len(models),seconds=time.perf_counter()-started))
    group=np.concatenate(groups);targets=np.concatenate(target_sets);assert len(group)==23849
    assert dict(Counter(group))=={0:17476,1:1033,2:5340}
    np.savez_compressed(out/'node-identities.npz',ids=np.asarray(node_ids,np.int64),group=group,acceptable_actions=targets)
    metrics={};arrays={}
    for h,item in models.items():
        if parameter_hash(item['model'].policy)!=h:raise RuntimeError('Validation changed a frozen model')
        a={k:np.concatenate(item[k]) for k in ('nll','correct','mode','value')};assert len(a['nll'])==len(group);arrays[h]=a
        np.savez_compressed(out/(h+'.npz'),**a)
        metrics[h]=dict(source=item['path'],file_sha256=sha256(Path(item['path'])),groups=rows_metric(**a,group=group))
    comparisons={}
    for treatment in args.groups:
        for cycle in (0,15):
            prefix=f'{treatment}/{cycle}/'
            comparisons[prefix+'PPO']=compare(arrays[aliases[prefix+'before']],arrays[aliases[prefix+'after-ppo']],group)
            comparisons[prefix+'reference']=compare(arrays[aliases[prefix+'after-ppo']],arrays[aliases[prefix+'after-reference']],group)
            comparisons[prefix+'net']=compare(arrays[aliases[prefix+'before']],arrays[aliases[prefix+'after-reference']],group)
    baseline=arrays[aliases[args.groups[0]+'/0/before']]
    # This matches the original protected BC, using all actual causal histories.
    if abs(float(baseline['correct'].mean())-17253/23849)>1e-12:raise RuntimeError('Protected BC validation identity does not reproduce')
    selection={}
    for treatment in args.groups:
        choices={name:aliases[key] for name,key in [('initial',f'{treatment}/0/before'),('pilot',f'{treatment}/7/after-reference'),('final',f'{treatment}/15/after-reference')]}
        scores={name:float(np.mean([metrics[h]['groups'][g]['nll'] for g in GROUPS])) for name,h in choices.items()}
        selection[treatment]=dict(macro_group_nll=scores,selected=min(scores,key=scores.get),
            note='Existing equal-group mean NLL, validation only. Same-budget final combat evaluation remains separate from checkpoint selection.')
    final_b=arrays[aliases['B/15/after-reference']] if 'B' in args.groups else None
    final_c=arrays[aliases['C/15/after-reference']] if 'C' in args.groups else None
    game_ids=np.asarray(node_ids)[:,0];rng=np.random.default_rng(20261031);boot=rng.integers(0,74,size=(2000,74));paired={}
    for i,g in enumerate(GROUPS if final_b is not None and final_c is not None else ()):
        mask=group==i;counts=np.bincount(game_ids[mask],minlength=74)
        deltas=np.bincount(game_ids[mask],weights=final_c['nll'][mask]-final_b['nll'][mask],minlength=74)
        denominators=counts[boot].sum(1);assert (denominators>0).all()
        samples=deltas[boot].sum(1)/denominators
        paired[g]=dict(mean_nll_C_minus_B=float(deltas.sum()/counts.sum()),
            game_cluster_bootstrap_95=np.quantile(samples,[.025,.975]).tolist(),clusters=74,
            note='Conditional on this one training seed; not training-seed replication or battle superiority.')
    result=dict(status='PASS_FIXED74_PHASE_AUDIT',validation_games=data.validation,sealed_test_used=False,training_updates=0,
        nodes=len(group),models=metrics,aliases=aliases,comparisons=comparisons,
        checkpoint_selection=selection,final_C_vs_B=compare(final_b,final_c,group) if final_b is not None and final_c is not None else None,paired_C_vs_B=paired,
        sources=dict(training_reports=sources,dataset_sha256=sha256(DATASET),features_sha256=sha256(FEATURES/'report.json'),tool_sha256=sha256(__file__)),
        seconds=time.perf_counter()-started,device=args.device,batch_frames=args.batch_frames,sequence_batch=args.sequence_batch,caveats=['Validation nodes never update parameters; no sealed labels loaded.',
            'Value prediction shifts on expert histories are not evidence of value accuracy without returns.',
            'NLL/accuracy are retained-reference behavior, not proof of battle superiority.'])
    atomic_json(out/'report.json',result);atomic_json(out/'status.json',dict(status=result['status'],seconds=result['seconds']))
    print(result['status'],result['seconds'],len(models))

if __name__=='__main__':main()
