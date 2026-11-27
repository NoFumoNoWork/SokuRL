"""Event BC data admission, native feature export and bounded actor pretraining.

All paths are explicit. No native hooks, model architecture changes or automatic
long training. Source-state projections are never passed off as policy features.
"""
import argparse
from collections import Counter
import copy
import gzip
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from soku_rl.rl.event_dataset import SCHEMA, label_game, load_game, read_json, sha256, whole_game_split
from soku_rl.rl.source_stream import atomic_json

ROOT = Path(__file__).resolve().parents[2]


def fresh(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT/'rl/runs') or path.exists():
        raise ValueError('Fresh project-local rl/runs output required')
    path.mkdir(parents=True)
    return path


def package(config):
    from soku_rl.policy.god.package import ScriptPackage
    c = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
    spec = c['rl']['kickstarting']['teacher']
    return ScriptPackage(ROOT/spec['package'], ROOT/spec['api_source'])


def identity():
    paths = [Path(__file__),ROOT/'rl/tools/runtime_storage.py',ROOT/'rl/src/soku_rl/rl/event_dataset.py',
             ROOT/'rl/src/soku_rl/rl/event_training_data.py',ROOT/'rl/src/soku_rl/rl/charge_equivalence.py',
             ROOT/'rl/src/soku_rl/rl/settlement_labels.py',ROOT/'rl/src/soku_rl/rl/danger_contract.py',
             ROOT/'rl/src/soku_rl/rl/recurrent_action63.py',ROOT/'rl/src/soku_rl/rl/action63.py',
             ROOT/'rl/src/soku_rl/policy/action63.py',ROOT/'rl/src/soku_rl/env/intent_acceptance.py',
             ROOT/'third_party/th123_ai/source/skill.txt',ROOT/'third_party/th123_ai/source/motion.txt',
             ROOT/'third_party/th123_ai/package/th123ai/script/01_marisa_main.ai']
    return dict(rl_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        platform_sha=subprocess.check_output(['git','rev-parse','platform'],cwd=ROOT,text=True).strip(),
        dirty=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True),
        files={str(p.relative_to(ROOT)):sha256(p) for p in paths})


def pin_identity(out):
    value=identity()
    for relative,digest in value['files'].items():
        source=ROOT/relative
        if source.is_relative_to(ROOT/'rl'):
            target=out/'code'/relative
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
            if sha256(target)!=digest:raise RuntimeError('Run source snapshot changed during capture')
    atomic_json(out/'identity.json',value)
    return value


def index(args):
    from soku_rl.policy.god.command_intents import SourceCommandCompiler
    out=fresh(args.output); manifest=read_json(args.manifest)
    games=manifest['games']
    if args.numbers:
        numbers=set(map(int,args.numbers.split(',')))
        games=[g for g in games if g['number'] in numbers]
        if len(games)!=len(numbers):raise ValueError('Missing selected game IDs')
    compiler=SourceCommandCompiler(package(args.config)); start=time.perf_counter(); report=[]
    pin_identity(out)
    for g in sorted(games,key=lambda g:g['number']):
        data=load_game(ROOT,g); labels=label_game(data,compiler)
        labels.update(split=whole_game_split(g['game_id']),source_manifest=g['source_manifest'],
                      source_sha256=g['source_sha256'],index_sha256=g['index_sha256'])
        name=g['game_id']+'.json';atomic_json(out/name,labels)
        report.append(dict(game_id=g['game_id'],number=g['number'],split=labels['split'],
            labels=name,labels_sha256=sha256(out/name),counts=labels['counts'],game=g))
        atomic_json(out/'progress.json',dict(status='RUNNING',games=len(report),cases=[{k:v for k,v in c.items() if k!='game'} for c in report]))
        print(g['game_id'],labels['counts'].get('valid_labels',0),flush=True)
    counts=Counter()
    for g in report:counts.update(g['counts'])
    atomic_json(out/'dataset.json',dict(status='PASS_LABEL_ADMISSION_NOT_FEATURE_EXPORT',schema=SCHEMA,
        manifest=str(args.manifest.resolve()),manifest_sha256=sha256(args.manifest),games=report,
        counts=dict(counts),seconds=time.perf_counter()-start,
        split='SHA256 whole-game80/10/10; both seats/all chains/all offsets remain together',
        caveat='Label receipt proof is not native student-controller replication. Feature export verifies again.'))


def private_game(template,target,*,bridge=None):
    """Keep private game bytes in the configured store; local callers get a junction."""
    from runtime_storage import STORAGE_ROOT, game_destination, link_directory, register_cleanup, bind_private_th105
    template=Path(template).resolve()
    if not any(template.is_relative_to(p.resolve()) for p in (ROOT,STORAGE_ROOT)) or not (template/'th123.exe').is_file():
        raise ValueError('Existing project or configured-storage game template required')
    target,alias=game_destination(target,ROOT)
    if not target.resolve().is_relative_to(STORAGE_ROOT.resolve()):
        raise ValueError('Private game target escaped the configured storage root')
    if target.exists() or (alias is not None and alias.exists()):
        raise ValueError('Fresh private game directory required')
    target.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(target.parent).free<8*1024**3:raise RuntimeError('Storage reserve below 8 GiB')
    def copy_asset(src,dst):
        source=Path(src)
        immutable=(source.parent==template and source.name.lower() in {'th123a.dat','th123b.dat','th123c.dat'}) or (
            source.parent==template/'th105' and source.name.lower() in {'th105a.dat','th105b.dat','th105c.dat'})
        if immutable:
            digest=sha256(source)
            cache=STORAGE_ROOT/'runtime-assets'/digest/source.name
            cache.parent.mkdir(parents=True,exist_ok=True)
            if not cache.exists():
                temporary=cache.with_name(cache.name+f'.{os.getpid()}.tmp')
                shutil.copy2(source,temporary)
                if sha256(temporary)!=digest:raise RuntimeError('Private immutable asset copy mismatch')
                os.replace(temporary,cache)
            if sha256(cache)!=digest:raise RuntimeError('Private immutable asset cache mismatch')
            os.link(cache,dst);return dst
        return shutil.copy2(src,dst)
    shutil.copytree(template,target,copy_function=copy_asset,ignore=shutil.ignore_patterns(
        'replay','private-runtime-owner.json','private-archive-cleanup*'))
    bridge = ROOT/'platform/build/bridge/Release/SokuRLBridge.dll' if bridge is None else Path(bridge).resolve()
    shutil.copy2(bridge,target/'modules/SokuRLBridge/SokuRLBridge.dll')
    bind_private_th105(target)
    register_cleanup(target)
    if alias is not None:link_directory(alias,target)


def export(args):
    from pilot_state_pool import prepare_config
    from train_takeover import game_view
    from soku_rl.env.encoding import AGENTS,decode_action
    from soku_rl.env.observation.shared_native import SCHEMA as SHARED,PUBLIC_FEATURES,decode_shared
    from soku_rl.rl.state_pool import projection,digest
    from soku_rl.rl.action63 import Action63Controller
    from soku_rl.policy.god.command_intents import SourceCommandCompiler
    from soku_rl.rl.danger_tokens import DangerBuilder,DangerLayout
    from soku_rl.rl.intent_commands import control_state
    from soku_rl.rl.cross_teaching import step_native_commands
    import psutil
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Existing game process: no deployment until resource ownership is clear')
    out=fresh(args.output); data=read_json(args.dataset/'dataset.json')
    if data['schema']!=SCHEMA:raise ValueError('Explicit current four-phase event dataset required')
    selected=[g for g in data['games'] if g['split']!='test']
    if args.numbers:selected=[g for g in selected if g['number'] in set(map(int,args.numbers.split(',')))]
    if not selected:raise ValueError('No non-test games selected')
    runtime=out/'game';private_game(args.game_template,runtime)
    for name in ('SOKURL_FAST_RESET_PROVIDER','SOKURL_ISOLATED_GAME_ROOT'):os.environ.pop(name,None)
    os.environ.update(SOKURL_GAME_DIR=str(runtime),SOKURL_ANIMATION_PLAYERS_ONLY='1',
                     SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1',TEMP=str(out),TMP=str(out))
    cfg=prepare_config(args.config,out);cfg['runtime']['game_directory']=str(runtime)
    cfg['episode']['max_frames']=2147483647
    OmegaConf.save(OmegaConf.create(cfg),out/'effective.yaml');pin_identity(out)
    compiler=SourceCommandCompiler(package(args.config));torch.set_num_threads(1)
    dll=runtime/'modules/SokuRLBridge/SokuRLBridge.dll';original=sha256(dll)
    report=dict(status='RUNNING',schema=SCHEMA,cases=[],new_hooks=False,teacher_queries=0);started=time.perf_counter()
    try:
        with game_view(cfg,out,'export',20261026,num_envs=1) as (raw,interface,backend):
            for entry in selected:
                g=load_game(ROOT,entry['game']);labels_path=args.dataset/entry['labels']
                if sha256(labels_path)!=entry['labels_sha256']:raise ValueError('Event labels changed')
                labels=read_json(labels_path);byframe={(x['frame'],x['seat']):x for x in labels['labels']}
                t=time.perf_counter();raw.seed(g['world_seed']);raw.reset();learning=raw.env
                current=raw.observations[0];segment=raw.reset_infos[0]['segment']
                controllers=[[Action63Controller(compiler) for _ in (0,1)] for _ in range(4)]
                builders=[[DangerBuilder(DangerLayout(0,combat_state=True,current_only=True)) for _ in (0,1)] for _ in range(4)]
                features=[[[],[]] for _ in range(4)];actions=copy.deepcopy(features)
                valid=copy.deepcopy(features);contexts=copy.deepcopy(features);receipts_until=[[0,0] for _ in range(4)]
                frames=min(args.frames,len(g['records'])-1)
                frames-=frames%4
                if frames<4:raise ValueError('At least one4F observation interval required')
                for f in range(frames):
                    actual=projection(decode_shared(current[AGENTS[0]],schema=SHARED))
                    if digest(actual)!=g['references'][f]['digest']:
                        atomic_json(out/'parity-failure.json',dict(game_id=g['game_id'],frame=f,
                            expected=g['references'][f]['projection'],actual=actual))
                        raise RuntimeError(f'REPLAY_STATE_MISMATCH:{g["game_id"]}:{f}')
                    phase=f%4
                    for s in (0,1):
                        state=dict(control_state(current[AGENTS[s]],segment),character=1)
                        native=decode_shared(current[AGENTS[s]],schema=SHARED)
                        feature=builders[phase][s].build(current[AGENTS[s]][:PUBLIC_FEATURES],native,
                            segment=segment,control=controllers[phase][s].context())
                        label=byframe.get((f,s))
                        if label and not controllers[phase][s].allows(label['action'],1):
                            raise RuntimeError('Admitted label overlaps protected executor')
                        features[phase][s].append(feature);actions[phase][s].append(-1 if label is None else label['action'])
                        valid[phase][s].append(label is not None);contexts[phase][s].append(label)
                        if label:
                            controllers[phase][s].select(label['action'],state);receipts_until[phase][s]=label['receipt']['end_frame']
                    for phase in range(4):
                        for s in (0,1):
                            if f<receipts_until[phase][s]:
                                generated=controllers[phase][s].tick(control_state(current[AGENTS[s]],segment))
                                if tuple(decode_action(generated).inputs)!=tuple(g['records'][f]['consumed'][s]):
                                    raise RuntimeError(f'NATIVE_FEATURE_EXPORT_RECIPE_MISMATCH:{f}:seat{s}')
                    result=step_native_commands(learning,{0:dict(zip(AGENTS,g['records'][f]['proposed']))})
                    current=result[0][0];info=result[4][0][AGENTS[0]]
                    if any(result[2][0].values()) or any(result[3][0].values()):
                        raise RuntimeError('Export suffix unexpectedly terminated')
                    for phase in range(4):
                        for s in (0,1):controllers[phase][s].observe(info['native_combat_events'],s,control_state(current[AGENTS[s]],segment))
                if digest(projection(decode_shared(current[AGENTS[0]],schema=SHARED)))!=g['references'][frames]['digest']:
                    raise RuntimeError('Final exported frame parity failed')
                shard=out/(g['game_id']+'.npz')
                np.savez_compressed(shard,observations=np.asarray(features,np.float32),
                    actions=np.asarray(actions,np.int64),valid=np.asarray(valid,bool))
                atomic_json(out/(g['game_id']+'-labels.json'),dict(contexts=contexts))
                case=dict(game_id=g['game_id'],split=entry['split'],frames=frames,shard=shard.name,phases=[0,1,2,3],
                    sha256=sha256(shard),valid_labels=int(np.asarray(valid).sum()),seconds=time.perf_counter()-t,
                    native_parity='PASS_EVERY_FRAME',executor_inputs='PASS_EVERY_ADMITTED_RECIPE',
                    labels=entry['labels'],labels_sha256=entry['labels_sha256'])
                report['cases'].append(case);atomic_json(out/'progress.json',report)
                print(json.dumps(case),flush=True)
        report['status']='PASS_NATIVE_FEATURE_EXPORT'
        report['phase_contract']='Four4F streams starting at native0/1/2/3; cold learner LSTM at each stream origin, NOT four native resets. Each event supervised once at its exact onset.'
    except Exception as error:
        report.update(status='BLOCKED',error=repr(error));raise
    finally:
        report.update(seconds=time.perf_counter()-started,private_dll_restored=sha256(dll)==original,
                      dataset=str(args.dataset.resolve()),dataset_sha256=sha256(args.dataset/'dataset.json'))
        atomic_json(out/'report.json',report)
        if not report['private_dll_restored']:raise RuntimeError('Private DLL restoration failed')


def train(args):
    from gymnasium import spaces
    import gymnasium as gym
    from stable_baselines3.common.vec_env import DummyVecEnv
    from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO,RecurrentAction63Policy,SequenceActorBC,recurrent_policy_kwargs,causal_actor_distribution
    from soku_rl.rl.ppo import parameter_hash
    from soku_rl.rl.action63 import CONTROL_INDEX
    out=fresh(args.output);run_identity=pin_identity(out);report=read_json(args.features/'report.json')
    if report['status']!='PASS_NATIVE_FEATURE_EXPORT' or report.get('schema')!=SCHEMA:
        raise ValueError('Current four-phase native feature export must pass first')
    if not 1<=args.epochs<=10:raise ValueError('Bounded1..10epochs only')
    torch.set_num_threads(1); torch.manual_seed(args.seed)
    from soku_rl.rl.event_training_data import bind_features
    episodes,target_admission=bind_features(args.features,report,args.labels_dataset)
    atomic_json(out/'target-admission.json',target_admission)
    if not any(e['split']=='train' and e['valid'].any() for e in episodes) or not any(e['split']=='validation' and e['valid'].any() for e in episodes):
        raise ValueError('Independent whole-game train and validation event labels required')
    class OfflineSpec(gym.Env):
        observation_space=spaces.Box(-np.inf,np.inf,(1481,),np.float32);action_space=spaces.Discrete(63)
        def reset(self,seed=None,options=None):return episodes[0]['obs'][0].copy(),{}
        def step(self,action):raise RuntimeError('Offline demonstrations cannot enter PPO rollout')
    model=Action63RecurrentPPO(RecurrentAction63Policy,DummyVecEnv([OfflineSpec,OfflineSpec]),
        device=args.device,seed=args.seed,learning_rate=3e-5,n_steps=256,batch_size=256,n_epochs=4,
        gamma=1,gae_lambda=.99,clip_range=.2,ent_coef=.01,policy_kwargs=recurrent_policy_kwargs())
    original={k:v.detach().clone() for k,v in model.policy.state_dict().items()}
    model.save(out/'initial');bc=SequenceActorBC(model,coefficient=1,learning_rate=args.learning_rate)
    def score(split,shuffle=False):
        count=0;nll=0.;correct=0;bygroup={};predictions=Counter();targets=Counter()
        model.policy.set_training_mode(False)
        with torch.no_grad():
            for e in episodes:
                if e['split']!=split:continue
                memory=(torch.zeros(1,1,256,device=model.device),torch.zeros(1,1,256,device=model.device))
                values=e['obs']
                if shuffle:
                    values=values[np.random.default_rng(args.seed).permutation(len(values))].copy()
                    values[:,CONTROL_INDEX:CONTROL_INDEX+4]=e['obs'][:,CONTROL_INDEX:CONTROL_INDEX+4]
                x=torch.as_tensor(values,device=model.device);starts=torch.zeros(len(x),device=model.device);starts[0]=1
                distribution,_=causal_actor_distribution(model.policy,x,memory,starts)
                valid=torch.as_tensor(e['valid'],device=model.device);target=torch.as_tensor(e['actions'],device=model.device)
                logits=distribution.distribution.logits[valid];labels=target[valid]
                if 'acceptable_actions' in e:
                    accepted=torch.as_tensor(e['acceptable_actions'],device=model.device)[valid]
                    losses=-torch.logsumexp(logits.masked_fill(~accepted,-torch.inf),dim=1)
                    ok=accepted.gather(1,logits.argmax(1)[:,None]).flatten()
                    for row in accepted.cpu().numpy():
                        for a in np.flatnonzero(row):targets[int(a)]+=1/int(row.sum())
                else:
                    losses=-logits.gather(1,labels[:,None]).flatten();ok=logits.argmax(1)==labels
                    targets.update(labels.cpu().tolist())
                predictions.update(logits.argmax(1).cpu().tolist())
                nll+=float(losses.sum());correct+=int(ok.sum());count+=len(labels)
                admitted=[g for g,v in zip(e['groups'],e['valid']) if v]
                for i,g in enumerate(admitted):
                    b=bygroup.setdefault(g,dict(labels=0,nll_sum=0.,correct=0))
                    b['labels']+=1;b['nll_sum']+=float(losses[i]);b['correct']+=int(ok[i])
        return dict(labels=count,nll=nll/count,accuracy=correct/count,
            predictions=dict(predictions),targets=dict(targets),observation_shuffle=shuffle,
            by_group={k:dict(labels=v['labels'],nll=v['nll_sum']/v['labels'],accuracy=v['correct']/v['labels']) for k,v in bygroup.items()})
    metrics=[dict(epoch=0,train=score('train'),validation=score('validation'))]
    best=metrics[0]['validation']['nll'];model.save(out/'best')
    start=time.perf_counter();rng=np.random.default_rng(args.seed)
    for epoch in range(1,args.epochs+1):
        updates=0;norms=[];epoch_valid=[e['valid'].copy() for e in episodes]
        for ei in rng.permutation(len(episodes)):
            e=episodes[ei]
            if e['split']!='train':continue
            for first in range(0,len(e['obs']),args.sequence_length):
                last=min(len(e['obs']),first+args.sequence_length)
                starts=np.zeros(last-first,np.float32);starts[0]=int(first==0)
                kwargs={}
                if first:
                    ps=np.zeros(first,np.float32);ps[0]=1
                    kwargs=dict(prefix=e['obs'][:first],prefix_starts=ps)
                if 'acceptable_actions' in e:
                    kwargs['acceptable_actions']=e['acceptable_actions'][first:last]
                result=bc.step(e['obs'][first:last],e['actions'][first:last],epoch_valid[ei][first:last],starts,**kwargs)
                updates+=int(result['updated'])
                if result['updated']:norms.append(result['gradient_norm'])
        row=dict(epoch=epoch,updates=updates,mean_preclip_gradient_norm=float(np.mean(norms)) if norms else None,
                 train=score('train'),validation=score('validation'))
        metrics.append(row)
        if row['validation']['nll']<best:best=row['validation']['nll'];model.save(out/'best')
        atomic_json(out/'metrics.json',metrics);print(json.dumps(row),flush=True)
    model.save(out/'final')
    protected=('lstm_critic.','value_net.','mlp_extractor.value_net.')
    if any(not torch.equal(v,model.policy.state_dict()[k]) for k,v in original.items() if k.startswith(protected)):
        raise RuntimeError('BC changed critic-exclusive parameters')
    loaded=Action63RecurrentPPO.load(out/'final.zip',device=args.device)
    if parameter_hash(loaded.policy)!=parameter_hash(model.policy):raise RuntimeError('Checkpoint reload mismatch')
    actor_change=sum(float((model.policy.state_dict()[k]-v).square().sum()) for k,v in original.items())**.5
    target_counts=metrics[-1]['train']['targets'];majority=max(target_counts,key=target_counts.get)
    majority_baseline={split:sum(int(e['acceptable_actions'][e['valid'],int(majority)].sum())
        if 'acceptable_actions' in e else int((e['actions'][e['valid']]==int(majority)).sum())
        for e in episodes if e['split']==split)/metrics[-1][split]['labels']
        for split in ('train','validation')}
    parameter_groups={}
    for prefix in ('features_extractor.','lstm_actor.','action_net.','state_branch.','lstm_critic.','value_net.'):
        old=[v for k,v in original.items() if k.startswith(prefix)]
        changes=[model.policy.state_dict()[k]-v for k,v in original.items() if k.startswith(prefix)]
        change=sum(float(v.square().sum()) for v in changes)**.5
        norm=sum(float(v.square().sum()) for v in old)**.5
        parameter_groups[prefix]=dict(change_l2=change,relative_l2=change/max(norm,1e-12))
    atomic_json(out/'report.json',dict(status='PASS_BOUNDED_EVENT_BC',schema=SCHEMA,identity=run_identity,seed=args.seed,
        features=str(args.features.resolve()),feature_report_sha256=sha256(args.features/'report.json'),
        epochs=args.epochs,learning_rate=args.learning_rate,bc_coefficient=1,sequence_length=args.sequence_length,
        maximum_movement_label_fraction=None,sample_weights='all admitted events1; no extra attack multiplier',
        target_admission=target_admission,
        metrics=metrics,seconds=time.perf_counter()-start,bc_updates=bc.updates,parameter_change_l2=actor_change,
        critic_exclusive_unchanged=True,shared_encoder_changes_can_affect_values=True,
        parameter_groups=parameter_groups,constant_action_baseline=dict(action=int(majority),accuracy=majority_baseline),
        final_validation_shuffled_observations=score('validation',shuffle=True),
        checkpoint_reload='PASS',ppo_rollouts=0,
        loss='mean -log(sum acceptable action probabilities); w=1',
        caveat='Engineering/limited offline evidence only; no combat-strength claim.'))


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('index');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--numbers');p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('export');p.add_argument('--dataset',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--game-template',type=Path,required=True);p.add_argument('--numbers');p.add_argument('--frames',type=int,default=2048)
    p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('train');p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--labels-dataset',type=Path,required=True,
        help='Explicit native-settlement or legacy charge-equivalence dataset.json; no implicit old-label path')
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--sequence-length',type=int,default=64)
    p.add_argument('--learning-rate',type=float,default=.001);p.add_argument('--seed',type=int,default=20261026)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args();globals()[args.mode](args)


if __name__=='__main__':main()
