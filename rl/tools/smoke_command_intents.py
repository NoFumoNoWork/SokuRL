"""One bounded new-head PPO rollout, known5B fixture, teacher command BC.

No long training or original mechanism measurement; all native data comes from
the existing Platform interfaces. Reports distinguish intent from acceptance.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from train_takeover import game_view, FrameEpisodeRecords
from soku_rl.rl.curriculum import FixedOpponentSchedule
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.intent_commands import CommandDecisionView,migrate_intent_student,load_command_student,teacher_choice,CONTRACT
from soku_rl.policy.god.command_intents import IntentSourceTeacher
from soku_rl.policy.god.native_feedback import NativeTeacherFeedback
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.env.observation.shared_native import decode_shared,SCHEMA
from soku_rl.env.encoding import encode_action
from soku_rl.rl.takeover_training import ActorBC
from soku_rl.rl.ppo import parameter_hash


def json_scalar(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError('unsupported report value: '+type(value).__name__)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    out=Path(args.output).resolve()
    if not out.is_relative_to(root/'rl/runs'):raise ValueError('project-local output required')
    out.mkdir(parents=True,exist_ok=False)
    options=OmegaConf.to_container(OmegaConf.load(args.config),resolve=True)
    cfg=OmegaConf.to_container(OmegaConf.load(options['training_config']),resolve=True)
    if (cfg['episode']['decision_frames']!=1 or cfg['episode']['latency_frames']!=0
            or not 1<=options['teacher_decisions']<=256):
        raise ValueError('bounded existing1F environment required')
    cfg['runtime']['fresh_reset']=True
    os.environ['SOKURL_NATIVE_CPU_FRESH_RESET']='1';os.environ['SOKURL_CPU_RESET_PROCESS_RESTART']='0'
    package=ScriptPackage(cfg['rl']['kickstarting']['teacher']['package'],cfg['rl']['kickstarting']['teacher']['api_source'])
    torch.set_num_threads(4)
    report=dict(status='RUNNING',contract=CONTRACT,seed=options['seed'],training_scope='short correctness only',
                teacher_labels=[],source_identity=package.original_fingerprint)
    source_path=Path(options['student_checkpoint'])
    source_sha=hashlib.sha256(source_path.read_bytes()).hexdigest()
    started=time.perf_counter()
    try:
        with game_view(cfg,out,'intent',options['seed']) as (raw,interface,backend):
            view=CommandDecisionView(raw,interface,package)
            source=PPO.load(source_path,device='cpu')
            # Deliberately bounded engineering smoke, not a tuned experiment.
            source.n_steps=16;source.batch_size=16;source.n_epochs=1
            source.seed=options['seed']
            model=migrate_intent_student(source,view)
            report.update(action_count=model.action_space.n,observation_shape=model.observation_space.shape,
                source_checkpoint_sha256=source_sha,source_head='90 raw inputs',new_head='fresh86 command choices',
                source_optimizer='NOT restored across changed head',catalog=view.catalog)
            model.set_logger(configure(str(out/'scalars'),['csv']))
            before=parameter_hash(model.policy)
            records=FrameEpisodeRecords(out,32768,FixedOpponentSchedule(),cfg['episode']['combat_reward']['scale'])
            model.learn(16,callback=[records,NativeDurationCallback()])
            assert model.num_timesteps==16 and model._n_updates==1
            assert parameter_hash(model.policy)!=before
            report['ppo']=dict(decisions=16,native_frames=int(view.native_frames.sum()),updates=1,teacher_frames=0)
            # Previously verified normal5B fixture, no unknown timing/value inference.
            raw.auto_reset=False
            obs=view.reset();fixture=view.catalog.index(next(e for e in view.catalog if e['name']=='5B'))
            continued=view.catalog.index(next(e for e in view.catalog if e['name']=='CONTINUE'))
            accepts=[]
            for decision in range(4):
                obs,rewards,dones,infos=view.step(np.asarray([fixture if decision==0 else continued]))
                for info in infos[0]['decision_frame_infos']:
                    accepts.extend(e for e in info.get('native_combat_events',()) if e['kind']=='ACTION_TRANSITION'
                        and e.get('attacker_seat')==0 and e.get('accepted') and e.get('action_after')==400)
            if not accepts:raise RuntimeError('known native Marisa5B acceptance did not reproduce')
            report['known5B']=dict(accepted=True,native_events=accepts,decisions=4,frames=16)
            # A new match, new teacher and feedback state; same process fastReset.
            obs=view.reset()
            spec=cfg['rl']['kickstarting']['teacher']
            teacher=IntentSourceTeacher(package,spec['script'],options['seed'],interface,
                initial_action=interface.action(encode_action((0,)*8)),instruction_limit=spec['instruction_limit'])
            current=decode_shared(view.current[0],schema=SCHEMA)
            join=NativeTeacherFeedback(interface,0,raw.reset_infos[0]['segment'],initial_facing=int(current.players[0]['dir']))
            mask=tuple(i not in source.policy.masked_actions for i in range(90))
            latest=teacher.query(view.current[0],schema=SCHEMA,trusted_boundary=True,legal_actions=mask)
            receipts=[];trace=[];samples=[]
            def observe(lane,previous,following,done,info):
                nonlocal latest
                native=decode_shared(following,schema=SCHEMA)
                receipt,boundary,evidence=join.observe(int(native.world['frame']),info['native_combat_events'],
                    int(view.last_primitive_actions[lane]),teacher,native)
                receipts.append(receipt)
                trace.append(dict(frame=int(native.world['frame'])-1,primitive=int(view.last_primitive_actions[lane]),
                    receipt=asdict(receipt),evidence=evidence,advice=latest))
                controller=view.controllers[0]
                owns_plan=bool(controller.execution and controller.catalog[controller.active]['kind'] in ('source','hold'))
                latest=teacher.query(following,schema=SCHEMA,receipt=receipt,trusted_boundary=bool(boundary),
                    legal_actions=mask,terminal=bool(done),command_boundary=int(native.world['frame'])%4==0,
                    executor_has_plan=owns_plan)
            view.frame_observer=observe
            for decision in range(options['teacher_decisions']):
                choice,valid,reason=teacher_choice(latest,teacher,view.controllers[0])
                old=obs[0].copy();start=len(receipts)
                obs,rewards,dones,infos=view.step(np.asarray([choice]))
                consumed=all(r.consumed for r in receipts[start:]) and len(receipts)>start
                if view.controllers[0].execution:
                    view.controllers[0].teacher_plan_trusted=bool(valid and consumed)
                row=dict(decision=decision,choice=int(choice),name=view.catalog[choice]['name'],
                    source='teacher_intent' if valid else 'executor_or_masked',reason=reason,
                    duration=infos[0]['decision_native_frames'],consumed=consumed,valid=bool(valid and consumed))
                report['teacher_labels'].append(row)
                if row['valid']:samples.append((old,int(choice)))
                if dones[0]:break
            view.frame_observer=None
            with (out/'teacher_trace.pkl').open('wb') as stream:
                pickle.dump(dict(schema=CONTRACT,rows=trace,samples=samples),stream,protocol=5)
            report['teacher']=dict(queries=teacher.counts['queries'],frames=len(trace),
                valid_choices=len(samples),rows=len(report['teacher_labels']),
                command_attempts=view.controllers[0].attempts,native_report=teacher.report(),
                source_entries=[e for row in trace for e in row['advice'].get('command_intents',())])
            if not samples:raise RuntimeError('BLOCKED: no valid executed high-level teacher labels')
            # This correctness batch must exercise actual attack labels, not
            # merely the opening movement frames. No training sampler tuning.
            representatives={}
            for observation,choice in samples:
                representatives.setdefault(choice,(observation,choice))
            selected=sorted(representatives.values(),key=lambda row:
                view.catalog[row[1]]['kind'] not in ('source','hold'))[:32]
            if not any(view.catalog[s[1]]['kind'] in ('source','hold') for s in selected):
                raise RuntimeError('BLOCKED: no teacher attack intent observed in bounded native window')
            for index in np.linspace(0,len(samples)-1,min(32-len(selected),len(samples)),dtype=int):
                selected.append(samples[int(index)])
            x=torch.as_tensor(np.stack([s[0] for s in selected]))
            y=torch.as_tensor([s[1] for s in selected],dtype=torch.long)
            bc=ActorBC(model,options['teacher_bc_coef'],options['bc_learning_rate'])
            critic=[p.detach().clone() for p in model.policy.value_net.parameters()]
            bc_rows=[bc.step(x,y) for _ in range(4)]
            assert all(torch.equal(old,p) for old,p in zip(critic,model.policy.value_net.parameters(),strict=True))
            assert bc_rows[-1]['nll']<bc_rows[0]['nll']
            assert model.num_timesteps==16 and model._n_updates==1
            report['bc']=dict(updates=bc_rows,samples=len(y),teacher_frames_in_ppo=0,
                choices=[view.catalog[int(i)]['name'] for i in y])
            model._last_obs=None
            model.save(out/'intent-student.zip')
            restored=load_command_student(out/'intent-student.zip',device='cpu')
            assert np.array_equal(model.predict(obs,deterministic=True)[0],restored.predict(obs,deterministic=True)[0])
            assert hashlib.sha256(source_path.read_bytes()).hexdigest()==source_sha
            report.update(status='PASS_BOUNDED_INTENT_NATIVE',checkpoint_reload=True,source_unchanged=True,
                acceptance_scope='known5B verified; other flags are generic native acceptance,not full move legality',
                limitation='unsupported holds/compound syntax explicitly masked;86head is not90checkpoint continuation')
    except BaseException as error:
        report.update(status='FAIL',error=repr(error));raise
    finally:
        report['seconds']=time.perf_counter()-started
        with (out/'report-state.pkl').open('wb') as stream:
            pickle.dump(report,stream,protocol=5)
        (out/'report.json').write_text(json.dumps(report,indent=2,default=json_scalar),encoding='utf-8')


if __name__=='__main__':main()
