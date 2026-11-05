"""Exactly five current1481 frozen matches, matching the history-group pairs."""
import time
from collections import Counter
import numpy as np
from finetune_event_choice import native_view,terminal_row,evaluation_contract
from train_position_residual_ppo import PAIRS
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.source_stream import atomic_json

def evaluate_five(model,cfg,out,phase,scripts,report):
    if model.observation_space.shape!=(1481,):raise ValueError('Explicit1481 control evaluator required')
    before=parameter_hash(model.policy);counters=(model.num_timesteps,model._n_updates);rows=[]
    with native_view(cfg,out,phase,PAIRS[0][0],1,scripts) as(raw,view,backend):
        raw.auto_reset=False;model.policy.set_training_mode(False)
        report['evaluation_runtime_identity']=backend.identity
        for seed,seat in PAIRS:
            raw.player=seat;raw.rng=np.random.default_rng(seed^0x51A7);view.seed(seed)
            obs=view.reset();memory=None;starts=np.ones(1,bool);choices=Counter();xs=[];acts=[];began=time.perf_counter()
            for decision in range(cfg['episode']['max_frames']):
                xs.append(obs[0].copy())
                actions,memory=model.predict(obs,state=memory,episode_start=starts,deterministic=True)
                choices[int(actions[0])]+=1;acts.append(int(actions[0]));obs,_,dones,infos=view.step(actions);starts=dones
                if decision%128==0:atomic_json(out/'live.json',dict(phase=phase,completed_games=len(rows),seed=seed,seat=seat,frame=infos[0]['frame']))
                if dones[0]:
                    rows.append(dict(terminal_row(infos[0]),seed=seed,seat=seat,decisions=decision+1,
                        actions=dict(choices),seconds=time.perf_counter()-began))
                    folder=out/(phase+'-context');folder.mkdir(exist_ok=True)
                    np.savez_compressed(folder/f'game-{len(rows)-1:03d}.npz',obs=np.stack(xs),actions=np.asarray(acts,np.int64))
                    atomic_json(out/(phase+'.json'),dict(status='RUNNING',games=rows));break
            else:raise RuntimeError('Existing explicit native horizon exceeded')
    if parameter_hash(model.policy)!=before or counters!=(model.num_timesteps,model._n_updates):raise RuntimeError('Evaluation changed learner')
    result=dict(status='PASS_FROZEN_NATIVE_EVALUATION',games=rows,parameter_hash=before,
        evaluation_contract=evaluation_contract(cfg),deterministic=True,teacher_controls_student=False,
        training_games=0,policy_updates=0,mean_damage=float(np.mean([g['reward_parts']['damage_dealt'] for g in rows])),
        mean_damage_taken=float(np.mean([g['reward_parts']['damage_taken'] for g in rows])),
        wins=sum(g['outcome']==f"p{g['seat']+1}_win" for g in rows))
    atomic_json(out/(phase+'.json'),result);return result
