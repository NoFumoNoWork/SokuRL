"""Lossless diagnostics of data already supplied to PPO; no native reads."""
import gzip,json
from pathlib import Path
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.source_stream import atomic_json

KINDS={'ACTION_TRANSITION','HIT_RESOLUTION','BLOCK_HIGH_RESOLUTION','BLOCK_LOW_RESOLUTION','OBJECT_CREATED'}


class PolicyContextLog(BaseCallback):
    def __init__(self,folder,*,training_tensors=False):
        super().__init__();self.folder=Path(folder);self.rows=[];self.sequence=0;self.events=None
        self.training_tensors=training_tensors

    def _on_rollout_start(self):
        if self.rows or self.events is not None:raise RuntimeError('Unpublished diagnostic rollout')
        self.folder.mkdir(parents=True,exist_ok=True);self.sequence+=1
        self.policy_hash=parameter_hash(self.model.policy)
        self.events=gzip.open(self.folder/f'rollout-{self.sequence:05d}.jsonl.gz','xt',encoding='utf8')

    def _on_step(self):
        obs=self.locals['obs_tensor'].detach().cpu().numpy().copy()
        actions=np.asarray(self.locals['actions']).reshape(-1).copy();done=np.asarray(self.locals['dones']).copy()
        starts=self.model._last_episode_starts.copy();infos=self.locals['infos']
        if obs.shape!=(self.model.n_envs,1481) or actions.shape!=(self.model.n_envs,):
            raise ValueError('Exact current PPO observation/action lanes required')
        index=len(self.rows);self.rows.append((obs,actions,starts,done))
        for lane,info in enumerate(infos):
            frames=info['decision_frame_infos']
            record=dict(step=index,lane=lane,frame_after=info['frame'],learner_seat=info['learner_seat'],
                segment=info['segment'],
                events=[e for frame in frames for e in frame['native_combat_events'] if e['kind'] in KINDS])
            self.events.write(json.dumps(record)+'\n')
        return True

    def _publish(self,complete):
        if self.events is None:return
        self.events.close();self.events=None
        if self.rows:
            prefix=self.folder/f'rollout-{self.sequence:05d}'
            np.savez_compressed(str(prefix)+'.npz',obs=np.stack([r[0] for r in self.rows]),
                actions=np.stack([r[1] for r in self.rows]),episode_starts=np.stack([r[2] for r in self.rows]),
                dones=np.stack([r[3] for r in self.rows]))
            training=None
            if complete and self.training_tensors:
                buffer=self.model.rollout_buffer
                if not buffer.full or len(self.rows)!=buffer.buffer_size:
                    raise RuntimeError('Only completed actual PPO buffers can be exported')
                from soku_rl.rl.settlement_labels import sha256
                path=Path(str(prefix)+'.training.npz')
                arrays={name:getattr(buffer,name).copy() for name in ('rewards','values','log_probs','advantages','returns','durations')}
                arrays.update({name:getattr(buffer,name)[0].copy() for name in ('hidden_states_pi','cell_states_pi','hidden_states_vf','cell_states_vf')})
                np.savez_compressed(path,**arrays)
                training=dict(path=path.name,sha256=sha256(path),
                    note='Exact pre-update buffer, unnormalized GAE; minibatch normalization occurs inside PPO. Partial tails are not exported.')
            atomic_json(Path(str(prefix)+'.json'),dict(schema='actual_student_policy_context_v1',
                decisions=len(self.rows),lanes=self.model.n_envs,full_rollout=complete,
                policy_parameter_hash=self.policy_hash,training_counter_after=self.model.num_timesteps,
                training_tensors=training,
                note='Exact pre-action actor input and submitted commands; native events copied from existing info. Match identity is lane+segment, joined to terminal context; no invented nonterminal context.'))
        self.rows=[]

    def _on_rollout_end(self):self._publish(True)
    def _on_training_end(self):self._publish(False)
