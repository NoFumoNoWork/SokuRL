"""One real game, parameter-shared learner seats, truthful local truncation."""
import numpy as np
from copy import deepcopy
import time
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv
from soku_rl.env.encoding import AGENTS
from soku_rl.env.observation.shared_native import decode_shared,SCHEMA,PUBLIC_FEATURES
from soku_rl.rl.danger_tokens import DangerBuilder,DangerLayout
from soku_rl.rl.action63 import Action63Controller
from soku_rl.rl.intent_commands import control_state
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.rl.cross_teaching import step_native_commands
from soku_rl.rl.state_pool_runtime import restore_prefix


class LocalPoolVecEnv(VecEnv):
    """Two learner lanes may share a physical game but never recurrent state.

    Parent owns learning/backend resources. This view owns only local episodes.
    Prefix rewards never enter PPO. Existing reward history remains causal.
    """
    render_mode=None

    def __init__(self,learning,package,games,nodes,*,mode='dual',seat=0,length=128,seed=17,branch_reuse=False):
        if mode not in ('dual','fixed_teacher') or seat not in (0,1) or length not in (128,256):
            raise ValueError('Explicit local control mode/seat/window required')
        if not nodes or any(n['split']!='train' for n in nodes):raise ValueError('Training nodes only')
        if type(branch_reuse) is not bool or (branch_reuse and (mode!='dual' or len(nodes)!=1)):
            raise ValueError('Branch reuse requires one explicit node and dual-student control')
        self.branch_reuse=branch_reuse;self.branch_builders=None
        self.learning=learning;self.package=package;self.games=games;self.nodes=nodes
        self.controlled=(0,1) if mode=='dual' else (seat,);self.mode=mode;self.length=length
        self.rng=np.random.default_rng(seed);self.pending=None;self.physical_frames=0
        self.restores=[];self.windows=[];self.current=None
        super().__init__(len(self.controlled),spaces.Box(-np.inf,np.inf,(1481,),np.float32),spaces.Discrete(63))

    def _features(self):
        return np.stack([self.builders[s].build(self.current[AGENTS[s]][:PUBLIC_FEATURES],
            decode_shared(self.current[AGENTS[s]],schema=SCHEMA),segment=self.segment,
            control=self.controllers[s].context()) for s in self.controlled])

    def reset(self):
        if self.pending is not None:raise RuntimeError('Pending local decision')
        self.node=self.nodes[int(self.rng.integers(len(self.nodes)))];self.elapsed=0
        self.controllers=[Action63Controller(SourceCommandCompiler(self.package),audit_feedback=True) for _ in (0,1)]
        self.builders=[DangerBuilder(DangerLayout(0,combat_state=True,current_only=True)) for _ in (0,1)]
        row=dict(node_id=self.node['node_id'],frame=self.node['frame'],game_id=self.node['game_id'])
        if self.branch_reuse and self.branch_builders is not None:
            start=time.perf_counter()
            self.current,infos=self.learning.restore_branch(0)
            self.segment=infos[AGENTS[0]]['segment'];self.actors=[None,None]
            self.builders=deepcopy(self.branch_builders)
            for builder in self.builders:builder.motion.segment=self.segment
            row.update(restore_seconds=time.perf_counter()-start,prefix_frames=0,
                teacher_queries=0,method='NATIVE_BRANCH')
        else:
            self._restore_initial(row)
        self.restores.append(row)
        self.reset_infos=[dict(node_id=self.node['node_id'],seat=s,lstm_reset=True) for s in self.controlled]
        self.window_reward=np.zeros(2)
        return self._features()

    def _restore_initial(self,row):
        def warm(observations,segment):
            for s in self.controlled:
                native=decode_shared(observations[AGENTS[s]],schema=SCHEMA);frame=int(native.world['frame'])
                if frame<self.node['frame'] and frame%4==self.node['frame']%4:
                    self.builders[s].motion.update(native.players,frame,segment)
        self.current,self.actors,self.segment=restore_prefix(self.learning,self.games[self.node['game_id']],
            self.node,self.package,row,on_observation=warm,
            teacher_seats=tuple(s for s in (0,1) if s not in self.controlled))
        if self.branch_reuse:
            self.learning.save_branch(0)
            self.branch_builders=deepcopy(self.builders)
        row['method']='RECORDED_PREFIX_ONCE' if self.branch_reuse else 'RECORDED_PREFIX'

    def step_async(self,actions):
        if self.pending is not None:raise RuntimeError('Overlapping local step')
        actions=np.asarray(actions)
        if actions.shape!=(self.num_envs,) or actions.dtype.kind not in 'iu':raise ValueError('Learner actions required')
        self.pending=actions.copy()

    def step_wait(self):
        if self.pending is None:raise RuntimeError('step_async required')
        actions=self.pending;self.pending=None
        for lane,s in enumerate(self.controlled):
            self.controllers[s].select(int(actions[lane]),dict(control_state(self.current[AGENTS[s]],self.segment),character=1))
        reward=np.zeros(2);terminated=False;native_truncated=False
        for duration in range(1,min(4,self.length-self.elapsed)+1):
            commands=[self.controllers[s].tick(control_state(self.current[AGENTS[s]],self.segment))
                if s in self.controlled else self.actors[s].act(self.current[AGENTS[s]]).command for s in (0,1)]
            result=step_native_commands(self.learning,{0:dict(zip(AGENTS,commands))})
            self.current=result[0][0];self.elapsed+=1;self.physical_frames+=1
            reward+=np.asarray([result[1][0][a] for a in AGENTS])
            events=result[4][0][AGENTS[0]]['native_combat_events']
            for s in self.controlled:self.controllers[s].observe(events,s,control_state(self.current[AGENTS[s]],self.segment))
            terminated=any(result[2][0].values());native_truncated=any(result[3][0].values())
            if terminated or native_truncated:break
        self.window_reward+=reward
        done=terminated or native_truncated or self.elapsed>=self.length
        terminal=self._features();infos=[]
        for lane,s in enumerate(self.controlled):
            info=dict(actor_source='student',learner_seat=s,node_id=self.node['node_id'],
                decision_action=int(actions[lane]),decision_native_frames=duration,
                physical_game=0,local_native_frames=self.elapsed,teacher_executed_student_action=False)
            if done:info.update(terminal_observation=terminal[lane].copy(),**{'TimeLimit.truncated':not terminated})
            infos.append(info)
        if done:
            self.windows.append(dict(node_id=self.node['node_id'],frames=self.elapsed,terminated=terminated,
                truncated=not terminated,reward=self.window_reward.tolist(),mode=self.mode))
            following=self.reset()
        else:following=terminal
        return following,reward[list(self.controlled)].astype(np.float32),np.full(self.num_envs,done,bool),infos

    def close(self):pass  # Session owner closes the physical process.
    def get_attr(self,attr_name,indices=None):return [getattr(self,attr_name) for _ in self._get_indices(indices)]
    def set_attr(self,attr_name,value,indices=None):raise NotImplementedError('No per-seat mutation of shared game')
    def env_method(self,method_name,*args,indices=None,**kwargs):raise NotImplementedError('Use owned public session')
    def env_is_wrapped(self,wrapper_class,indices=None):return [False for _ in self._get_indices(indices)]
