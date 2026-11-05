"""Progress/checkpoint bookkeeping only; no teacher, labels or BC calls."""
from soku_rl.rl.source_training import actor_hash,critic_state,tree_equal


class PurePPOAudit:
    def __init__(self):
        self.completed_rollouts=0
        self.updates=[]
        self.samples=[]

    def metrics(self,model):
        return dict(rows=0,teacher_enabled=False)

    def finish_rollout(self,model,bc,before):
        if bc.coefficient!=0 or bc.updates!=0:
            raise RuntimeError('Pure PPO must have no BC updates')
        result=dict(rollout=self.completed_rollouts,rows=0,bc_updates=0,
            teacher_queries=0,teacher_enabled=False,bc_actor_changed=False,
            ppo_actor_changed=actor_hash(model.policy)!=self.cycle_start_actor,
            ppo_critic_changed=not tree_equal(critic_state(model.policy),self.cycle_start_critic),
            ppo_update_seconds=self.last_ppo_seconds)
        self.updates.append(result);self.completed_rollouts+=1
        return result

    def save_state(self):
        return dict(mode='PURE_PPO_NO_TEACHER_V1',completed_rollouts=self.completed_rollouts)

    def restore_state(self,state):
        if (state.get('mode')!='PURE_PPO_NO_TEACHER_V1'
                or type(state.get('completed_rollouts')) is not int or state['completed_rollouts']<0):
            raise ValueError('Pure PPO checkpoint contract mismatch')
        self.completed_rollouts=state['completed_rollouts']

    def report(self):
        return dict(teacher_enabled=False,teacher_queries=0,valid_labels=0,bc_updates=0,
            completed_updates=self.completed_rollouts)
