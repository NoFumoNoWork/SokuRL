"""Bounded training on source intentions, not claims of native move acceptance."""
import copy
import hashlib

import numpy as np
import torch

from soku_rl.policy.god.node_following import NODES, SCRIPT
from soku_rl.policy.god.source_adapter import SOURCES, digest
from soku_rl.rl.node_commands import command_for_branch
from soku_rl.rl.online_teacher import actor_parameters
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.source_dagger import SourceDAgger
from soku_rl.rl.source_dataset import validate_source_rows


CONTRACT = 'student_state_exact_source_intention_training_v1'


def actor_hash(policy):
    selected = {id(p) for p in actor_parameters(policy)}
    result = hashlib.sha256()
    for name, parameter in sorted(policy.named_parameters()):
        if id(parameter) in selected:
            result.update(name.encode())
            result.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            tree_equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(
            tree_equal(a, b) for a, b in zip(left, right))
    return left == right


def critic_state(policy):
    prefixes = ('value_net.', 'mlp_extractor.value_net.')
    if not policy.share_features_extractor:
        prefixes += ('vf_features_extractor.',)
    return {k: v.detach().clone() for k, v in policy.state_dict().items()
            if k.startswith(prefixes)}


def validate_training_rows(rows, compiler,*,allow_attack_requests=False,observation_width=3539):
    """Validate every row, never turn a missing label into a replacement action."""
    if not rows:
        raise RuntimeError('BLOCKED: no fresh trusted source labels in this student rollout')
    finite = []
    seen = set()
    for row in rows:
        context = row['context']
        x = row['observation'].unpack()
        action = row['action']
        if (x.shape != (observation_width,) or x.dtype != np.float32 or not np.isfinite(x).all()
                or type(action) is not int or not 0 <= action < 620 or action % 4
                or context.get('actor_source') != 'student'
                or context.get('label_source') != 'STUDENT_STATE_DAGGER'
                or context.get('valid') is not True or context.get('teacher_action') != action):
            raise ValueError('invalid student source-intention training row')
        identity = tuple(context[k] for k in ('lane', 'episode', 'frame'))
        policy_boundary=bool(allow_attack_requests and context.get('policy_boundary_contract')=='actual_vecenv_decision_v1')
        if (any(type(v) is not int for v in identity) or identity[0] < 0
                or identity[1] < 1 or identity[2] < 0 or (identity[2] % 4 and not policy_boundary)
                or type(context.get('seat')) is not int or context['seat'] not in (0, 1)
                or identity in seen):
            raise ValueError('source label identity/Reset/4F boundary mismatch')
        seen.add(identity)
        if context['reason'] in ('EXACT_FINITE_SOURCE_PROGRAM','EXACT_SOURCE_WAIT_PREFIX',
                                'SOURCE_CHARGED_HOLD_REQUEST','SOURCE_FIXED_WAIT_ATTACK_HOLD_REQUEST'):
            finite.append(row)
            continue
        if context['reason'] != 'EXACT_SOURCE_PROGRAM_DELAY_ZERO':
            raise ValueError('unreviewed source label contract')
        offer = context.get('teacher_node')
        if (not isinstance(offer, dict) or offer.get('node') not in NODES
                or offer.get('source') != '@community/' + SCRIPT
                or offer.get('frame') != identity[2]
                or offer.get('line') != NODES[offer['node']]['line']
                or offer.get('candidates') != list(NODES[offer['node']]['candidates'])
                or digest(compiler.package.files[SCRIPT]) != SOURCES[SCRIPT]):
            raise ValueError('unreviewed source node provenance')
        target, reason = command_for_branch(offer, offer['recommendation'], compiler,policy_boundary=policy_boundary)
        if target != action or reason != context['reason']:
            raise ValueError('source node program/label mismatch')
    if finite:
        validate_source_rows(np.stack([r['observation'].unpack() for r in finite]),
                             np.asarray([r['action'] for r in finite], dtype=np.int64),
                             [r['context'] for r in finite], compiler,allow_wait_prefix=True,
                             allow_attack_requests=allow_attack_requests,width=observation_width)
    return dict(rows=len(rows), finite=len(finite), nodes=len(rows)-len(finite))


class TrainingSourceDAgger(SourceDAgger):
    """Explicit opt-in contract; the older native-acceptance gate is unchanged.

    PPO is still SB3's ordinary student-only update. This audit checks ordering
    and that post-PPO BC leaves exclusive Critic weights and PPO Adam untouched.
    """
    def __init__(self, *args, observation_width=3539, **kwargs):
        if observation_width not in (3539, 3561):
            raise ValueError('versioned 3539 or 3561 source-training observation required')
        self.observation_width = observation_width
        super().__init__(*args, **kwargs)
        self.active_cycle = None
        self.cycle_audits = []

    def begin_cycle(self, model):
        if self.active_cycle is not None or self.samples:
            raise RuntimeError('unfinished cycle or leftover fresh labels')
        self.active_cycle = dict(timesteps=model.num_timesteps, updates=model._n_updates,
                                 policy=parameter_hash(model.policy),
                                 actor=actor_hash(model.policy),
                                 critic=critic_state(model.policy))

    def finish_rollout(self, model, bc, before):
        start = self.active_cycle
        expected = model.n_steps * model.n_envs
        if (start is None or not model.rollout_buffer.full
                or model.num_timesteps-start['timesteps'] != expected
                or model._n_updates <= start['updates']):
            raise RuntimeError('complete fresh student PPO update required before BC')
        validated = validate_training_rows(self.samples, self.compiler,allow_attack_requests=self.attack_requests,
                                          observation_width=self.observation_width)
        post_ppo = parameter_hash(model.policy)
        post_ppo_actor = actor_hash(model.policy)
        critic = critic_state(model.policy)
        adam = copy.deepcopy(model.policy.optimizer.state_dict())
        counters = model.num_timesteps, model._n_updates
        result = super().finish_rollout(model, bc, before)
        if (not tree_equal(critic, critic_state(model.policy))
                or not tree_equal(adam, model.policy.optimizer.state_dict())
                or counters != (model.num_timesteps, model._n_updates)):
            raise RuntimeError('BC modified PPO state or Critic-exclusive parameters')
        audit = dict(contract=CONTRACT, validated=validated,
                     policy_before_ppo=start['policy'], policy_after_ppo=post_ppo,
                     policy_after_bc=parameter_hash(model.policy),
                     actor_before_ppo=start['actor'], actor_after_ppo=post_ppo_actor,
                     actor_after_bc=actor_hash(model.policy),
                     student_transitions=expected, ppo_epoch_delta=model._n_updates-start['updates'],
                     ppo_actor_changed=start['actor'] != post_ppo_actor,
                     ppo_critic_changed=not tree_equal(start['critic'], critic),
                     bc_actor_changed=post_ppo_actor != actor_hash(model.policy),
                     bc_critic_exclusive_unchanged=True, bc_ppo_optimizer_unchanged=True,
                     bc_ppo_counters_unchanged=True, bc_updates=result['bc_updates'])
        self.cycle_audits.append(audit)
        self.active_cycle = None
        return result

    def save_state(self):
        if self.active_cycle is not None:
            raise RuntimeError('only completed phase boundaries can be saved')
        return dict(super().save_state(), source_training_contract=CONTRACT,
                    source_observation_width=self.observation_width,
                    cycle_audits=copy.deepcopy(self.cycle_audits))

    def restore_state(self, state):
        if state.get('source_observation_width',3539) != self.observation_width:
            raise ValueError('source observation width mismatch')
        if state.get('source_training_contract') != CONTRACT:
            raise ValueError('source-intention training contract mismatch')
        super().restore_state(state)
        self.active_cycle = None
        self.cycle_audits = copy.deepcopy(state['cycle_audits'])

    def report(self):
        return dict(super().report(), source_training_contract=CONTRACT,
                    cycle_audits=self.cycle_audits,
                    readiness_scope='bounded source-intention learning, not complete native acceptance')
