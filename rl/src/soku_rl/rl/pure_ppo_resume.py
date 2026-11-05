"""Strict objective-matched completed-stage PPO continuation; never fresh Adam."""
from pathlib import Path
import numpy as np
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import read_json,sha256,check_file
from soku_rl.rl.guard_resume import remaining_quota

ROOT=Path(__file__).resolve().parents[4]
PRE_WINDOW_SOURCE_SHA256={'rl/tools/event_bc.py':'f741f6f9b0fa7af671bfd094cc9a79be156852fcdd703362c0e92481955ba4c0','rl/src/soku_rl/rl/pure_ppo_resume.py':'322ebb3c61e763f4222442c55e7ba092606bd6499d67c9db68d8f2a5fb339445','rl/src/soku_rl/rl/ppo_reference.py':'b7f5f37515a31f901a4e25dccdcda260330ec7bc98a98757fd7d42b7f49465e1'}

PRE_FIXED_SCHEDULE_SHA256='a64ddf556216d2c0bf91c36821f8692f6d4b228ce8a376e385cd21dae8556643'
PRE_FIXED_REFERENCE_SHA256='3b0ae072f2b8415a38937a7b176dd9f879b982b879645ec966855fe3dc8574d2'

PRE_300_CAP_SHA256='ffc7d2fdaf0dda01b025f79a63b378ea57e54640dbd5a3869268882ee7d7d8fd'


def resume_completed_pure(folder,checkpoint,env,reference_sha256,settings,requested,*,reference_identity=None,training_game_cap=200,allow_reference_schedule_migration=False,allow_reference_window_migration=False):
    folder=Path(folder).resolve();checkpoint=Path(checkpoint).resolve()
    if not folder.is_relative_to(ROOT/'rl/runs') or checkpoint!=folder/'final.zip':
        raise ValueError('Explicit completed project-local final checkpoint required')
    report=read_json(folder/'report.json')
    reference_mode=reference_identity is not None
    if type(training_game_cap) is not int or training_game_cap not in (200,300):
        raise ValueError('Explicit supported cumulative cap200 or300 required')
    if training_game_cap==300 and not reference_mode:
        raise ValueError('The300-game extension is for completed reference continuation only')
    expected='PASS_BOUNDED_REFERENCE_PPO' if reference_mode else 'PASS_BOUNDED_BC_TO_PPO'
    if (report['status']!=expected or report['teacher_bc']!=reference_mode
            or report['teacher_controls_student'] or not report['private_dll_restored']
            or not report['checkpoint_restore'] or report.get('key_retention') is not None
            or report.get('reference_retention')!=reference_identity):
        raise ValueError('Only a passed completed matching PPO objective may continue')
    if reference_mode:
        from soku_rl.rl.ppo_reference import validate_joint
        joint=validate_joint(folder,reference_identity)
        if (joint['num_timesteps']!=report['student_transitions'] or joint['ppo_updates']!=report['ppo_updates']
            or joint['parameter_hash']!=report['cycles'][-1]['parameter_hash']):
            raise ValueError('Joint reference counters differ from stage report')
    if report.get('reference_bc_sha256',report['checkpoint_sha256'])!=reference_sha256:
        raise ValueError('Protected BC lineage changed')
    if settings!=report['settings']:raise ValueError('PPO settings changed during continuation')
    completed=report['cumulative_training_games'];remaining_quota(completed,requested,cap=training_game_cap)
    identity=read_json(folder/'identity.json')
    migrations={}
    for name,digest in identity['files'].items():
        check_file(folder/'code'/name,digest)
        # This approved driver migration only adds strict continuation wiring.
        normalized=name.replace('\\','/')
        if normalized=='rl/src/soku_rl/rl/pure_ppo_resume.py' and digest==PRE_300_CAP_SHA256:
            migrations[normalized]=dict(from_sha256=digest,to_sha256=sha256(ROOT/name),
                reason='Authorized explicit300 cumulative-cap adapter; archived original verified')
        elif (allow_reference_schedule_migration and reference_mode and
              (normalized,digest) in (
                  ('rl/src/soku_rl/rl/pure_ppo_resume.py',PRE_FIXED_SCHEDULE_SHA256),
                  ('rl/src/soku_rl/rl/ppo_reference.py',PRE_FIXED_REFERENCE_SHA256))):
            migrations[normalized]=dict(from_sha256=digest,to_sha256=sha256(ROOT/name),
                reason='Explicit constant-reference fork; archived original verified; parent objective restored first')
        elif (allow_reference_window_migration and reference_mode
              and PRE_WINDOW_SOURCE_SHA256.get(normalized)==digest):
            migrations[normalized]=dict(from_sha256=digest,to_sha256=sha256(ROOT/name),
                reason=('Authorized mutable private config isolation fix; only immutable archives linked' if normalized=='rl/tools/event_bc.py' else 'Authorized optional same-window coverage fork; archived original verified before strict objective restore'))
        elif normalized!='rl/tools/finetune_event_choice.py':check_file(ROOT/name,digest)
    source=Action63RecurrentPPO.load(checkpoint,device='cpu')
    actual={k:getattr(source,k) for k in ('learning_rate','n_steps','batch_size','n_epochs',
        'gamma','gae_lambda','ent_coef')}
    actual['clip_range']=float(source.clip_range(1))
    if actual!=settings:raise ValueError('Serialized PPO settings disagree with receipt')
    if (source._n_updates!=report['ppo_updates'] or source.num_timesteps!=report['student_transitions']
            or parameter_hash(source.policy)!=report['cycles'][-1]['parameter_hash']
            or not source.policy.optimizer.state):
        raise ValueError('Completed policy/Adam/counter receipt mismatch')
    model=Action63RecurrentPPO.load(checkpoint,env=env,device='cpu',force_reset=True)
    if (parameter_hash(source.policy)!=parameter_hash(model.policy)
            or not tree_equal(source.policy.optimizer.state_dict(),model.policy.optimizer.state_dict())
            or (source.num_timesteps,source._n_updates)!=(model.num_timesteps,model._n_updates)):
        raise ValueError('Policy, Adam or counters changed on restore')
    model.rollout_buffer.reset();model._last_obs=None
    model._last_episode_starts=np.ones(env.num_envs,bool)
    shape=(1,env.num_envs,model.policy.lstm_actor.hidden_size)
    zero=lambda:tuple(torch.zeros(shape,device=model.device) for _ in range(2))
    model._last_lstm_states=RNNStates(zero(),zero())
    return model,dict(source_run=str(folder),source_checkpoint_sha256=sha256(checkpoint),
        source_report_sha256=sha256(folder/'report.json'),policy_parameter_hash=parameter_hash(model.policy),
        adam_state_exact=True,previous_completed_games=completed,training_game_cap=training_game_cap,source_migrations=migrations,
        previous_num_timesteps=model.num_timesteps,previous_ppo_updates=model._n_updates,
        fresh_matches_and_zero_lstm=True,old_rollout_discarded=True,
        native_midstage_restore=False,rng='Explicit new stage seed; not bitwise uninterrupted play')
