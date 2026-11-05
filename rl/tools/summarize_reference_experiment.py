"""Factual battle and optimizer audit of the bounded A/B/C experiment."""
import argparse,json,gzip,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from audit_guard_context import Match
from diagnose_bc_ppo import COMBAT_AT,STATE_NAMES
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.transition_phase_audit import optimizer_steps
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.source_stream import atomic_json

ROOT=Path(__file__).resolve().parents[2]

def factual_game(prefix):
    meta=json.loads(prefix.with_suffix('.json').read_text());assert meta['complete']
    terminal=meta['terminal'];z=np.load(prefix.with_suffix('.npz'));match=Match(terminal['learner_seat']);occupancy=Counter()
    with gzip.open(prefix.with_suffix('.jsonl.gz'),'rt') as f:records=[json.loads(s) for s in f]
    assert len(records)==len(z['obs'])
    for i,(row,obs) in enumerate(zip(records,z['obs'])):
        assert row['step']==i
        match.observe(row,obs,int(z['actions'][i]),bool(z['episode_starts'][i]),bool(z['dones'][i]))
        flags=dict(zip(STATE_NAMES,obs[COMBAT_AT:COMBAT_AT+len(STATE_NAMES)]))
        pressure=any(flags[k] for k in ('own_damage_reaction_hint','own_guard_action','own_tech_action'))
        dx=abs(float(obs[8]-obs[8+FIGHTER_WIDTH]));occupancy['decisions']+=1
        occupancy['pressure_hint']+=bool(pressure);occupancy['air']+=obs[9]>0
        occupancy['near_ground_no_pressure_hint']+=dx<100 and obs[9]==0 and obs[9+FIGHTER_WIDTH]==0 and not pressure
        occupancy['distance_over400']+=dx>400
    result=match.finish(terminal);settled=match.settled.finish();chains=[c for c in settled['chains'] if c['attacker_seat']==match.seat]
    combos=[c for c in chains if len(c['hits'])>=2];multi=[c for c in chains if len(c['attack_instances'])>=2]
    blocks=[e for e in match.contacts if e['attacker_seat']==match.seat and e['hit_or_block']=='BLOCK']
    blocked_roots={e['attack_instance'] for e in blocks}
    hit_roots={e['attack_instance'] for e in match.contacts if e['attacker_seat']==match.seat and e['hit_or_block']=='HIT' and e['hp_before']>e['hp_after']}
    assert not result['unmatched_damage_roots'],'Diagnostic root association failed; do not infer labels'
    result.update(seed=terminal['seed'],opponent_seed=terminal['opponent_seed'],seat=terminal['seat'],outcome=terminal['outcome'],
        win=terminal['outcome']==('p1_win' if terminal['seat']==0 else 'p2_win'),net_damage=result['damage_dealt']-result['damage_taken'],
        confirmed_damaging_starters=len(chains),multi_hit_combo_damage=sum(c['hp_damage'] for c in combos),
        multi_root_combo_damage=sum(c['hp_damage'] for c in multi),
        block_contacts=len(blocks),blocked_roots=len(blocked_roots),damaging_or_blocked_roots=len(hit_roots|blocked_roots),
        root_followup_fraction=len(multi)/len(chains) if chains else None,
        combo_hits=[len(c['hits']) for c in combos],combo_roots=[len(c['attack_instances']) for c in combos],
        occupancy={k:float(v/occupancy['decisions']) for k,v in occupancy.items() if k!='decisions'})
    return result

def aggregate(games):
    n=len(games);combos=sum(g['multi_hit_combos'] for g in games);roots=sum(g['multi_root_combos'] for g in games)
    chains=sum(g['confirmed_damaging_starters'] for g in games)
    return dict(games=n,wins=sum(g['win'] for g in games),outcomes=dict(Counter(g['outcome'] for g in games)),
        mean_damage=float(np.mean([g['damage_dealt'] for g in games])),mean_taken=float(np.mean([g['damage_taken'] for g in games])),
        mean_net_damage=float(np.mean([g['net_damage'] for g in games])),mean_native_frames=float(np.mean([g['native_frames'] for g in games])),
        confirmed_damaging_starters=chains,starters_per_game=chains/n,confirmed_attack_entries=sum(g['actual_native_attack_entries'] for g in games),
        damaging_hits=sum(g['damaging_hits'] for g in games),hit_roots=sum(g['hit_roots'] for g in games),
        damaging_root_per_entry=sum(g['hit_roots'] for g in games)/sum(g['actual_native_attack_entries'] for g in games),
        blocked_roots=sum(g['blocked_roots'] for g in games),block_contacts=sum(g['block_contacts'] for g in games),
        contact_root_per_entry=sum(g['damaging_or_blocked_roots'] for g in games)/sum(g['actual_native_attack_entries'] for g in games),
        multi_hit_combos=combos,multi_root_combos=roots,root_followup_fraction=roots/chains if chains else None,
        average_multi_hit_combo_damage=sum(g['multi_hit_combo_damage'] for g in games)/combos if combos else None,
        average_multi_root_combo_damage=sum(g['multi_root_combo_damage'] for g in games)/roots if roots else None,
        occupancy={k:float(np.mean([g['occupancy'][k] for g in games])) for k in games[0]['occupancy']})

def checkpoint_replay(run,records):
    results=[];torch.set_num_threads(1)
    for cycle in (0,7):
        item=records[cycle]['models']['after-reference'];path=run/'phase-models'/item['path']
        m=Action63RecurrentPPO.load(path,device='cpu');m.policy.set_training_mode(False)
        number=cycle+2;prefix=run/'policy-context'/f'rollout-{number:05d}'
        receipt=json.loads(prefix.with_suffix('.json').read_text());z=np.load(prefix.with_suffix('.npz'))
        training=np.load(run/'policy-context'/receipt['training_tensors']['path'])
        assert parameter_hash(m.policy)==receipt['policy_parameter_hash']==item['parameter_hash']
        assert optimizer_steps(m)==records[cycle]['adam_after_reference']
        state=RNNStates(tuple(torch.tensor(training[k]) for k in ('hidden_states_pi','cell_states_pi')),
            tuple(torch.tensor(training[k]) for k in ('hidden_states_vf','cell_states_vf')))
        values=[];logp=[]
        with torch.no_grad():
            for i in range(len(z['obs'])):
                x=torch.tensor(z['obs'][i]);starts=torch.tensor(z['episode_starts'][i],dtype=torch.float32)
                pi,vf,state=m.policy._latents(x,state,starts)
                distribution=m.policy._distribution(x,pi)
                values.append(m.policy.value_net(vf).flatten().numpy())
                logp.append(distribution.log_prob(torch.tensor(z['actions'][i],dtype=torch.long)).numpy())
        ve=float(abs(np.stack(values)-training['values']).max());le=float(abs(np.stack(logp)-training['log_probs']).max())
        if ve>3e-5 or le>3e-5:raise RuntimeError('Checkpoint differs from actual subsequent rollout')
        results.append(dict(cycle=cycle,next_rollout=number,value_max_error=ve,old_logprob_max_error=le,adam_steps_match=True))
    return results

def phase_metrics(records):
    result={}
    for group in ('actor_only','shared_encoder','critic_only'):
        ppo=np.array([r['ppo_adam_parameter_change'][group]['delta_l2'] for r in records]);ref=np.array([r['reference_sgd_parameter_change'][group]['delta_l2'] for r in records])
        cosine=[r['reference_sgd_parameter_change'][group]['cosine_to_reference'] for r in records]
        following=[r['ppo_adam_parameter_change'][group]['cosine_to_reference'] for r in records[1:]]
        result[group]=dict(mean_ppo_adam_delta_l2=float(ppo.mean()),mean_reference_sgd_delta_l2=float(ref.mean()),
            same_round_ref_opposes_ppo=sum(v is not None and v<0 for v in cosine),
            next_round_ppo_opposes_prior_ref=sum(v is not None and v<0 for v in following),
            ref_vs_ppo_cosines=cosine,next_ppo_vs_prior_ref_cosines=following)
    shifts=[r['value_change_reference'] for r in records]
    return dict(parameters=result,critic_reference_value_rms_mean=float(np.mean([v['rms_delta'] for v in shifts])),
        critic_reference_value_rms_max=max(v['rms_delta'] for v in shifts),
        rounds_old_return_mse_worsens=sum(v['mse_after_to_old_rollout_return']>v['mse_before_to_old_rollout_return'] for v in shifts),
        old_return_mse_deltas=[v['mse_after_to_old_rollout_return']-v['mse_before_to_old_rollout_return'] for v in shifts],
        max_actual_lstm_rebuild_error=max(r.get('rebuilt_lstm_max_error',0) for r in records),
        max_pre_value_reconstruction_error=max(r['pre_value_reconstruction_max_error'] for r in records))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();campaign=args.campaign.resolve();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    out.mkdir(parents=True);result=dict(status='ANALYZING',groups={},sealed_test_used=False,new_training_updates=0)
    for name in ('A','B','C'):
        run=campaign/name;r=json.loads((run/'report.json').read_text());assert len(r['cycles'])==16
        games=[factual_game(p.with_suffix('')) for p in sorted((run/'after-context').glob('*.json'))]
        assert len(games)==8
        records=json.loads((run/'phase-models/records.json').read_text())
        result['groups'][name]=dict(native=aggregate(games),games=games,phase_audit=phase_metrics(records),
            checkpoint_replay=checkpoint_replay(run,records),training_games=len(r['training_games']),
            sampled_transitions=r['student_transitions'],native_training_frames=r['native_frames'],ppo_epochs=r['ppo_updates'],
            reference_sgd_updates=r.get('reference_progress',{}).get('updates',0),pilot_gate=r['pilot_gate'])
        atomic_json(out/'partial.json',result)
    baseline=[factual_game(p.with_suffix('')) for p in sorted((campaign/'A/before-context').glob('*.json'))]
    baseline_keys=[(g['seed'],g['seat'],g['opponent_seed']) for g in baseline]
    for group in result['groups'].values():
        assert baseline_keys==[(g['seed'],g['seat'],g['opponent_seed']) for g in group['games']], 'Frozen battle conditions differ'
    result.update(status='PASS_FACTUAL_ABC_AUDIT',baseline=aggregate(baseline),baseline_games=baseline,
        caveats=['Nearby/ground/no-pressure is an occupancy proxy, not a validated legal/profitable window.',
            'Native damaging chain heads count confirmed starters; native multi-root chains evidence followups. They are not expert operation labels.',
            'A cosine measures parameter direction, not whether updates are correct or cancel functionally.',
            'Old-return MSE measures fit to the same recorded PPO targets, not true value accuracy of the new policy.',
            'Eight frozen games/four world seed clusters per group are preliminary; no long-run reward-transition claim.',
            'All frozen native evaluations use deterministic=True; stochastic training trajectories are separate.'])
    atomic_json(out/'report.json',result);print(result['status'])

if __name__=='__main__':main()
