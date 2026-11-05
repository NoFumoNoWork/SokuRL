"""Frozen same-history and paired-native BC/PPO diagnosis; no training or new reads."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from event_bc import package, private_game, identity
from finetune_event_choice import native_view, terminal_row
from train_event_choice import admit
from soku_rl.env.observation.shared_native import decode_shared, SCHEMA
from soku_rl.policy.action63 import ACTIONS, HAS_ATTACK
from soku_rl.rl.actual_execution import MOBILITY_PHASES
from soku_rl.rl.attack_entry_reward import AttackEntryReward, AttackEntryRewardConfig
from soku_rl.rl.combat_context import STATE_NAMES
from soku_rl.rl.danger_contract import FIGHTER_WIDTH, NUMERIC
from soku_rl.rl.danger_tokens import DangerLayout
from soku_rl.rl.event_feature_store import game_episodes
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO, causal_actor_distribution
from soku_rl.rl.settled_combos import SettlementChains
from soku_rl.rl.settlement_labels import read_json, sha256
from soku_rl.rl.source_stream import atomic_json

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/'rl/runs/bc-best-fullgame-ppo32-20261028'
PATHS = [ROOT/'rl/runs/situation-choice720-epoch3-20261028/epoch-003.zip', OLD/'final.zip']
FEATURES = ROOT/'rl/runs/native-features720-isolated-20261027'
DATASET = ROOT/'rl/runs/settlement-labels720-20261027/dataset.json'
COMBAT_AT = DangerLayout(0, combat_state=True, current_only=True).context_width-len(STATE_NAMES)


def input_kind(index):
    name = ACTIONS[index]
    if HAS_ATTACK[index]: return 'attack'
    if name in ('1move', '4move'): return 'backward_guard_input_not_confirmed_block'
    if name == '5move': return 'neutral_or_forced_executor_continuation'
    return 'mobility'


def context_groups(obs, label):
    """Existing native facts/hints, never guessed legal windows or tactics."""
    groups = []
    if label is not None:
        if label['group'] == 'movement': groups.append('spatial_recorded_mobility')
        else:
            fact = label['attack_context']; roles = fact['damage_combo_roles']
            if roles == ['STARTER']: groups.append('attack_native_combo_starter')
            if 'FOLLOWUP' in roles: groups.append('combo_native_followup')
            if not roles and fact['execution']['kind'] == 'HEAD':
                groups.append('attack_execution_head_without_damage_combo_membership')
    flags = dict(zip(STATE_NAMES, obs[COMBAT_AT:COMBAT_AT+len(STATE_NAMES)]))
    if flags['own_damage_reaction_hint'] or flags['own_guard_action'] or flags['own_tech_action']:
        groups.append('pressure_observed_reaction_guard_or_tech')
    return groups


def animation_group(action):
    # Existing combat_context categories and SokuLib Action.hpp; not FREE/LOCKED.
    if 50 <= action < 150: return 'damage_reaction'
    if 150 <= action <= 166: return 'guard_animation'
    if action in (180, 181, 197, 198, 199): return 'tech_animation'
    if 300 <= action < 700: return 'attack_animation'
    if action in MOBILITY_PHASES or 4 <= action <= 10: return 'mobility_animation'
    if action in (0, 1, 2, 3): return 'idle_crouch_stand_not_proven_free'
    return 'other_animation'


def scalar_view(obs):
    own, enemy = [obs[8+s*FIGHTER_WIDTH:8+(s+1)*FIGHTER_WIDTH] for s in (0, 1)]
    return dict(distance=abs(float(enemy[0]-own[0])), own_y=float(own[1]), enemy_y=float(enemy[1]),
                own_action=int(own[len(NUMERIC)+1]), enemy_action=int(enemy[len(NUMERIC)+1]))


def distributions(model, values):
    memory = tuple(torch.zeros(1, 1, 256, device=model.device) for _ in range(2))
    result = []
    with torch.no_grad():
        for at in range(0, len(values), 512):
            x = torch.as_tensor(values[at:at+512], device=model.device)
            starts = torch.zeros(len(x), device=model.device); starts[0] = int(at == 0)
            dist, memory = causal_actor_distribution(model.policy, x, memory, starts)
            result.append(dist.distribution.logits.cpu().numpy())
    return np.concatenate(result)


def fixed(args, out):
    _, entries, cases = admit(FEATURES, DATASET)
    models = [Action63RecurrentPPO.load(p, device='cpu') for p in PATHS]
    for m in models: m.policy.set_training_mode(False)
    hashes = [parameter_hash(m.policy) for m in models]
    ids = sorted(g for g, e in entries.items() if e['split'] == 'validation')
    if args.smoke: ids = ids[:1]
    groups = defaultdict(lambda: dict(n=0, changed=0, target_mass=np.zeros(2), correct=np.zeros(2),
        transitions=Counter(), target_transition=Counter(), source_hit_labels=0, source_damage=0.))
    bygame = {}; started = time.perf_counter()
    with gzip.open(out/'changed-decisions.jsonl.gz', 'wt', encoding='utf8') as changes:
        for gi, game in enumerate(ids):
            local = Counter()
            for ep in game_episodes(FEATURES, cases[game], DATASET.parent, entries[game]):
                if not ep['valid'].any(): continue
                lp = [distributions(m, ep['obs']) for m in models]
                choices = [x.argmax(1) for x in lp]
                for i in np.flatnonzero(ep['valid']):
                    label = ep['contexts'][i]; target = ep['acceptable_actions'][i]
                    cats = ['all_retained_decisions', *context_groups(ep['obs'][i], label)]
                    pair = [int(x[i]) for x in choices]; changed = pair[0] != pair[1]
                    mass = [float(np.exp(x[i, target].astype(np.float64)).sum()) for x in lp]
                    fact = label.get('attack_context')
                    outcome = None if fact is None else {k: fact[k] for k in (
                        'hit_events', 'block_events', 'hp_damage', 'chip_damage', 'damage_combo_roles')}
                    for cat in cats:
                        row = groups[cat]; row['n'] += 1; row['changed'] += changed
                        row['target_mass'] += mass; row['correct'] += [bool(target[x]) for x in pair]
                        row['transitions'][ACTIONS[pair[0]]+' -> '+ACTIONS[pair[1]]] += 1
                        row['target_transition'][input_kind(pair[0])+' -> '+input_kind(pair[1])] += 1
                        if fact: row['source_hit_labels'] += int(fact['hit_events'] > 0); row['source_damage'] += fact['hp_damage']
                    local['labels'] += 1; local['changed'] += changed
                    if changed:
                        changes.write(json.dumps(dict(game=game, seat=ep['seat'], phase=ep['phase'],
                            frame=label['frame'], groups=cats, bc=ACTIONS[pair[0]], ppo=ACTIONS[pair[1]],
                            teacher=label['acceptable_commands'], teacher_probability=mass,
                            state=scalar_view(ep['obs'][i]), source_teacher_native_outcome=outcome,
                            counterfactual_student_native_outcome='NOT_EXECUTED_IN_THIS_RECORDED_STATE'))+'\n')
            bygame[game] = dict(local)
            atomic_json(out/'status.json', dict(status='FIXED_HISTORIES', games=gi+1, total=len(ids),
                seconds=time.perf_counter()-started, pid=os.getpid()))
    result = {}
    for key, row in groups.items():
        n = row['n']
        result[key] = dict(n=n, changed=row['changed'], changed_fraction=row['changed']/n,
            teacher_probability_mean=(row['target_mass']/n).tolist(),
            teacher_probability_change=float(np.diff(row['target_mass']/n)[0]),
            target_membership_accuracy=(row['correct']/n).tolist(),
            action_transitions=dict(row['transitions'].most_common()), kind_transitions=dict(row['target_transition']),
            source_teacher_hit_labels=row['source_hit_labels'], source_teacher_root_damage=row['source_damage'])
    assert hashes == [parameter_hash(m.policy) for m in models]
    atomic_json(out/'report.json', dict(status='PASS_FIXED_CAUSAL_DIAGNOSIS', games=len(ids), groups=result,
        per_game=bygame, checkpoint_hashes=[sha256(p) for p in PATHS], parameter_hashes=hashes,
        policy_updates=0, sealed_test_used=False, seconds=time.perf_counter()-started,
        caveats=['Groups overlap; no-hit execution heads are not declared neutral openers.',
                 'Native source outcomes belong to teacher, not counterfactual BC/PPO actions.',
                 'Followup targets were excluded from original BC objective; this is explicit out-of-objective evaluation.',
                 'Changed choices are not automatically tactical errors; guard direction is not confirmed blocking.']))


class NativeRecorder:
    """Retain public events/states; existing modules define native contact semantics."""
    def __init__(self, folder, seat):
        self.folder = folder; folder.mkdir(); self.seat = seat
        self.chains = SettlementChains()
        self.entries = AttackEntryReward(AttackEntryRewardConfig(attempt_hp=0, entry_hp=0))
        self.events = gzip.open(folder/'events.jsonl.gz', 'wt', encoding='utf8')
        self.frames = []; self.action_entries = []; self.feedback = {}; self.state_counts = Counter()
        self.contacts = []; self.frame = None

    def observe(self, lane, before, after, done, info):
        if lane != 0: raise RuntimeError('One native diagnostic lane only')
        native = decode_shared(after, schema=SCHEMA)
        own, enemy = native.players; frame = int(info['frame'])
        if self.frame is not None and frame != self.frame+1: raise RuntimeError('Nonconsecutive native recording')
        self.frame = frame
        values = (frame, own['act'], enemy['act'], own['x'], own['y'], enemy['x'], enemy['y'],
            own['hp'], enemy['hp'], own['hitstop'], enemy['hitstop'])
        self.frames.append(values); self.state_counts[animation_group(int(own['act']))] += 1
        events = info['native_combat_events']
        self.action_entries.extend(self.entries.step(events, self.seat, frame, int(info['segment']))['entries'])
        for e in events:
            self.events.write(json.dumps(e)+'\n'); self.chains.consume(e)
            if e.get('hit_or_block') in ('HIT', 'BLOCK'): self.contacts.append(e)

    def decision_feedback(self, info):
        for row in info.get('command_feedback_updates', ()):
            self.feedback[(row['segment'], row['attempt_id'])] = row

    def finish(self, info, attempts):
        self.events.close(); settled = self.chains.finish()
        atomic_json(self.folder/'settled.json', settled)
        atomic_json(self.folder/'command-feedback.json', list(self.feedback.values()))
        atomic_json(self.folder/'attempts.json', attempts)
        values = np.asarray(self.frames, dtype=np.float64)
        np.savez_compressed(self.folder/'frames.npz', values=values,
            columns=np.array(['frame','own_act','enemy_act','own_x','own_y','enemy_x','enemy_y',
                              'own_hp','enemy_hp','own_hitstop','enemy_hitstop']))
        if len(values) != info['frame']: raise RuntimeError('Incomplete per-frame coverage')
        chains = [c for c in settled['chains'] if c['attacker_seat'] == self.seat]
        multi = [c for c in chains if len(c['hits']) >= 2]
        linked = [c for c in chains if len(c['attack_instances']) >= 2]
        hits = [e for e in self.contacts if e['attacker_seat'] == self.seat and e['hit_or_block'] == 'HIT'
                and e['hp_before'] > e['hp_after']]
        damaged = sum(c['hp_damage'] for c in chains)
        chip = sum(b['chip_damage'] for b in settled['blocks'] if b['event'][3] == self.seat)
        if damaged+chip != info['combat_reward_summary']['damage_dealt']:
            raise RuntimeError('Settlement damage disagrees with original reward accounting')
        attacks = [a for a in attempts if HAS_ATTACK[a['choice']]]
        taken = [e for e in self.contacts if e['defender_seat'] == self.seat and e['hit_or_block'] == 'HIT'
                 and e['hp_before'] > e['hp_after']]
        entries = {(e['segment'], e['attack_instance']) for e in self.action_entries}
        hitroots = {(e['segment'], e['attack_instance']) for e in hits}
        return dict(terminal_row(info), successful_native_attack_entries=len(entries), attack_commands=len(attacks),
            executor_matched_attack_commands=sum(a['accepted'] for a in attacks),
            executor_unmatched_attack_commands=sum(not a['accepted'] for a in attacks),
            hit_attack_roots=len(hitroots), hit_roots_without_observed_direct_entry=len(hitroots-entries),
            damaging_hit_events=len(hits), native_chains_including_single_hit=len(chains),
            multi_hit_combos=len(multi), multi_attack_root_combos=len(linked),
            mean_multi_hit_combo_damage=float(np.mean([c['hp_damage'] for c in multi])) if multi else None,
            mean_multi_root_combo_damage=float(np.mean([c['hp_damage'] for c in linked])) if linked else None,
            mean_chain_damage=float(np.mean([c['hp_damage'] for c in chains])) if chains else None,
            combo_damage=damaged, chip_damage=chip, received_counter_hit_openers=sum(e.get('counter_hit_first') is True for e in taken),
            received_hits_during_attack_animation=sum(300 <= e['defender_action_before'] < 700 for e in taken),
            state_frames=dict(self.state_counts), state_fraction={k:v/len(values) for k,v in self.state_counts.items()},
            hitstop_fraction=float(np.mean(values[:,9] > 0)),
            mean_distance=float(np.mean(abs(values[:,3]-values[:,5]))),
            native_rejected_commands=None, failed_cancels=None, confirmed_punishes=None, free_state_fraction=None,
            unavailable_reason='Published command feedback lacks requested target/refusal attribution; no complete legal-window oracle. CH is not all punish.')


def native(args, out):
    import psutil
    if any('th123' in (p.info['name'] or '').lower() for p in psutil.process_iter(['name'])):
        raise RuntimeError('Native game resource busy; no concurrent deployment')
    cfg = OmegaConf.to_container(OmegaConf.load(OLD/'environment.yaml'), resolve=True)
    cfg['output'] = str(out); cfg['num_envs'] = 1
    cfg['runtime']['game_directory'] = str(out/'game'); cfg['runtime']['fresh_reset'] = True
    cfg['runtime']['command'] = [str(ROOT/'.venv/python.exe'), '-B', str(ROOT/'rl/tools/rollout_worker.py')]
    private_game(OLD/'game', out/'game')
    dll = out/'game/modules/SokuRLBridge/SokuRLBridge.dll'; dll_hash = sha256(dll)
    if dll_hash != sha256(OLD/'game/modules/SokuRLBridge/SokuRLBridge.dll'):
        raise RuntimeError('Baseline diagnostic DLL mismatch')
    os.environ.update(SOKURL_GAME_DIR=str(out/'game'), SOKURL_ANIMATION_PLAYERS_ONLY='1',
        SOKURL_COMPACT_OBSERVATION='0', SOKURL_COMBAT_PROVENANCE_V10='1')
    for key in ('SOKURL_FAST_RESET_PROVIDER', 'SOKURL_ISOLATED_GAME_ROOT'): os.environ.pop(key, None)
    OmegaConf.save(OmegaConf.create(cfg), out/'environment.yaml')
    scripts = package(OLD/'environment.yaml'); report = dict(status='RUNNING', checkpoints=[], games=[])
    seeds = [2026102801+i*1009 for i in range(8)]
    if args.smoke: seeds = seeds[:1]
    for phase, path, reference in zip(('bc','ppo'), PATHS, ('before','after')):
        model = Action63RecurrentPPO.load(path, device='cpu'); model.policy.set_training_mode(False)
        phash = parameter_hash(model.policy); rows = []
        expected = {(g['seed'],g['seat']):g for g in read_json(OLD/(reference+'.json'))['games']}
        with native_view(cfg, out, phase, seeds[0], 1, scripts) as (raw, view, _):
            raw.auto_reset = False
            for seed in seeds:
                for seat in (0,1):
                    raw.player = seat; raw.rng = np.random.default_rng(seed ^ 0x51A7); view.seed(seed)
                    obs = view.reset(); memory = None; starts = np.ones(1, bool)
                    recorder = NativeRecorder(out/f'{phase}-{seed}-{seat}', seat)
                    def observed(*values):
                        recorder.observe(*values)
                        recorder.attempts = list(view.controllers[0].attempts)
                    view.frame_observer = observed; obslog=[]; actions=[]
                    started = time.perf_counter()
                    for _ in range(cfg['episode']['max_frames']):
                        obslog.append(obs[0].copy())
                        action, memory = model.predict(obs, state=memory, episode_start=starts, deterministic=True)
                        actions.append(int(action[0]))
                        obs, _, done, infos = view.step(action); recorder.decision_feedback(infos[0]); starts=done
                        if len(actions)%128 == 0:
                            atomic_json(out/'status.json',dict(status='NATIVE_FROZEN_EVALUATION',pid=os.getpid(),
                                phase=phase,seed=seed,seat=seat,frame=int(infos[0]['frame']),games=len(report['games'])))
                        if done[0]:
                            # Controller resets on terminal; the last frame observer runs before that reset.
                            row = recorder.finish(infos[0], recorder.attempts)
                            row.update(seed=seed,seat=seat,seconds=time.perf_counter()-started,decisions=len(actions))
                            previous = expected[seed,seat]
                            row['baseline_reproduction'] = all(row[k] == previous[k] for k in ('frame','hp','outcome','reward_parts'))
                            if not row['baseline_reproduction']: raise RuntimeError('Frozen baseline trajectory changed')
                            np.savez_compressed(recorder.folder/'decisions.npz',obs=np.stack(obslog),actions=np.array(actions))
                            rows.append(row);report['games'].append(dict(row,phase=phase));atomic_json(out/'report.json',report)
                            break
                        recorder.attempts = list(view.controllers[0].attempts)
                    else: raise RuntimeError('Native episode exceeded baseline horizon')
                    view.frame_observer = None
        if sha256(dll) != dll_hash: raise RuntimeError('Private diagnostic DLL restore failed')
        assert phash == parameter_hash(model.policy)
        report['checkpoints'].append(dict(phase=phase,path=str(path),sha256=sha256(path),parameter_hash=phash))
    report.update(status='PASS_PAIRED_NATIVE_DIAGNOSIS',private_dll_restored=True,policy_updates=0,sealed_test_used=False)
    atomic_json(out/'report.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['fixed','native'],required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'): raise ValueError('Fresh project-local output required')
    out.mkdir(parents=True)
    for key in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        folder=out/key;folder.mkdir();os.environ[key]=str(folder)
    torch.set_num_threads(1)
    atomic_json(out/'identity.json',dict(source=identity(),tool_sha256=sha256(__file__),checkpoints=[sha256(p) for p in PATHS]))
    try:
        (fixed if args.stage=='fixed' else native)(args,out)
    except BaseException as e:
        atomic_json(out/'failure.json',dict(status='FAIL',error=repr(e),pid=os.getpid()));raise
    print('PASS_'+args.stage.upper(),flush=True)


if __name__=='__main__':main()
