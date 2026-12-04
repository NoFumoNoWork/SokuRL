"""600 complete BO3s of slot-card PPO, alternating original God and passive."""

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import time

from gymnasium import spaces
import numpy as np
import psutil
import torch
from omegaconf import OmegaConf
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure
from unittest.mock import patch

from bo3_native_smoke import reopen_private_game
from event_bc import package, private_game
from evaluate_target_card_bo3 import ROOT, read, sha256
from game_runtime.startup import configure_game
from train_bo3_cards import DEFAULT_ENV
from train_grounded_ppo import measure_update, preserve_rng, restore_rng, rng_state
from train_no_attention_bo3 import Audit as Action63Audit
from soku_rl.env.hisouten_env import EpisodeConfig
from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
from soku_rl.rl.bo3_training_env import BO3Vec, BO3World, RoleMatchGoal, bo3_seeds, native_batch, retire_lanes
from soku_rl.rl.card_hand_residual import HAND_START, confirmed_card_history
from soku_rl.rl.card_use_accounting import CardUseAccounting
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory, FrozenSharedRecurrentHistory
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO, FactualHistoryView
from soku_rl.rl.factual65_policy import FORWARD_BUFFER_GAP, FORWARD_BUFFER_VERSION
from soku_rl.rl.factual_no_attention import NoAttentionPPO
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.learner_threads import learner_threads
from soku_rl.rl.frame_decisions import NativeDurationCallback
from soku_rl.rl.passive_opponents import PassiveOpponent
from soku_rl.rl.pressure_curriculum import HoldBackPolicy, CornerPunishPolicy
from soku_rl.rl.corner_guard_audit import CornerGuardAudit
from soku_rl.rl.native_623_audit import Native623Audit
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.target_card_ppo import (OBSERVATION_WIDTH, SHARED_TARGET_CARD_ARCHITECTURE,
                                      SharedTargetCardPPO, TargetCardPPO, initialize_target_ppo)
from soku_rl.rl.target_card_view import PREPARE_CHOICES, REJECTIONS, TargetCardView
from soku_rl.rl.ppo_gradient_audit import audit_gradients
from soku_rl.rl.card_credit_audit import record_card_credit
from soku_rl.rl.credit_assignment_audit import CreditAssignmentAudit
from soku_rl.rl.pressure_trajectory import PressureTrajectory
from soku_rl.rl.danger_contract import CATEGORIES, NUMERIC
from sokurl_platform.bridge_shared import WEATHER_CLEAR


QUOTA = 25
ROLES = ("MarisaGod", "MarisaPassive") * 3
DEFAULT_PHASES = tuple((role, QUOTA * 4) for role in ROLES)
FULL_MIX_ROLE = 'MarisaMixedFull'
EXPANDED_PHASES = DEFAULT_PHASES[:2] + (
    ("YoumuGod", 120), ("MarisaGod", 40), ("MarisaPassive", 40),
    ("CirnoGod", 120), ("MarisaGod", 40), ("MarisaPassive", 40),
)
GOD_OPPONENTS = {
    "MarisaGod": (1, "01_marisa_main.ai"),
    "YoumuGod": (5, "05_youmu_main.ai"),
    "CirnoGod": (16, "16_chirno_main.ai"),
}
FRAME_COLUMN = 8 + 2 * FIGHTER_WIDTH
CAST_COST = .005  # 50 HP equivalent in the existing normalized BO3 reward.
TOTAL_MATCHES = QUOTA * 4 * len(ROLES)
OBSERVATION_HORIZON = 50_000


def validate_reset_receipts(rows):
    """A successful owned restart is valid; it is not an in-process reset.

    EngineBatch raises if its one restart fails. BO3World adds a receipt only
    after reset returns and the new match inventory/characters are validated.
    Keep PID changes visible without rejecting that supported recovery path.
    """
    for row in rows:
        before, after = row['pid_before'], row['pid_after']
        expected = before == after if before is not None else None
        if (type(after) is not int or after <= 0
                or (before is not None and (type(before) is not int or before <= 0))
                or row['same_pid'] is not expected
                or row.get('inventory_matches_cold') is not True):
            raise RuntimeError('Invalid completed reset receipt')


class StopControl:
    """Keep the last valid request while a controller replaces its JSON file."""

    def __init__(self, output, report):
        self.path = output / "stop-at.json"
        self.report = report
        self.target = None
        self.draining = False

    def read(self):
        if self.draining:
            return self.target
        try:
            request = json.loads(self.path.read_bytes())["stop_at"]
            budget = self.report.get("quota", TOTAL_MATCHES)
            if request is not None and (type(request) is not int or not 1 <= request <= budget):
                raise ValueError(f"stop_at must be null or an integer from 1 to {budget}")
        except FileNotFoundError:
            return self.target
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.report["stop_control_error"] = str(error)
            return self.target
        self.report.pop("stop_control_error", None)
        self.target = self.report["external_stop_at"] = request
        return self.target

    def admit(self, completed, in_flight, candidates):
        target = self.read()
        if target is None:
            return candidates
        reserved = completed + in_flight
        allowed = min(candidates, max(0, target - reserved))
        if allowed < candidates and not self.draining:
            self.draining = True
            self.report["external_stop_floor"] = reserved
        return allowed


def phase_quotas(counts, cap=None, budget=QUOTA * 4, lane_count=4):
    if budget % lane_count:
        raise ValueError("Stage budget must divide equally across lanes")
    if cap is None:
        return [budget // lane_count] * lane_count
    quotas = ([counts[i] for i in range(lane_count)] if isinstance(counts, (list, tuple))
              else [counts.get(i, 0) for i in range(lane_count)])
    if not sum(quotas) <= cap <= budget:
        raise ValueError("Requested early stop is outside the remaining first-stage budget")
    for _ in range(cap - sum(quotas)):
        slot = min(range(lane_count), key=quotas.__getitem__)
        quotas[slot] += 1
    # BO3World validates irrelevant, retired-lane quota entries too.
    return [max(1, q) for q in quotas]


def slot_matchups(episode, lanes):
    matches = {}
    for lane, (role, student_seat) in enumerate(lanes):
        character = GOD_OPPONENTS[role][0]
        match = episode.backend_observation()["match"]
        match[f"player_{student_seat}"] = dict(character=1, palette=0, deck=0)
        match[f"player_{1 - student_seat}"] = dict(character=character, palette=0, deck=0)
        matches[lane] = match
    return matches


def full_mix_plan(arm, matches=None):
    """Full-HP BO3 schedules with balanced seats within each opponent."""
    if arm == 'staged':
        return ((('MarisaGod', 20), ('MarisaPassive', 10)),
                (tuple(('MarisaGod', seat) for seat in (0, 1, 0, 1, 0, 1)),
                 tuple(('MarisaPassive', seat) for seat in (0, 1, 0, 1, 0, 1))),
                ((4, 4, 3, 3, 3, 3), (2, 2, 2, 2, 1, 1)))
    if arm == 'mixed':
        return (((FULL_MIX_ROLE, 30),),
                ((('MarisaGod', 0), ('MarisaGod', 1),
                  ('MarisaGod', 0), ('MarisaGod', 1),
                  ('MarisaPassive', 0), ('MarisaPassive', 1)),),
                ((5, 5, 5, 5, 5, 5),))
    if arm in ('passive4', 'god4'):
        budget = 600 if arm == 'passive4' and matches is None else matches
        if type(budget) is not int or budget < 6 or budget % 6:
            raise ValueError('bBBC mixed course requires a positive multiple of six matches')
        if arm == 'passive4':
            majority, minority = 'MarisaPassive', 'MarisaGod'
        else:
            majority, minority = 'MarisaGod', 'MarisaPassive'
        lanes = tuple((role, seat) for role in (majority, majority, minority)
                      for seat in (0, 1))
        return (((FULL_MIX_ROLE, budget),), (lanes,), ((budget // 6,) * 6,))
    raise ValueError('Known full-match comparison arm required')


def validate_curriculum(games, phases, lane_count=4, lane_plans=None, lane_quotas=None,
                        passive_match_goal=None):
    counts = Counter()
    for row in games:
        phase, lane = row["phase"], row["lane_id"]
        if not 0 <= phase < len(phases) or not 0 <= lane < lane_count:
            raise ValueError("Checkpoint has an unknown phase or lane")
        role, budget = phases[phase]
        counts[phase, lane] += 1
        expected_role = lane_plans[phase][lane][0] if lane_plans is not None else role
        quota = lane_quotas[phase][lane] if lane_quotas is not None else budget // lane_count
        if row["role"] != expected_role or (passive_match_goal is None and counts[phase, lane] > quota):
            raise ValueError("Checkpoint games do not match the selected curriculum")
    if passive_match_goal is not None and sum(row["role"] == "MarisaPassive" for row in games) > passive_match_goal:
        raise ValueError("Checkpoint exceeds the passive match goal")


def paired_mixed_progress(games, seed, budget):
    """Verify every played fixture in its recorded lane order, including both seats."""
    counts = [0]*6
    for index, game in enumerate(games, 1):
        lane = game['lane_id']
        ctx = game['context']
        if not 0 <= lane < len(counts) or counts[lane] >= budget // 6:
            raise ValueError('Invalid fixture prefix lane or lane quota')
        ordinal = counts[lane]
        identity = (game['index'], game['phase'], game['role'], game['learner_seat'],
                    ctx['lane_id'], ctx['phase'], ctx['role'], ctx['player'], ctx['match_ordinal'],
                    ctx['world_seed'], ctx['opponent_seed'])
        role = 'MarisaGodToPassive'
        expected = (index, 0, role, lane % 2, lane, 0, role, lane % 2, ordinal,
                    *bo3_seeds(seed, lane, ordinal, paired=True))
        if identity != expected:
            raise ValueError('Fixture ledger differs from the original paired mixed course')
        counts[lane] += 1
    return counts


def read_fixture_prefix(path, initial, inputs, args):
    """Bind a fresh no-KL output to the stopped KL run and its exact checkpoint."""
    source = read(path)
    original = source['inputs']
    games = source['games']
    boundary = len(games)
    budget = source['quota']
    if (path.resolve().parent == args.output.resolve() or path.name != 'report.json' or initial is None
            or source['status'] != 'STOPPED' or not source['bridge_verified'] or not source['native_closed']
            or not original.get('passive_corner_reference') or 'passive_corner_reference' in inputs
            or inputs.get('frozen') is not False or not inputs.get('passive_no_chip_visible_hp')
            or inputs.get('phase_plan') != [['MarisaGodToPassive', budget]]
            or inputs.get('lane_count') != 6 or not inputs.get('paired_seeds') or budget % 6
            or not 0 < boundary < budget or source.get('external_stop_at') != boundary or args.stop_at is not None
            or source.get('world_seed_overrides') or args.world_seed_override
            or source['safety_frames'] != (args.safety_frames or OBSERVATION_HORIZON)):
        raise ValueError('Expected an independently stopped KL prefix for the same visible-HP course')
    settings = dict(original)
    settings.pop('passive_corner_reference')
    original_student = source['initial_checkpoint']
    if (settings['initial_checkpoint'] != original_student['sha256']
            or sha256(original_student['path']) != original_student['sha256']):
        raise ValueError('KL prefix starting student receipt changed')
    student = read(Path(original_student['path']))
    if sha256(student['model']) != student['model_sha256']:
        raise ValueError('KL prefix original student weights changed')
    settings['initial_checkpoint'] = inputs['initial_checkpoint']
    if settings != inputs:
        raise ValueError('KL prefix course settings differ beyond reference removal and starting checkpoint')
    if not any(c.get('passive_corner_reference_kl', {}).get('actor_loss_rows', 0) > 0
               for c in source['cycles']):
        raise ValueError('KL prefix has no recorded teacher updates')
    checkpoint = source['checkpoint']
    pointer = initial.resolve()
    if (Path(checkpoint['path']).resolve() != pointer or pointer.parent != path.resolve().parent
            or checkpoint['completed'] != boundary or inputs['initial_checkpoint'] != checkpoint['sha256']
            or sha256(pointer) != checkpoint['sha256']):
        raise ValueError('Fixture prefix requires the exact final checkpoint from the stopped KL run')
    saved = read(pointer)
    if saved['games'] != games:
        raise ValueError('KL prefix report games differ from its checkpoint')
    for key in ('model', 'rng'):
        if sha256(saved[key]) != saved[key+'_sha256']:
            raise ValueError(f'KL prefix {key} differs from its checkpoint')
    manifest = dict(boundary=boundary, lane_counts=paired_mixed_progress(games, inputs['seed'], source['quota']),
                    source_report=dict(path=str(path.resolve()), sha256=sha256(path)),
                    source_checkpoint={**checkpoint, **{key:saved[key] for key in
                        ('model', 'model_sha256', 'rng', 'rng_sha256', 'transitions', 'updates')}},
                    source_initial_checkpoint={**original_student, 'model':student['model'],
                                               'model_sha256':student['model_sha256']}, previous_inputs=original)
    return manifest, games


def validate_continuation_games(checkpoint, persisted, reported, prefix, seed, budget):
    if (persisted[:len(prefix)] != prefix or len(persisted) != checkpoint['completed']
            or reported[:len(persisted)] != persisted):
        raise ValueError('Saved continuation games disagree with the verified prefix and ledger')
    paired_mixed_progress(persisted, seed, budget)


def world_seed_overrides(saved, requested, phases, games, lane_count=4):
    overrides = {tuple(row[:3]): row[3] for row in saved}
    completed = {(row["phase"], row["lane_id"], row["context"]["match_ordinal"]) for row in games}
    if requested is not None:
        phase, lane, ordinal, seed = requested
        key = (phase, lane, ordinal)
        if (not 0 <= phase < len(phases) or not 0 <= lane < lane_count or
                not 0 <= ordinal < phases[phase][1] // lane_count or not 0 <= seed < 0xFFFFFFFF):
            raise ValueError("World seed override must identify a valid phase, lane, ordinal and uint32 seed")
        if key in completed:
            raise ValueError("Cannot change the seed of a completed match")
        overrides[key] = seed
    return [(*key, seed) for key, seed in sorted(overrides.items())]


def timer(function, totals, name):
    def measured(*args, **kwargs):
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            totals[name] += time.perf_counter() - start
    return measured


def slot_observation_config(episode):
    # Keep the model's time scaling when extending the outer safety horizon.
    return episode.backend_observation() | {"max_frames": OBSERVATION_HORIZON}


class SlotHistoryView(FactualHistoryView):
    def __init__(self, commands, books, terminals):
        super().__init__(commands)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBSERVATION_WIDTH,), np.float32)
        self.books, self.card_terminals = books, terminals

    def _append(self, obs, dones=None, infos=None):
        factual = super()._append(obs, dones, infos)
        rows = []
        for i, slot in enumerate(self.venv.venv.slots):
            row = factual[i]
            book = self.books[slot]
            if dones is not None and dones[i]:
                terminal = self.card_terminals.pop(slot)
                end = infos[i]["terminal_observation"]
                infos[i]["terminal_observation"] = self.with_cards(end, terminal)
            rows.append(self.with_cards(row, book))
        return np.stack(rows)

    @staticmethod
    def with_cards(row, book):
        frame = int(row[FRAME_COLUMN])
        if book.frame != frame or not book.available[book.student_seat]:
            raise RuntimeError("Confirmed activations do not match the causal decision frame")
        used = confirmed_card_history(book.records, seat=book.student_seat, frames=[frame])[0]
        return np.concatenate((row, used))


class SlotAudit(Action63Audit):
    def __init__(self, world, raw, stop, report, credit_assignment=None):
        super().__init__(world, raw, stop, report)
        self.cards = {slot: Counter() for slot in raw.slots}
        self.oge_observations, self.oge_actions = [], []
        self.card_credit = []
        self.credit_assignment = credit_assignment
        self.pressure = None
        self.role_decisions = Counter()

    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.role_decisions.clear()
        if self.pressure is not None:
            self.pressure.start(self.model.rollout_buffer)
        if self.credit_assignment is not None:
            self.credit_assignment.start_rollout()

    def _on_rollout_end(self):
        super()._on_rollout_end()
        if self.pressure is not None:
            self.pressure.apply(self.model.rollout_buffer)

    def _on_step(self):
        seen = self.seen
        keep_running = super()._on_step()
        if self.pressure is not None:
            self.pressure.record(self.model.rollout_buffer, self.raw.slots, self.locals['infos'])
        if self.report.get('phase_lane_plan'):
            self.role_decisions.update(self.world.lanes[slot][0] for slot in self.raw.slots)
        if self.credit_assignment is not None:
            self.credit_assignment.record_step(self.model.rollout_buffer,self.raw.slots,
                self.locals['actions'],self.locals['infos'])
        if self.model.policy.oge is not None:
            self.oge_observations.append(self.locals['obs_tensor'].detach().cpu().clone())
            self.oge_actions.append(torch.as_tensor(self.locals['actions']).cpu().flatten() // PREPARE_CHOICES)
        for i, (slot, action, info) in enumerate(zip(self.raw.slots, self.locals["actions"],
                                                      self.locals["infos"], strict=True)):
            card = self.cards[slot]
            if int(action) % PREPARE_CHOICES:
                card["prepare_requests"] += 1
            attempt = info["target_cast_attempt"]
            if attempt is not None:
                card["cast_requests"] += 1
                card["cast_" + (attempt["rejection"] or "submitted")] += 1
                if self.report.get('card_credit_audit'):
                    own = self.locals['obs_tensor'][i]
                    self.card_credit.append(dict(step=self.model.rollout_buffer.pos,lane=i,
                        slot=attempt['slot'],card_id=attempt['card_id'],rejection=attempt['rejection'],
                        own_action=int(own[8+len(NUMERIC)+CATEGORIES.index('act')]),
                        penalty=sum(f['target_cast_penalty'] for f in info['decision_frame_infos'])))
            card["decisions"] += 1
            card["penalty"] += sum(frame["target_cast_penalty"] for frame in info["decision_frame_infos"])
            # A protected command fixes the primary action. An independent
            # preparation choice still has policy gradient if a card is visible.
            if info["forced_input_continuation"]:
                self.actor_keep[-1][i] = bool(self.locals["obs_tensor"][i, HAND_START] >= 0)
        for row in self.world.games[seen:]:
            row["target_card_audit"] = dict(self.cards[row["lane_id"]])
            self.cards[row["lane_id"]].clear()
        return keep_running


def completed_start_hp_patches(games, patches):
    completed = {(row['lane_id'], row['context']['native_pid'], row['context']['native_segment'])
                 for row in games if row['context'].get('opponent_start_hp', 10000) != 10000
                 or row.get('corner_break_task') is not None}
    return [patch for patch in patches
            if (patch['slot'], patch['pid'], patch['segment']) in completed]


def save(model, out, report):
    # Unique update+match checkpoints let prior verified attempts survive a crash.
    suffix = f"{len(report['games']):04d}-{model.num_timesteps:09d}"
    target, rng = out / f"checkpoint-{suffix}.zip", out / f"rng-{suffix}.pt"
    pending = target.with_suffix(".pending.zip")
    model.save(pending)
    pending.replace(target)
    pending = rng.with_suffix(".pending.pt")
    torch.save(rng_state(), pending)
    pending.replace(rng)
    receipt = out / f"checkpoint-{suffix}.json"
    atomic_json(receipt, dict(games=report["games"], model=str(target), rng=str(rng),
                              model_sha256=sha256(target), rng_sha256=sha256(rng),
                              transitions=model.num_timesteps, updates=model._n_updates))
    report["checkpoint"] = dict(path=str(receipt), sha256=sha256(receipt), completed=len(report["games"]))
    atomic_json(out / "report.json", report)


def summarize(games, phases=DEFAULT_PHASES, wins_required=2):
    result = {}
    for phase, (role, _) in enumerate(phases):
        matches = [row for row in games if row["phase"] == phase]
        digest = Counter()
        kinds = Counter()
        for row in matches:
            digest.update(row["target_card_audit"])
            kinds.update(row["student_card_uses_by_kind"])
        if matches:
            result[str(phase + 1)] = dict(
                role=role, matches=len(matches),
                wins=sum(row["scores"][row["learner_seat"]] == wins_required for row in matches),
                damage_mean=sum(row["reward_parts"]["damage_dealt"] for row in matches) / len(matches),
                confirmed_cards=sum(kinds.values()), confirmed_by_kind=dict(kinds),
                policy_card_calls=dict(digest),
            )
    return result


def summarize_corner_break(games):
    episodes = [game['corner_break_task'] for game in games]
    successes = [row for row in episodes if row['crush_frame'] is not None]
    n, s = len(episodes), len(successes)
    return dict(episodes=n, first_breaks=s, first_break_rate=s/n if n else None,
                reasons=dict(Counter(row['reason'] for row in episodes)),
                mean_frames_to_first_break=sum(row['break_elapsed_frames'] for row in successes)/s if s else None,
                mean_first_combo_hp_per_break=sum(row['first_combo_hp'] for row in successes)/s if s else None,
                mean_damage_hp_per_break=sum(row['damage_hp'] for row in successes)/s if s else None,
                episodes_with_second_break=sum(row['additional_crushes'] > 0 for row in successes))


def mask_passive_corner_hp(args):
    masked = getattr(args, 'passive_corner_break_credit', False) or getattr(args, 'mask_passive_corner_hp', False)
    if masked and getattr(args, 'passive_no_chip_visible_hp', False):
        raise ValueError('Visible-HP no-chip training conflicts with passive corner HP masking')
    return masked


def checked_reference(pointer, name):
    receipt = read(pointer)
    model_path = Path(receipt['model']).resolve()
    if sha256(model_path) != receipt['model_sha256']:
        raise ValueError(f'Invalid {name} corner reference model receipt')
    return dict(path=str(pointer.resolve()), sha256=sha256(pointer), model=str(model_path),
                model_sha256=receipt['model_sha256'])


def passive_reference_spec(args):
    pointer = getattr(args, 'passive_corner_reference', None)
    coefficient = getattr(args, 'passive_corner_reference_coef', None)
    if pointer is None:
        if coefficient is not None:
            raise ValueError('A passive corner reference coefficient requires a teacher checkpoint')
        return None
    coefficient = 0.1 if coefficient is None else coefficient
    if (args.single_role != 'MarisaGodToPassive' or not args.passive_no_chip_visible_hp
            or args.frozen or args.stop_at is not None or getattr(args, 'corner_break_task', False)
            or not np.isfinite(coefficient) or coefficient <= 0):
        raise ValueError('Passive corner reference requires visible-HP mixed BO3 training and a positive KL weight')
    return dict(coefficient=coefficient, teacher=checked_reference(pointer, 'passive'),
                objective='KL(reference||student), full packed actions, mean over eligible pressure decisions',
                opponent_hp_mask=10000, student_opponent_hp='visible', teacher_history='all decisions',
                wall_distance=100, separation=160, held_back=True, after_switch_only=True,
                after_crush='disabled until a later native block against the opponent or a new round',
                source_sha256={name:sha256(ROOT / 'rl/src/soku_rl/rl' / name) for name in (
                    'passive_corner_reference.py', 'corner_phase_reference.py', 'response_window_ppo.py',
                    'target_card_view.py', 'passive_corner_credit.py', 'corner_break_task.py')})


def stage(model, args, report, phase, episode, interface, scripts, game, stop_control, *, sampler=None):
    role, budget = report.get("phase_plan", DEFAULT_PHASES)[phase]
    corner_task = getattr(args, 'corner_break_task', False)
    lane_count = getattr(args, "lane_count", 4)
    lane_plan = report.get('phase_lane_plan')
    lanes = (tuple(tuple(binding) for binding in lane_plan[phase]) if lane_plan is not None
             else tuple((role, seat) for seat in (0, 1) * (lane_count // 2)))
    counts = Counter(row["lane_id"] for row in report["games"] if row["phase"] == phase)
    explicit_quotas = report.get('phase_lane_quotas')
    passive_goal = report.get('passive_match_goal')
    role_goal = RoleMatchGoal(lanes, 'MarisaPassive', passive_goal) if passive_goal is not None else None
    if role_goal is not None:
        quotas = None
        slots = role_goal.admit(counts, (), range(lane_count))
    else:
        quotas = (list(explicit_quotas[phase]) if explicit_quotas is not None
                  else phase_quotas(counts, args.stop_at, budget, lane_count))
        if any(counts[slot] > quotas[slot] for slot in range(lane_count)):
            raise ValueError('Completed lane count exceeds its full-match comparison quota')
        slots = [lane for lane in range(lane_count) if counts[lane] < quotas[lane]]
        if sampler is not None:
            slots = sampler[1]
        else:
            slots = slots[:stop_control.admit(len(report["games"]), 0, len(slots))]
    if not slots:
        return model, stop_control.target is not None and len(report["games"]) >= stop_control.target
    books, terminals = {}, {}
    guard_audits, skill_audits = {}, {}
    round_profiles = {}
    pressure_spec = report['inputs'].get('passive_corner_reference')
    pressure_gates = {}
    if pressure_spec:
        from soku_rl.rl.passive_corner_reference import PassiveCornerReference, ReferenceGate
        pressure_gates = {slot: ReferenceGate(lanes[slot][1]) for slot in slots}

    def account(slot, native, timestep, step):
        seat = lanes[slot][1]
        frame = int(native.frameId)
        if getattr(args, 'fixed_weather', None) == 'clear':
            if (int(native.activeWeather) != WEATHER_CLEAR
                    or int(native.displayedWeather) != WEATHER_CLEAR):
                raise RuntimeError(f'Fixed Clear changed at lane {slot}, frame {frame}')
            report['fixed_weather_checked_frames'] = report.get('fixed_weather_checked_frames', 0) + 1
        if frame == 0:
            books[slot] = CardUseAccounting(seat, int(native.segmentId))
            if getattr(args, 'guard_audit', False):
                guard_audits[slot] = CornerGuardAudit(1-seat)
                skill_audits[slot] = Native623Audit(seat)
            if args.stop_at is not None:
                round_profiles[slot] = []
        details = timestep.diagnostics
        if pressure_spec:
            pressure_gates[slot].observe(native, details['native_combat_events'], 'round_started' in step.events)
        book = books[slot]
        book.observe(frame, details["shared_native_context"][0].players, details.get("native_combat_events"),
                     complete="native_combat_events" in details)
        if getattr(args, 'guard_audit', False):
            guard_audits[slot].observe(native, details.get('native_combat_events'), step,
                                       batch.books[slot].adapter.accounting.rounds)
            skill_audits[slot].observe(native, details.get('native_combat_events'), step)
        if step.terminated:
            terminals[slot] = book
            world.card_counts[slot] = book.summary()
            if getattr(args, 'guard_audit', False):
                world.card_counts[slot]['guard_audit'] = guard_audits[slot].summary()
                world.card_counts[slot]['skill_623_audit'] = skill_audits[slot].summary()
        if args.stop_at is not None:
            now = time.perf_counter()
            rows = round_profiles[slot]
            if "awaiting_native_score" in step.events or "forfeit_requested" in step.events:
                rows[-1]["settle_clock"] = now
            if "round_finished" in step.events:
                row = rows[-1]
                row["finish_clock"] = row.get("settle_clock", now)
                row["seconds"] = row["finish_clock"] - row["start_clock"]
            if "round_started" in step.events:
                rows.append(dict(start_frame=frame, start_clock=now))
            if step.terminated:
                world.card_counts[slot]["round_wall_profile"] = [
                    dict(start_frame=row["start_frame"], seconds=row["seconds"],
                         intermission_seconds=(rows[i+1]["start_clock"] - row["finish_clock"]
                                               if i+1 < len(rows) else now - row["finish_clock"]))
                    for i, row in enumerate(rows)
                ]

    damage_goal = getattr(args, 'damage_goal_hp', None) if role == 'MarisaPassive' else None
    parallel = None
    async_teacher = None
    b2ppo = getattr(args, 'b2ppo_stage', 0)
    threads = getattr(args, "learner_threads", 1)
    cycle_limit = getattr(args, "max_cycles", 0)
    first_cycle = len(report["cycles"])
    batch = native_batch(getattr(args, "round_limit", None), lanes=lanes,
                         timeout=120. if len(lanes) == 6 else 45.,
                         allow_terminal_double_ko=getattr(args, 'wins_required', 2) == 2,
                         wins_required=getattr(args, 'wins_required', 2),
                         damage_goal_hp=damage_goal, frame_hook=account,
                         opponent_start_hp=getattr(args, 'opponent_start_hp', 10000),
                         opponent_start_edge=getattr(args, 'opponent_start_edge', False),
                         corner_opening_distance=getattr(args, 'corner_opening_distance', 0),
                         opponent_start_spirit_cap=getattr(args, 'opponent_start_spirit_cap', None),
                         spirit_cap_recovery_loss=getattr(args, 'spirit_cap_recovery_loss', False),
                         opponent_spirit_coefficient=getattr(args, 'opponent_spirit_coefficient', 0.),
                         guard_spirit_credit=getattr(args, 'guard_spirit_credit', False),
                         guard_contact_credit=getattr(args, 'guard_contact_credit', False),
                         passive_corner_break_credit=getattr(args, 'passive_corner_break_credit', False),
                         passive_no_chip_visible_hp=getattr(args, 'passive_no_chip_visible_hp', False),
                         pressure_chain_credit=getattr(args, 'pressure_chain_credit', None),
                         corner_break_task=corner_task)
    batch.hp_patches = list(report.setdefault('opponent_hp_patches', []))
    batch.fresh_reset, batch.cards_disabled, batch.fixed_weather = (
        True, False, getattr(args, 'fixed_weather', None))
    batch.configure_observation(slot_observation_config(episode))
    try:
        profile = getattr(args, 'passive_profile', 'evasive_keepaway')
        passive = (CornerPunishPolicy() if profile == 'corner_punish_guard' else
                   HoldBackPolicy(adaptive_guard=profile == 'corner_reactive_guard')
                   if profile in ('corner_hold_back', 'corner_reactive_guard')
                   else PassiveOpponent(profile)) if role in ('MarisaPassive', FULL_MIX_ROLE) else None
        if role == 'MarisaGodToPassive':
            from soku_rl.rl.god_to_passive import GodToPassivePolicy
            god = OriginalGodPolicy(scripts, GOD_OPPONENTS['MarisaGod'][1])
            opponents = {role: GodToPassivePolicy(god, PassiveOpponent('responsive_keepaway'))}
        elif role == FULL_MIX_ROLE:
            opponents = {'MarisaGod': OriginalGodPolicy(scripts, GOD_OPPONENTS['MarisaGod'][1]),
                         'MarisaPassive': passive}
        else:
            opponents = {role: passive if role == 'MarisaPassive'
                         else OriginalGodPolicy(scripts, GOD_OPPONENTS[role][1])}
        matchups = slot_matchups(episode, lanes) if role in ("YoumuGod", "CirnoGod") else None
        world = BO3World(batch, episode, interface, opponents, args.seed, quotas, lanes=lanes, phase=phase,
                         defer_animation_history=True, matchups=matchups,
                         paired_seeds=lane_count == 6,
                         world_seed_overrides={(lane, ordinal): seed for idx, lane, ordinal, seed
                                               in report.get("world_seed_overrides", ()) if idx == phase})
        world.damage_goal_hp = damage_goal
        world.corner_break_task = corner_task
        world.opponent_start_hp = getattr(args, 'opponent_start_hp', 10000)
        world.opponent_start_edge = getattr(args, 'opponent_start_edge', False)
        world.corner_opening_distance = getattr(args, 'corner_opening_distance', 0)
        world.games = report["games"]
        world.counts = [counts[slot] for slot in range(lane_count)]
        raw = BO3Vec(world, slots=slots, restart_budget=stop_control.admit if role_goal is None and sampler is None else None,
                     role_goal=role_goal)
        commands = TargetCardView(raw, interface, scripts,
                                  cast_penalties=dict.fromkeys(REJECTIONS, 0. if corner_task else CAST_COST),
                                  mask_opponent_hp=corner_task,
                                  passive_corner_mask=world.passive_controls_observation if mask_passive_corner_hp(args) else None,
                                  forward_buffer_guard=getattr(args, 'forward_buffer_guard', False))
        view = SlotHistoryView(commands, books, terminals)
        if sampler is not None:
            from parallel_bo3 import serve
            return serve(sampler[0], view, pressure_gates, sampler[2], getattr(args, 'profile_sampling', False))
        if getattr(args, "sampler_workers", 0):
            from parallel_bo3 import ParallelBO3
            parallel = view = ParallelBO3(view, pressure_gates, args, report, phase, game, stop_control)
            report["execution"]["groups"] = [w.slots.copy() for w in parallel.workers]
        shared_actor = report['inputs'].get('architecture') == SHARED_TARGET_CARD_ARCHITECTURE
        model_class = SharedTargetCardPPO if shared_actor else TargetCardPPO
        if isinstance(model, Path):
            model = model_class.load(model, env=view, device="cpu")
            if type(model.policy) is not model_class.policy_type:
                raise ValueError('Initial packed checkpoint policy does not match the named model')
            saved = read(Path(report.get("checkpoint", report.get("initial_checkpoint"))["path"]))
            if (model.num_timesteps, model._n_updates) != (saved["transitions"], saved["updates"]):
                raise ValueError("Checkpoint PPO counters do not match its receipt")
            restore_rng(torch.load(saved["rng"], map_location="cpu", weights_only=False))
            artifact = getattr(args, 'oge_artifact', None)
            if artifact is not None and model.policy.oge is None:
                config = read(artifact)
                config.pop('sources', None)
                model.policy.configure_oge(config)
                model.policy_kwargs['oge_artifact'] = config
            if getattr(args, 'frozen', False):
                torch.manual_seed(args.seed)
                if model.policy.oge is not None:
                    model.policy.oge.enabled.zero_()
        elif model is None:
            base_class = FactualHistoryPPO if shared_actor else NoAttentionPPO
            base = base_class.load(args.named_model / "base.zip", device="cpu")
            head = torch.load(args.named_model / "card-head.pt", map_location="cpu", weights_only=True)["head"]
            model = initialize_target_ppo(base, head, view, args.seed, shared=shared_actor)
        else:
            model.n_envs = view.num_envs
            model.set_env(view)
            model.reset_live_buffer()
        if corner_task or getattr(args, 'guard_contact_credit', False):
            model.rollout_buffer.gae_per_decision = True
        model.set_logger(configure(str(args.output / f"scalars-{phase+1}"), ["csv"]))
        replay = type(model.policy).replay_episode_state
        if getattr(args, 'frozen', False) and shared_actor:
            history = FrozenSharedRecurrentHistory(raw, replay_episode_state=replay)
        else:
            history = ActualRecurrentHistory(replay_episode_state=replay)
        credit_assignment = (CreditAssignmentAudit(args.output)
                             if getattr(args, 'credit_assignment_audit', False) else None)
        audit = SlotAudit(world, raw, args.output / "STOP", report, credit_assignment)
        if getattr(args, 'pressure_chain_credit', None):
            audit.pressure = PressureTrajectory(args.output / f'pressure-chains-{phase+1}.jsonl')
        callbacks = CallbackList([history, NativeDurationCallback(), audit])
        reference = None
        reference_spec = report['inputs'].get('corner_break_references')
        if reference_spec is not None or pressure_spec is not None:
            from soku_rl.rl.corner_phase_reference import CornerPhaseReference
            teachers = []
            sources = (('teacher', pressure_spec['teacher']),) if pressure_spec else (
                ('before', reference_spec['before']), ('after', reference_spec['after']))
            with preserve_rng():
                for key, source in sources:
                    if sha256(source['model']) != source['model_sha256']:
                        raise ValueError(f'Changed {key} corner reference model')
                    teacher = model_class.load(source['model'], device='cpu').policy
                    if type(teacher) is not type(model.policy):
                        raise ValueError(f'Incompatible {key} corner reference policy')
                    teachers.append(teacher.eval().requires_grad_(False))
            if pressure_spec:
                if b2ppo == 2:
                    from soku_rl.rl.b2ppo_teacher import AsyncPassiveCornerReference
                    reference = async_teacher = AsyncPassiveCornerReference(
                        raw, teachers[0], pressure_gates, pressure_spec['coefficient'])
                else:
                    reference = PassiveCornerReference(raw, teachers[0], pressure_gates, pressure_spec['coefficient'])
                if parallel is not None:
                    reference.passive_control = parallel.passive.__getitem__
            else:
                reference = CornerPhaseReference(raw, *teachers, reference_spec['coefficient'])
            callbacks.callbacks.append(reference)
        report.update(status="RUNNING", phase=phase + 1, role=role)
        starting_updates = model._n_updates
        learner = None
        if getattr(args, 'learner_device', 'cpu') == 'cuda':
            from soku_rl.rl.b2ppo_learner import CudaLearner
            learner = CudaLearner(model.policy)
        scheduler = None
        if b2ppo:
            from b2ppo import ReadySampler
            if model.policy.oge is not None:
                raise ValueError('b2PPO requires a fixed behavior policy between updates. OGE may change at retirement')
            scheduler = ReadySampler(parallel, model)
        while raw.slots and not (args.output / "STOP").exists():
            before = model._n_updates
            begin = time.perf_counter()
            profile = Counter()
            gradients = {}
            frozen = getattr(args, 'frozen', False)
            audit.oge_observations.clear()
            audit.oge_actions.clear()
            audit.card_credit.clear()
            credit = {}
            if args.stop_at is not None:
                from sokurl_platform import batch as engine
                with (patch.object(engine, "wait_for_steps", timer(engine.wait_for_steps, profile, "ipc_wait")),
                      patch.object(engine, "drain_frames_into", timer(engine.drain_frames_into, profile, "ring_drain")),
                      patch.object(batch, "_observe", timer(batch._observe, profile, "native_observe")),
                      patch.object(batch, "step", timer(batch.step, profile, "native_step")),
                      patch.object(model.policy, "forward", timer(model.policy.forward, profile, "policy_forward")),
                      measure_update(model) as timing):
                    model.learn(model.n_steps * view.num_envs, callback=callbacks, reset_num_timesteps=False,
                                log_interval=None)
            else:
                from contextlib import nullcontext
                original_train = model.train
                def captured_train():
                    assignment_capture = (credit_assignment.before_update(model.rollout_buffer,
                        model.num_timesteps) if credit_assignment is not None else None)
                    if report.get('card_credit_audit'):
                        credit.update(record_card_credit(model.rollout_buffer,audit.card_credit,
                                                         args.output/'card-credit.jsonl',model.num_timesteps))
                    capture = args.output / 'first-rollout.pt'
                    if getattr(args, 'capture_first_rollout', False) and not capture.exists():
                        torch.save(dict(policy=model.policy.state_dict(), optimizer=model.policy.optimizer.state_dict(),
                                        buffer=model.rollout_buffer, transitions=model.num_timesteps,
                                        policy_kwargs=model.policy_kwargs), capture)
                    if credit_assignment is not None:
                        model.credit_assignment_audit = credit_assignment
                    try:
                        treatment = (patch.object(model, 'corner_reference_loss', reference.loss, create=True)
                                     if reference is not None else nullcontext())
                        update_device = learner.updating(model, reference) if learner is not None else nullcontext()
                        with treatment, learner_threads(threads), update_device:
                            result = original_train()
                    finally:
                        if credit_assignment is not None:
                            model.credit_assignment_audit = None
                    if credit_assignment is not None:
                        report.setdefault('credit_assignment_rollouts', []).append(
                            credit_assignment.after_update())
                    return result
                freeze_context = patch.object(model, 'train', (lambda: None) if frozen else captured_train)
                gradient_context = (audit_gradients(learner or model)
                                    if getattr(args, 'gradient_audit', False) else nullcontext({}))
                from contextlib import ExitStack
                with freeze_context, gradient_context as gradients, measure_update(model) as timing, ExitStack() as stack:
                    if parallel is not None and parallel.profile:
                        parallel.samples.clear()
                        stack.enter_context(patch.object(model.policy, 'forward',
                            timer(model.policy.forward, profile, 'policy_forward')))
                        if reference is not None:
                            stack.enter_context(patch.object(reference, 'record',
                                timer(reference.record, profile, 'teacher_record')))
                    if scheduler is not None:
                        collect = model.collect_rollouts

                        def collect_ready(*args, **kwargs):
                            with scheduler.collecting():
                                try:
                                    return collect(*args, **kwargs)
                                finally:
                                    if async_teacher is not None:
                                        async_teacher.drain()

                        stack.enter_context(patch.object(model, 'collect_rollouts', collect_ready))
                    model.learn(model.n_steps * view.num_envs, callback=callbacks, reset_num_timesteps=False,
                                log_interval=None)
            full = model.rollout_buffer.full
            if audit.pressure is not None and not full:
                audit.pressure.write(False)
            if (not frozen and full != (model._n_updates > before)) or (frozen and model._n_updates != before):
                raise RuntimeError("Rollout/update counters disagree")
            oge_audit = {}
            if model.policy.oge is not None and audit.oge_observations:
                guide = model.policy.oge
                prior = guide.exposures.sum().item()
                if not frozen:
                    guide.observe(torch.cat(audit.oge_observations).to(model.device),
                                  torch.cat(audit.oge_actions).to(model.device))
                oge_audit = dict(exposures=guide.exposures.sum().item(), added=guide.exposures.sum().item()-prior,
                                 retired_context_techniques=int(((guide.exposures >= guide.exposure_budget) &
                                                                (guide.counts > 0)).sum()), enabled=float(guide.enabled))
            wall = time.perf_counter() - begin
            retained = None
            all_retired = len(raw.retire) == len(raw.slots)
            if raw.retire:
                retained = (parallel.retire(history, audit.last_obs, audit.last_dones) if parallel is not None
                            else retire_lanes(view, history, model, audit.last_obs, audit.last_dones))
            refreshed = time.perf_counter()
            if retained is not None:
                model.n_envs = view.num_envs
                model.set_env(view)
                model.reset_live_buffer()
                if corner_task or getattr(args, 'guard_contact_credit', False):
                    model.rollout_buffer.gae_per_decision = True
                model._last_obs, model._last_episode_starts = retained
            if retained is not None or full:
                with learner_threads(threads):
                    if learner is None:
                        history.refresh(model)
                    else:
                        learner.refresh(model, history)
            report['opponent_hp_patches'] = completed_start_hp_patches(world.games, batch.hp_patches)
            report["cycles"].append(dict(phase=phase + 1, matches=len(world.games), time=wall,
                                         sample_seconds=wall - timing["seconds"], update_seconds=timing["seconds"],
                                         refresh_seconds=time.perf_counter() - refreshed,
                                         transitions=model.num_timesteps, updates=model._n_updates,
                                         frame_profile=dict(profile), gradients=gradients, oge_audit=oge_audit,
                                         card_credit=credit))
            if audit.pressure is not None:
                report['cycles'][-1]['pressure_chains'] = dict(audit.pressure.stats, updated=bool(full))
            if learner is not None and full:
                report['cycles'][-1]['cuda_update'] = learner.metrics
            if parallel is not None and parallel.profile:
                if scheduler is None:
                    starts, ends = np.asarray(parallel.samples).transpose(2, 0, 1)
                    busy = ends - starts
                    idle = ends.max(axis=1, keepdims=True) - ends
                    metrics = dict(worker_seconds=busy.sum(axis=0).tolist(),
                                   mean_step_ms=float(busy.mean()*1000), p95_step_ms=float(np.percentile(busy,95)*1000),
                                   barrier_seconds=idle.sum(axis=0).tolist(),
                                   ideal_saving_seconds=float(busy.max(axis=1).sum()-busy.sum(axis=0).max()))
                else:
                    metrics = scheduler.metrics()
                if async_teacher is not None:
                    metrics['teacher'] = async_teacher.metrics()
                report['cycles'][-1]['sampling_profile'] = metrics
            if isinstance(history, FrozenSharedRecurrentHistory):
                report['cycles'][-1]['frozen_recurrent_refresh'] = 'shared_actor_exact_512_prefix_v1'
            if lane_plan is not None:
                report['cycles'][-1]['role_decisions'] = dict(audit.role_decisions)
            if reference is not None:
                key = 'passive_corner_reference_kl' if pressure_spec else 'corner_break_reference_kl'
                report['cycles'][-1][key] = reference.summary()
            if ("checkpoint" not in report or report["checkpoint"]["completed"] < len(world.games)):
                save(model, args.output, report)
            else:
                atomic_json(args.output / "report.json", report)
            model.logger.dump(model.num_timesteps)
            if all_retired or world.counts == quotas:
                break
            if cycle_limit and len(report["cycles"]) - first_cycle >= cycle_limit:
                report["cycle_limit_reached"] = True
                break
        external_stop = stop_control.target is not None and len(world.games) >= stop_control.target
        stopped = (args.output / "STOP").exists() or external_stop or report.get("cycle_limit_reached", False)
        goal_reached = role_goal.reached(world.counts) if role_goal is not None else world.counts == quotas
        if (any(row["student_card_uses"] is None for row in world.games if row["phase"] == phase)
                or (not stopped and (not goal_reached
                                     or (args.stop_at is None and not getattr(args, 'frozen', False)
                                         and model._n_updates <= starting_updates)))):
            raise RuntimeError("Phase did not produce its verified match quota and real PPO updates")
        report['opponent_hp_patches'] = completed_start_hp_patches(world.games, batch.hp_patches)
        if commands.passive_corner_mask is not None:
            report['passive_corner_mask_rows'] = report.get('passive_corner_mask_rows', 0) + commands.corner_mask_rows
        report["reset_receipts"].extend(dict(stage=phase + 1, **row) for row in world.resets)
        atomic_json(args.output / "report.json", report)
        validate_reset_receipts(world.resets)
        save(model, args.output, report)
        return model, stopped
    finally:
        try:
            try:
                if async_teacher is not None:
                    async_teacher.close()
            finally:
                if parallel is not None:
                    parallel.close()
        finally:
            batch.close()


def run_stages(model, args, report, episode, interface, scripts, game, stop_control):
    scope = getattr(args, 'frozen_cohort_scope', None)
    if scope is not None:
        scope = Path(scope).resolve()
        alias = args.output / 'game'
        if game != alias and game.resolve() != scope:
            raise ValueError('Frozen evaluation wrapper selected a game outside its cohort scope')
        if os.path.lexists(alias) and alias.resolve() != scope:
            raise ValueError('Frozen evaluation output points to a different private game')
        game = scope
        report['game_runtime'] = os.environ['SOKURL_GAME_DIR'] = str(game)
    prepared = False
    phases = report.get("phase_plan", DEFAULT_PHASES)
    for phase, (_, budget) in enumerate(phases[:1] if args.stop_at is not None else phases):
        if args.stop_at is not None and len(report["games"]) == args.stop_at:
            break
        passive_goal = report.get('passive_match_goal')
        if passive_goal is not None and sum(row["role"] == "MarisaPassive" for row in report["games"]) == passive_goal:
            continue
        if passive_goal is None and sum(row["phase"] == phase for row in report["games"]) == budget:
            continue
        if not prepared:
            if game.exists():
                reopen_private_game(game, args.output)
            else:
                template = Path(os.environ.get(
                    "SOKURL_GAME_TEMPLATE", ROOT / "rl/runs/post-reboot-startup-20261101/game"))
                private_game(template, game, bridge=args.bridge)
            if scope is not None and not os.path.lexists(alias):
                from runtime_storage import link_directory
                link_directory(alias, game)
            if getattr(args, 'corner_break_task', False):
                (game / 'replay').mkdir(exist_ok=True)
            configure_game(str(game))
            # Each stage closes its own native batch. The learner retains the
            # private archive registration for its entire runtime.
            prepared = True
        model, stopped = stage(model, args, report, phase, episode, interface, scripts, game, stop_control)
        if stopped:
            return True
        if (getattr(args, 'pause_between_stages', False) and phase + 1 < len(phases)
                and sum(row['phase'] == phase for row in report['games']) == budget):
            report['stage_boundary_pause'] = phase + 1
            return True
    return False


def run(args):
    from frozen_eval_cohort import FrozenEvaluationCohort
    from runtime_storage import STORAGE_ROOT
    cohort = FrozenEvaluationCohort.from_options(args, STORAGE_ROOT)
    if cohort is None:
        return run_owned(args, None)
    with cohort.claim():
        return run_owned(args, cohort)


def cpu_execution_plan(args):
    """Keep operational limits out of the checkpoint identity."""
    lanes = getattr(args, 'lane_count', 4)
    workers = getattr(args, 'sampler_workers', 0)
    threads = getattr(args, 'learner_threads', 1)
    max_cycles = getattr(args, 'max_cycles', 0)
    split = getattr(args, 'split_seat_readers', False)
    b2ppo = getattr(args, 'b2ppo_stage', 0)
    device = getattr(args, 'learner_device', 'cpu')
    if device == 'cuda':
        if not b2ppo:
            raise ValueError('--learner-device cuda requires b2PPO')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA learner requested but PyTorch cannot access CUDA')
    if b2ppo and (lanes not in (4, 6) or workers != lanes or b2ppo not in (1, 2)):
        raise ValueError('b2PPO requires four or six lanes with one sampler per lane')
    if b2ppo == 2 and not getattr(args, 'passive_corner_reference', None):
        raise ValueError('b2PPO stage 2 requires a frozen passive corner reference')
    if getattr(args, 'profile_sampling', False) and not workers:
        raise ValueError('--profile-sampling requires sampler workers')
    if split and (lanes != 4 or workers != 4 or getattr(args, 'single_role', None) != 'MarisaGodToPassive'):
        raise ValueError('--split-seat-readers requires four lanes and four sampler workers with MarisaGodToPassive')
    if split and os.environ.get('SOKURL_COMPACT_OBSERVATION', '0') != '0':
        raise ValueError('--split-seat-readers requires SOKURL_COMPACT_OBSERVATION=0')
    if workers not in (0, 2, 3, 4, 6) or workers > lanes or not 1 <= threads <= (os.cpu_count() or 1) or max_cycles < 0:
        raise ValueError('Invalid sampler, learner or cycle budget')
    if not (workers or threads != 1 or max_cycles):
        return None, None
    if (getattr(args, 'single_role', None) != 'MarisaGodToPassive' or lanes not in (4, 6)
            or args.stop_at is not None or args.frozen or getattr(args, 'full_mix_arm', None) or args.fixed_weather
            or mask_passive_corner_hp(args)):
        raise ValueError('Parallel runs require four or six full-health God-to-passive training lanes with visible HP')
    extra = workers if split else 0
    readers = dict(split_seat_readers=split, seat_reader_processes=(workers or 1) + extra,
                   extra_reader_processes=extra)
    execution = dict(sampler_workers=workers, learner_threads=threads, max_cycles=max_cycles, **readers)
    identity = None
    if workers or threads != 1:
        identity = dict(sampler_workers=workers, learner_threads=threads,
                        sampler_sha256=sha256(ROOT / 'rl/tools/parallel_bo3.py') if workers else None,
                        learner_sha256=sha256(ROOT / 'rl/src/soku_rl/rl/learner_threads.py'))
        if split:
            identity.update(readers)
        if b2ppo:
            execution.update(algorithm='b2PPO', b2ppo_stage=b2ppo)
            if device == 'cuda':
                execution.update(learner_device=device, gpu=torch.cuda.get_device_name(),
                                 torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
                identity.update(learner_device=device, cuda_sources={
                    name: sha256(ROOT / 'rl/src/soku_rl/rl' / name)
                    for name in ('b2ppo_learner.py', 'b2ppo_sequences.py')})
            identity.update(algorithm='b2PPO', b2ppo_stage=b2ppo, scheduler_sha256=sha256(ROOT / 'rl/tools/b2ppo.py'))
            if b2ppo == 2:
                identity['teacher_scheduler_sha256'] = sha256(ROOT / 'rl/src/soku_rl/rl/b2ppo_teacher.py')
    return execution, identity


def run_owned(args, cohort):
    execution, cpu_identity = cpu_execution_plan(args)
    out = args.output = args.output.resolve()
    corner_task = getattr(args, 'corner_break_task', False)
    from runtime_storage import STORAGE_ROOT
    if not out.is_relative_to((STORAGE_ROOT / "runs").resolve()) or out.exists() != args.resume:
        raise ValueError("Use an isolated output under the configured storage root, or --resume it")
    if cohort is None and any((p.info["name"] or "").lower() == "th123.exe" for p in psutil.process_iter(["name"])):
        raise RuntimeError("Native resources are occupied")
    named = read(args.named_model / "manifest.json")
    shared_actor = named.get('architecture') == SHARED_TARGET_CARD_ARCHITECTURE
    if shared_actor:
        if (named.get('input_executor') != FORWARD_BUFFER_VERSION
                or named.get('actor_lstms') != 1 or named.get('critic_lstms') != 1
                or not args.forward_buffer_guard):
            raise ValueError('bBBC requires the verified single Actor and pending 236 executor')
    hashes = dict(base=sha256(args.named_model / "base.zip"), head=sha256(args.named_model / "card-head.pt"),
                  bridge=sha256(args.bridge), env=sha256(DEFAULT_ENV), seed=args.seed,
                  cast_cost=0. if corner_task else CAST_COST)
    if corner_task:
        hashes['corner_break_task'] = dict(break_frames=600, damage_frames=600,
            opponent_max_spirit=1000, opponent_hp_mask=10000,
            threshold_over=200, recovery_over=50, gae_lambda_unit='decision',
            source_sha256={name:sha256(ROOT / 'rl/src/soku_rl/rl' / name) for name in (
                'corner_break_task.py', 'guard_spirit_credit.py', 'target_card_view.py')})
    before = getattr(args, 'corner_break_before_reference', None)
    after = getattr(args, 'corner_break_after_reference', None)
    if before is not None or after is not None:
        coefficient = args.corner_break_reference_coef
        if (not corner_task or before is None or after is None or args.stop_at is not None
                or args.frozen or not np.isfinite(coefficient) or coefficient <= 0):
            raise ValueError('Both corner reference checkpoints and a positive training KL weight are required')
        reference_spec = dict(coefficient=coefficient,
                              objective='KL(reference||student), packed actions, mean per active phase',
                              source_sha256={name: sha256(ROOT / 'rl/src/soku_rl/rl' / name) for name in
                                             ('corner_phase_reference.py', 'response_window_ppo.py')})
        for key, pointer in (('before', before), ('after', after)):
            reference_spec[key] = checked_reference(pointer, key)
        hashes['corner_break_references'] = reference_spec
    if shared_actor:
        hashes.update(architecture=SHARED_TARGET_CARD_ARCHITECTURE,
                      shared_policy_sha256=sha256(ROOT / 'rl/src/soku_rl/rl/target_card_ppo.py'),
                      shared_head_sha256=sha256(ROOT / 'rl/src/soku_rl/rl/card_hand_residual.py'))
    if getattr(args, 'forward_buffer_guard', False):
        hashes['forward_buffer_guard'] = dict(version=FORWARD_BUFFER_VERSION,
            min_gap_frames=FORWARD_BUFFER_GAP,
            source_sha256=sha256(ROOT / 'rl/src/soku_rl/rl/factual65_policy.py'))
    if hashes["base"] != named["base_sha256"] or hashes["head"] != named["head_sha256"] or hashes["bridge"] != args.bridge_sha:
        raise ValueError("Named aBC or Bridge differs from the verified inputs")
    phases = EXPANDED_PHASES if args.expanded_roster else DEFAULT_PHASES
    lane_count = getattr(args, "lane_count", 4)
    full_mix_arm = getattr(args, 'full_mix_arm', None)
    workers = getattr(args, 'sampler_workers', 0)
    passive_match_goal = getattr(args, 'passive_match_goal', None)
    if passive_match_goal is not None and (
            full_mix_arm != 'passive4' or args.matches is not None
            or type(passive_match_goal) is not int or passive_match_goal < 1
            or args.world_seed_override is not None):
        raise ValueError('A passive match goal requires the four-passive arm and replaces the total quota')
    lane_plans = lane_quotas = None
    if lane_count not in (4, 6):
        raise ValueError("Only four or six BO3 lanes are supported")
    if getattr(args, "passive_god_two_cycle", False):
        if (lane_count, getattr(args, "round_limit", None),
                getattr(args, "passive_profile", None)) != (6, 7200, "responsive_keepaway"):
            raise ValueError("Two-cycle course requires six lanes, 7200F and responsive_keepaway")
        phases = (("MarisaPassive", 300), ("MarisaGod", 150),
                  ("MarisaPassive", 300), ("MarisaGod", 150))
    if getattr(args, 'single_role', None):
        matches = 200 if args.matches is None else args.matches
        if matches < lane_count or matches % lane_count:
            raise ValueError('Single-role matches must be a positive multiple of active lanes')
        phases = ((args.single_role, matches),)
    damage_goal = getattr(args, 'damage_goal_hp', None)
    if damage_goal is not None and (getattr(args, 'single_role', None) != 'MarisaPassive'
                                    or getattr(args, 'round_limit', None) != 7200
                                    or getattr(args, 'passive_profile', None) not in ('responsive_keepaway', 'corner_hold_back', 'corner_reactive_guard', 'corner_punish_guard')):
        raise ValueError('Damage goal requires 7200F single-role supported passive')
    opponent_start_hp = getattr(args, 'opponent_start_hp', 10000)
    opponent_start_edge = getattr(args, 'opponent_start_edge', False)
    wins_required = getattr(args, 'wins_required', 2)
    if getattr(args, 'single_role', None) == 'MarisaGodToPassive':
        if (args.round_limit != 7200 or wins_required != 2 or opponent_start_hp != 10000
                or args.passive_profile != 'responsive_keepaway'
                or getattr(args, 'passive_god_two_cycle', False) or args.expanded_roster):
            raise ValueError('God to passive requires a full-HP 7200F BO3 and responsive_keepaway')
        hashes['god_to_passive'] = dict(damage_threshold=[4000, 6000], seed='world_seed',
            trigger='round_damage_dealt > threshold', passive='responsive_keepaway',
            source=sha256(ROOT / 'rl/src/soku_rl/rl/god_to_passive.py'))
    mask_corner_hp = mask_passive_corner_hp(args)
    no_chip = getattr(args, 'passive_no_chip_visible_hp', False)
    chain = getattr(args, 'pressure_chain_credit', None)
    if chain:
        if (args.frozen or corner_task or getattr(args, 'guard_contact_credit', False)
                or getattr(args, 'guard_spirit_credit', False) or getattr(args, 'opponent_spirit_coefficient', 0.)):
            raise ValueError('Pressure chains require BO3 training without other spirit shaping')
        if chain == 'passive' and args.single_role not in ('MarisaGodToPassive', 'MarisaPassive'):
            raise ValueError('Passive chains require a passive or switching opponent')
        hashes['pressure_chain_credit'] = dict(
            scope=chain, allocation='confirmed_contact_windows_v2',
            break_bonus=.05, finish_share=.5, recovery_over=50,
            cumulative_loss_over=200, gap_penalty=.0025, actor_only=True,
            source={name:sha256(ROOT / 'rl/src/soku_rl/rl' / name) for name in (
                'pressure_chain.py', 'pressure_trajectory.py', 'bo3_training_env.py',
                'passive_corner_credit.py', 'corner_break_task.py', 'frame_decisions.py')})
    pressure_reference = passive_reference_spec(args)
    if pressure_reference is not None:
        hashes['passive_corner_reference'] = pressure_reference
    if mask_corner_hp or no_chip:
        if (args.single_role not in ('MarisaGodToPassive', 'MarisaPassive') or
                args.passive_profile != 'responsive_keepaway' or
                (args.round_limit, wins_required, opponent_start_hp, opponent_start_edge) != (7200, 2, 10000, False)):
            raise ValueError('Passive corner training and evaluation require a full-health responsive BO3')
        credit = getattr(args, 'passive_corner_break_credit', False) or no_chip
        if credit and (args.frozen or args.single_role != 'MarisaGodToPassive'):
            raise ValueError('Passive guard credit requires the God to passive training role')
        if mask_corner_hp:
            hashes['passive_corner_hp_mask'] = dict(constant=10000, wall_distance=100, separation=160)
        if no_chip:
            hashes['passive_no_chip_visible_hp'] = True
        hashes['passive_corner_break_credit'] = credit
        if credit:
            hashes['passive_corner_reward_gate'] = dict(
                wall_distance=None, held_back=False, separation=None, contact='native_block',
                settlement='pressure_chain' if chain else 'crush_only_with_recovery_penalty')
        hashes['passive_corner_source'] = {name:sha256(ROOT / 'rl/src/soku_rl/rl' / name)
            for name in ('passive_corner_credit.py', 'guard_spirit_credit.py', 'corner_break_task.py',
                         'target_card_view.py', 'bo3_training_env.py')}
    if full_mix_arm:
        bbbc_mix = full_mix_arm in ('passive4', 'god4')
        if (lane_count != 6 or args.round_limit != 7200 or wins_required != 2 or
                args.passive_profile != 'responsive_keepaway' or
                (not bbbc_mix and args.fixed_weather != 'clear') or opponent_start_hp != 10000 or
                opponent_start_edge or args.corner_opening_distance != 0 or
                args.opponent_start_spirit_cap is not None or args.spirit_cap_recovery_loss or
                args.opponent_spirit_coefficient or damage_goal is not None or
                args.single_role is not None or args.expanded_roster or
                args.passive_god_two_cycle or args.stop_at is not None or
                args.frozen or args.oge_artifact is not None or
                args.initial_checkpoint is None):
            raise ValueError('Full-match comparison requires one verified six-lane BO3 source')
        if bbbc_mix and not shared_actor:
            raise ValueError('The b-series mixed curriculum requires bBBC packed PPO')
        phases, lane_plans, lane_quotas = full_mix_plan(full_mix_arm, getattr(args, 'matches', None))
        if passive_match_goal is not None:
            phases, lane_quotas = ((FULL_MIX_ROLE, passive_match_goal),), None
    short_corner = (wins_required == 1 and args.passive_profile == 'corner_reactive_guard'
                    and getattr(args, 'single_role', None) == 'MarisaPassive'
                    and getattr(args, 'round_limit', None) in (900, 7200))
    frozen_responsive_short = (
        getattr(args, 'frozen', False) and wins_required == 1 and
        args.passive_profile == 'responsive_keepaway' and
        getattr(args, 'single_role', None) == 'MarisaPassive' and
        getattr(args, 'round_limit', None) == 900 and
        opponent_start_hp == 500 and opponent_start_edge and
        getattr(args, 'corner_opening_distance', 0) == 600)
    reduced_hp_allowed = (getattr(args, 'single_role', None) == 'MarisaPassive' and
                          (short_corner or frozen_responsive_short or
                           (getattr(args, 'round_limit', None) == 7200
                                            and damage_goal == 10000)))
    if (type(opponent_start_hp) is not int or not 1 <= opponent_start_hp <= 10000
            or (opponent_start_hp != 10000 and not reduced_hp_allowed)):
        raise ValueError('Reduced opponent start HP requires an approved MarisaPassive scene')
    edge_profile = args.passive_profile in ('corner_hold_back', 'corner_reactive_guard', 'corner_punish_guard')
    frozen_responsive_corner = (args.passive_profile == 'responsive_keepaway'
                                and getattr(args, 'frozen', False) and opponent_start_edge)
    if (opponent_start_edge != (edge_profile or frozen_responsive_corner)
            or (opponent_start_edge and opponent_start_hp != 500 and not corner_task)):
        raise ValueError('Corner hold-back requires 500 HP and native board-edge placement')
    corner_opening_distance = getattr(args, 'corner_opening_distance', 0)
    if (corner_opening_distance not in (0, 600)
            or (corner_opening_distance and not opponent_start_edge)):
        raise ValueError('Corner opening distance must be 600 with the 500 HP edge scene')
    spirit_cap = getattr(args, 'opponent_start_spirit_cap', None)
    cap_loss = getattr(args, 'spirit_cap_recovery_loss', False)
    pressure_coefficient = getattr(args, 'opponent_spirit_coefficient', 0.)
    guard_credit = getattr(args, 'guard_spirit_credit', False)
    contact_credit = getattr(args, 'guard_contact_credit', False)
    if guard_credit and contact_credit:
        raise ValueError('Choose one guard credit settlement rule')
    if (not isinstance(pressure_coefficient, (int, float)) or
            not 0. <= pressure_coefficient <= .2 or
            (pressure_coefficient and (not short_corner or spirit_cap != 800 or
                                       not cap_loss or getattr(args, 'frozen', False)))):
        raise ValueError('Opponent-only spirit shaping requires a training 800-cap single round')
    if (guard_credit or contact_credit) and (pressure_coefficient or not short_corner or spirit_cap != 800
                         or not cap_loss or getattr(args, 'frozen', False)
                         or getattr(args, 'fixed_weather', None) != 'clear'):
        raise ValueError('Guard credit requires the isolated Clear 800-cap training round')
    if (spirit_cap is not None or cap_loss) and not (
            spirit_cap == 800 and cap_loss and opponent_start_edge and
            args.passive_profile in ('corner_punish_guard', 'corner_reactive_guard') and
            getattr(args, 'single_role', None) == 'MarisaPassive' and
            (damage_goal == 10000 or short_corner) and corner_opening_distance == 600):
        raise ValueError('800-cap recovery course requires the 500-HP reactive corner setup')
    if wins_required == 1 and not corner_task and not ((short_corner or frozen_responsive_short) and damage_goal is None and
                                   opponent_start_hp == 500 and opponent_start_edge and
                                   corner_opening_distance == 600 and
                                   ((spirit_cap == 800 and cap_loss and args.round_limit == 7200)
                                    or (spirit_cap is None and not cap_loss and args.round_limit == 900))):
        raise ValueError('One-round course requires the 500-HP nonattacking corner scene')
    total_matches = sum(budget for _, budget in phases)
    if passive_match_goal is None and lane_quotas is None and any(budget % lane_count for _, budget in phases):
        raise ValueError("Every phase must divide equally across active lanes")
    if lane_quotas is not None:
        for (role, budget), bindings, quotas in zip(phases, lane_plans, lane_quotas):
            if (sum(quotas) != budget or len(bindings) != lane_count or
                    len(quotas) != lane_count or
                    any(quotas[i] != quotas[i+1] or bindings[i][1:] != (0,)
                        or bindings[i+1][1:] != (1,) or bindings[i][0] != bindings[i+1][0]
                        for i in range(0, lane_count, 2))):
                raise ValueError('Full-match comparison requires balanced paired seats and quotas')
    if getattr(args, "passive_god_two_cycle", False) or lane_count != 4 or damage_goal is not None or workers:
        hashes.update(lane_count=lane_count, round_limit=args.round_limit,
                      paired_seeds=lane_count == 6,
                      passive_profile=args.passive_profile,
                      phase_plan=[list(phase) for phase in phases],
                      pause_between_stages=getattr(args, 'pause_between_stages', False),
                      damage_goal_hp=damage_goal)
    if full_mix_arm:
        hashes.update(full_mix_arm=full_mix_arm,
                      phase_lane_plan=[[list(binding) for binding in phase] for phase in lane_plans],
                      full_mix_source={name:sha256(ROOT / path) for name,path in (
                          ('trainer', 'rl/tools/train_target_card_bo3.py'),
                          ('training_env', 'rl/src/soku_rl/rl/bo3_training_env.py'),
                          ('contract', 'rl/src/soku_rl/rl/bo3_contract.py'),
                          ('result_reward', 'rl/src/soku_rl/rl/bo3_result_reward.py'))})
        if passive_match_goal is None:
            hashes['phase_lane_quotas'] = [list(phase) for phase in lane_quotas]
        else:
            hashes['passive_match_goal'] = passive_match_goal
    if opponent_start_hp != 10000:
        hashes['opponent_start_hp'] = opponent_start_hp
    if opponent_start_edge:
        hashes['opponent_start_edge'] = True
        hashes['corner_opening_distance'] = corner_opening_distance
    if spirit_cap is not None:
        hashes['opponent_start_spirit_cap'] = spirit_cap
        hashes['spirit_cap_recovery_loss'] = cap_loss
    if pressure_coefficient:
        hashes['opponent_spirit_coefficient'] = pressure_coefficient
        hashes['opponent_spirit_source'] = {
            name: sha256(ROOT / path) for name, path in (
                ('potential', 'rl/src/soku_rl/rl/pressure_curriculum.py'),
                ('signed_adapter', 'rl/src/soku_rl/rl/pressure_signed.py'),
            )
        }
    if guard_credit:
        hashes['guard_spirit_credit'] = True
        hashes['guard_spirit_credit_source'] = {
            name: sha256(ROOT / path) for name, path in (
                ('ledger', 'rl/src/soku_rl/rl/guard_spirit_credit.py'),
                ('training_env', 'rl/src/soku_rl/rl/bo3_training_env.py'),
            )
        }
    if contact_credit:
        hashes['guard_contact_credit'] = dict(gap_cumulative_debits=[[75, .5], [90, 1.], [120, 1.2]],
                                              gae_lambda_unit='decision')
        if contact_credit == 'threshold':
            hashes['guard_contact_credit'] = dict(per_attack_strictly_over=200, reward=.0025,
                                                  recovery='revoke_all_after_gap_recovery', recovery_tolerance=50,
                                                  gae_lambda_unit='decision')
        hashes['guard_contact_credit_source'] = {
            name: sha256(ROOT / path) for name, path in (
                ('ledger', 'rl/src/soku_rl/rl/guard_spirit_credit.py'),
                ('training_env', 'rl/src/soku_rl/rl/bo3_training_env.py'),
                ('gae', 'rl/src/soku_rl/rl/frame_decisions.py'),
                ('trainer', 'rl/tools/train_target_card_bo3.py'),
            )
        }
    if wins_required == 1:
        hashes['wins_required'] = 1
        hashes['round_episode_source'] = {
            name: sha256(ROOT / path) for name, path in (
                ('trainer', 'rl/tools/train_target_card_bo3.py'),
                ('contract', 'rl/src/soku_rl/rl/bo3_contract.py'),
                ('result_reward', 'rl/src/soku_rl/rl/bo3_result_reward.py'),
                ('training_env', 'rl/src/soku_rl/rl/bo3_training_env.py'),
            )
        }
    initial = getattr(args, 'initial_checkpoint', None)
    artifact = getattr(args, 'oge_artifact', None)
    if initial:
        hashes['initial_checkpoint'] = sha256(initial)
    if artifact:
        hashes['oge_artifact'] = sha256(artifact)
    if initial or getattr(args, 'frozen', False):
        hashes['frozen'] = getattr(args, 'frozen', False)
    if (artifact or getattr(args, 'frozen', False)) and not initial:
        raise ValueError('OGE and frozen trials require an independent packed initial checkpoint')
    if getattr(args, 'frozen', False) and args.stop_at is not None:
        raise ValueError('Use --single-role --matches for frozen evaluation')
    if getattr(args, 'card_credit_audit', False):
        hashes['card_credit_audit'] = True
    if getattr(args, 'credit_assignment_audit', False):
        if not contact_credit or getattr(args, 'frozen', False) or args.stop_at is not None:
            raise ValueError('Credit assignment audit requires the contact-credit training path')
        hashes['credit_assignment_audit'] = {
            'source': sha256(ROOT / 'rl/src/soku_rl/rl/credit_assignment_audit.py'),
            'optimizer_hook': sha256(ROOT / 'rl/src/soku_rl/rl/response_window_ppo.py')}
    if getattr(args, 'fixed_weather', None) is not None:
        hashes['fixed_weather'] = args.fixed_weather
    hashes['decision_timing'] = 'independent_4f_per_match_v1'
    report = dict(status="PREPARING", games=[], cycles=[], reset_receipts=[], inputs=hashes,
                  quota=total_matches, oge=artifact is not None,
                  card_credit_audit=getattr(args, 'card_credit_audit', False))
    if execution is not None:
        report['execution'] = execution
    if cpu_identity is not None:
        hashes['cpu_execution'] = cpu_identity
    if cohort is not None:
        report['frozen_cohort'] = cohort.metadata()
    prefix_path = getattr(args, 'fixture_prefix_report', None)
    if prefix_path is not None:
        prefix, prefix_games = read_fixture_prefix(prefix_path, initial, hashes, args)
        report['fixture_prefix'] = hashes['fixture_prefix'] = prefix
        report['games'] = prefix_games.copy()
        # Until a new game settles, the unchanged external checkpoint is a
        # complete recovery point even if the first new rollout is interrupted.
        report['checkpoint'] = {key:prefix['source_checkpoint'][key] for key in ('path','sha256','completed')}
    if lane_plans is not None:
        report['phase_lane_plan'] = hashes['phase_lane_plan']
        if passive_match_goal is None:
            report['phase_lane_quotas'] = hashes['phase_lane_quotas']
        else:
            report['passive_match_goal'] = passive_match_goal
    safety_frames = args.safety_frames
    seed_overrides = []
    stop_control = StopControl(out, report)
    model = None
    if args.resume:
        prior = read(out / "report.json")
        if prior.get('frozen_cohort') is not None and prior['frozen_cohort'] != report.get('frozen_cohort'):
            raise ValueError('Frozen evaluation resume requires the original private game and cohort')
        seed_overrides = prior.get("world_seed_overrides", [])
        if not args.expanded_roster and "phase_plan" in prior:
            phases = tuple(tuple(row) for row in prior["phase_plan"])
        if safety_frames is None:
            safety_frames = prior.get("safety_frames")
        can_resume = prior["status"] in ("FAILED", "STOPPED")
        if not can_resume or not prior.get("native_closed") or prior["inputs"] != hashes:
            raise ValueError("Resume requires a matching stopped or failed run")
        checkpoint = prior.get("checkpoint")
        if prefix_path is not None:
            if (prior.get('fixture_prefix') != prefix or prior['games'][:prefix['boundary']] != prefix_games
                    or checkpoint is None or checkpoint['completed'] < prefix['boundary']):
                raise ValueError('Continuation changed the inherited KL fixture prefix')
            if (Path(checkpoint['path']).resolve().parent != out
                    and checkpoint != report['checkpoint']):
                raise ValueError('Continuation points outside its checkpoint directory and verified KL boundary')
        if checkpoint is None:
            if prior["games"] or (not initial and not shared_actor) or (initial and "initial_checkpoint" not in prior):
                raise ValueError("Zero-game resume requires an unchanged initial checkpoint")
            saved = None
            if initial:
                source = prior["initial_checkpoint"]
                if source["path"] != str(initial.resolve()) or sha256(source["path"]) != source["sha256"]:
                    raise ValueError("Initial checkpoint changed")
                saved = read(initial)
                if sha256(saved["model"]) != saved["model_sha256"] or sha256(saved["rng"]) != saved["rng_sha256"]:
                    raise ValueError("Initial model or RNG changed")
        else:
            if sha256(checkpoint["path"]) != checkpoint["sha256"]:
                raise ValueError("Checkpoint changed")
            saved = read(Path(checkpoint["path"]))
            validate_curriculum(saved["games"], phases, lane_count, lane_plans, lane_quotas, passive_match_goal)
            if sha256(saved["model"]) != saved["model_sha256"] or sha256(saved["rng"]) != saved["rng_sha256"]:
                raise ValueError("Model or RNG checkpoint changed")
            if prefix_path is not None:
                validate_continuation_games(checkpoint, saved['games'], prior['games'], prefix_games,
                                            hashes['seed'], total_matches)
        report.update(games=prior["games"] if checkpoint is None else saved["games"],
                      cycles=prior["cycles"], reset_receipts=prior["reset_receipts"],
                      opponent_hp_patches=prior.get('opponent_hp_patches', []),
                      prior_errors=prior.get("prior_errors", []) + ([prior["error"]] if "error" in prior else []))
        if checkpoint is not None:
            report["checkpoint"] = checkpoint
        if prefix_path is not None:
            # PPO can update between settled matches; only persisted updates
            # belong to the recovered student's optimization history.
            report['cycles'] = [c for c in report['cycles'] if c['transitions'] <= saved['transitions']
                                and c['updates'] <= saved['updates']]
        if 'initial_checkpoint' in prior:
            report['initial_checkpoint'] = prior['initial_checkpoint']
        target = stop_control.read()
        if target is not None and target <= len(report["games"]) and prior["status"] == "STOPPED":
            return
        model = Path(saved["model"]) if saved is not None else None
    else:
        out.mkdir()
        if initial:
            saved = read(initial)
            if sha256(saved['model']) != saved['model_sha256'] or sha256(saved['rng']) != saved['rng_sha256']:
                raise ValueError('Initial model or RNG differs from its receipt')
            report['initial_checkpoint'] = dict(path=str(initial.resolve()), sha256=sha256(initial))
            model = Path(saved['model'])
    if safety_frames is None:
        safety_frames = OBSERVATION_HORIZON
    if type(safety_frames) is not int or safety_frames < OBSERVATION_HORIZON:
        raise ValueError(f"Safety horizon must be at least {OBSERVATION_HORIZON} frames")
    report.update(safety_frames=safety_frames, observation_horizon=OBSERVATION_HORIZON,
                  roles=[role for role, _ in phases], phase_plan=phases,
                  world_seed_overrides=world_seed_overrides(seed_overrides, args.world_seed_override,
                                                           phases, report["games"], lane_count))
    atomic_json(out / "report.json", report)
    game = out / "game"
    os.environ.update(SOKURL_GAME_DIR=str(game), SOKURL_TRAINING_BO3="1", SOKURL_FRESH_RESET="1",
                      SOKURL_SPLIT_SEAT_READERS="0",
                      SOKURL_HUMAN_MATCH="0", SOKURL_IDLE_WAIT="1", SOKURL_MUTE_AUDIO="1",
                      SOKURL_NATIVE_INPUT_COUNTERS="1", SOKURL_ANIMATION_PLAYERS_ONLY="1",
                      SOKURL_COMBAT_EVENTS="1", SOKURL_COMBAT_PROVENANCE_V10="1", SOKURL_WEATHER_HP_AUDIT="1")
    for key in ("SOKURL_FAST_RESET_PROVIDER", "SOKURL_FIXED_WEATHER", "SOKURL_ISOLATED_GAME_ROOT"):
        os.environ.pop(key, None)
    cfg = OmegaConf.to_container(OmegaConf.load(DEFAULT_ENV), resolve=True)
    episode = replace(EpisodeConfig.from_dict(cfg["episode"]), max_frames=safety_frames, combat_reward=None)
    interface = LearningInterface(episode, replace(LearningConfig(**cfg["wrappers"]), health_potential_scale=0.))
    scripts = package(DEFAULT_ENV)
    torch.set_num_threads(1)
    try:
        with fast_runtime():
            stopped = run_stages(model, args, report, episode, interface, scripts, game, stop_control)
        target = sum(budget for _, budget in phases) if args.stop_at is None else args.stop_at
        finished = (len(report["games"]) if passive_match_goal is None
                    else sum(row["role"] == "MarisaPassive" for row in report["games"]))
        if not stopped and finished != target:
            raise RuntimeError(f"Expected exactly {target} completed matches")
        if corner_task:
            report["corner_break_summary"] = summarize_corner_break(report["games"])
        else:
            report["phase_summary"] = summarize(report["games"], phases, wins_required)
        report["status"] = "STOPPED" if stopped or args.stop_at is not None else "COMPLETE"
        if args.stop_at is not None:
            report["requested_stop_at"] = args.stop_at
    except BaseException as exc:
        report.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        dll = game / "modules/SokuRLBridge/SokuRLBridge.dll"
        report["bridge_verified"] = dll.exists() and sha256(dll) == args.bridge_sha
        report["native_closed"] = (cohort.native_closed() if cohort is not None else
                                   not any((p.info["name"] or "").lower() == "th123.exe"
                                           for p in psutil.process_iter(["name"])))
        atomic_json(out / "report.json", report)


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Atomically replace OUTPUT/stop-at.json with {"stop_at": 60} to stop at a cumulative '
               'BO3 count. Already started matches finish. Use null to clear the request before draining starts.',
    )
    for name in ("named_model", "bridge", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--bridge-sha", required=True)
    parser.add_argument("--seed", type=int, default=2026111767)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--b2ppo-stage", type=int, choices=(0, 1, 2), default=0,
                        help="1 independent lanes, 2 also overlap frozen teacher inference")
    parser.add_argument("--profile-sampling", action="store_true")
    parser.add_argument("--sampler-workers", type=int, choices=(0, 2, 3, 4, 6), default=0,
                        help="Split God-to-passive lanes across synchronous sampler processes")
    parser.add_argument("--split-seat-readers", action="store_true",
                        help="Use one extra seat reader per sampler for four MarisaGodToPassive lanes with four workers")
    parser.add_argument("--learner-device", choices=("cpu", "cuda"), default="cpu",
                        help="b2PPO optimizer and recurrent replay device. Sampling stays on CPU.")
    parser.add_argument("--learner-threads", type=int, default=1,
                        help="CPU threads during PPO updates and recurrent history refresh")
    parser.add_argument("--max-cycles", type=int, default=0,
                        help="Stop a performance trial after this many new rollouts (0 for full course)")
    parser.add_argument("--stop-at", type=int, choices=range(4, 100), metavar="FIRST_STAGE_BO3")
    parser.add_argument("--safety-frames", type=int, help="Outer episode safety horizon; resumes inherit the saved setting")
    parser.add_argument("--expanded-roster", action="store_true", help="Use Youmu and Cirno blocks after the first 200 matches")
    parser.add_argument('--initial-checkpoint', type=Path, help='Verified packed checkpoint JSON for an independent trial')
    parser.add_argument('--fixture-prefix-report', type=Path,
                        help='Finish a stopped paired KL course with its original fixtures and no teacher.')
    parser.add_argument('--single-role', choices=(*GOD_OPPONENTS, 'MarisaPassive', 'MarisaGodToPassive'))
    parser.add_argument('--passive-corner-break-credit', action='store_true',
                        help='Mask opponent HP near corners and score passive guard pressure anywhere.')
    parser.add_argument('--pressure-chain-credit', choices=('passive', 'all'),
                        help='Assign break credit to pressure decisions and gap penalties to follow-ups '
                             'during passive control or throughout ordinary BO3 training.')
    parser.add_argument('--mask-passive-corner-hp', action='store_true',
                        help='Apply the same local opponent HP observation mask without changing rewards.')
    parser.add_argument('--passive-no-chip-visible-hp', action='store_true',
                        help='Keep true HP visible, exclude confirmed block chip across the passive phase, '
                             'and score passive guard pressure anywhere.')
    parser.add_argument('--passive-corner-reference', type=Path,
                        help='Masked-HP teacher checkpoint for defended passive corners in mixed BO3 training.')
    parser.add_argument('--passive-corner-reference-coef', type=float,
                        help='KL weight for the passive corner teacher (default 0.1 with a teacher).')
    parser.add_argument('--opponent-start-hp', type=int, default=10000,
                        help='Set passive opponent HP at the beginning of each native small round')
    parser.add_argument('--opponent-start-edge', action='store_true',
                        help='Place the low-HP hold-back opponent at its board edge every native round')
    parser.add_argument('--corner-opening-distance', type=int, default=0,
                        help='Opt-in 600-unit learner-to-corner-opponent opening separation')
    parser.add_argument('--opponent-start-spirit-cap', type=int, choices=(800,),
                        help='Opt-in verified 800-cap opening for the corner opponent')
    parser.add_argument('--spirit-cap-recovery-loss', action='store_true',
                        help='Forfeit learner on confirmed return of opponent cap to 1000')
    parser.add_argument('--opponent-spirit-coefficient', type=float, default=0.,
                        help='800-cap training only: opponent spirit potential difference, zero at settlement')
    parser.add_argument('--guard-spirit-credit', action='store_true',
                        help='V3: confirmed blocked spirit, recovery/empty-623B clawback and crush bonus')
    contact_mode = parser.add_mutually_exclusive_group()
    contact_mode.add_argument('--guard-contact-credit', action='store_true',
                        help='Opt-in 75/90/120F contact-gap credit and decision-count GAE')
    contact_mode.add_argument('--threshold-guard-credit', dest='guard_contact_credit',
                              action='store_const', const='threshold',
                              help='Reward one native attack over 200 guard spirit; revoke after over 50 recovery between depleting blocks')
    parser.add_argument('--guard-audit', action='store_true',
                        help='Diagnose native back input, block, guard crush and hits per small round')
    parser.add_argument('--forward-buffer-guard', action='store_true',
                        help='Hold down-back for a pending grounded 236 until its input is safe, allowing other actions to replace it')
    parser.add_argument('--matches', type=int,
                        help='BO3 budget for a single role or the bBBC mixed course')
    parser.add_argument('--passive-match-goal', type=int,
                        help='Stop the 4-passive/2-God course at this many completed passive BO3s')
    parser.add_argument('--oge-artifact', type=Path)
    parser.add_argument('--gradient-audit', action='store_true')
    parser.add_argument('--capture-first-rollout', action='store_true')
    parser.add_argument('--card-credit-audit', action='store_true')
    parser.add_argument('--credit-assignment-audit', action='store_true',
                        help='Opt-in per-rollout decision/native-event and PPO 623B credit trace')
    parser.add_argument('--frozen', action='store_true', help='No optimizer updates and all hints disabled')
    parser.add_argument('--frozen-cohort-scope', type=Path, metavar='GAME_PATH',
                        help='Use this fixed private runtime for a member of an explicit evaluation cohort')
    parser.add_argument('--frozen-cohort-manifest', type=Path, metavar='JSON',
                        help='Immutable list of frozen evaluation outputs and their private runtimes')
    parser.add_argument('--fixed-weather', choices=('clear',),
                        help='Lock native weather to Clear for this entire child run')
    parser.add_argument('--lane-count', type=int, choices=(4, 6), default=4)
    parser.add_argument('--round-limit', type=int, choices=(900, 7200))
    parser.add_argument('--wins-required', type=int, choices=(1, 2), default=2,
                        help='Opt-in one native round per learner episode; default is full BO3')
    parser.add_argument('--passive-profile', choices=('evasive_keepaway', 'responsive_keepaway',
                                                     'corner_hold_back', 'corner_reactive_guard',
                                                     'corner_punish_guard'),
                        default='evasive_keepaway')
    parser.add_argument('--damage-goal-hp', type=int, choices=(1000, 3000, 6000, 10000),
                        help='Native opponent forfeit after this much real damage in a passive round')
    parser.add_argument('--passive-god-two-cycle', action='store_true',
                        help='300 responsive passive + 150 God, repeated twice')
    parser.add_argument('--full-mix-arm', choices=('staged', 'mixed', 'passive4', 'god4'),
                        help='Full-BO3 comparison or bBBC six-lane course with --matches')
    parser.add_argument('--pause-between-stages', action='store_true',
                        help='Stop at each exact phase boundary for frozen retention evaluation')
    parser.add_argument("--world-seed-override", nargs=4, type=int, metavar=("PHASE0", "LANE0", "ORDINAL0", "SEED"),
                        help="Replace just one unfinished match's world seed; persist in the run ledger")
    return parser


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
