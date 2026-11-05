"""Bounded native student training with optional attack-only Churn."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import os
from pathlib import Path
import time
import traceback

import numpy as np
import psutil
import torch
from gymnasium import spaces
from omegaconf import OmegaConf
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from event_bc import package, private_game
from finetune_event_choice import evaluation_contract, native_view
from train_action63 import AuditCallback
from train_factual_history_bc import pin_sources
from train_hit_guard import Data, DATASET, FEATURES
from train_position_residual_ppo import BASE_CONFIG, ROOT, TEMPLATE, ContractEnv, read, sha
from train_response_window import zero_state
from soku_rl.policy.action63 import ACTIONS
from soku_rl.rl.action_state_history_bc import WIDTH
from soku_rl.rl.attack_churn import AttackChurnIndex
from soku_rl.rl.combat_branch_bc import ActualRecurrentHistory
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO, FactualHistoryView, initialize_factual_ppo
from soku_rl.rl.factual_history_training import FactualData, score
from soku_rl.rl.frame_decisions import duration_advantages
from soku_rl.rl.hit_credit import record_matched_roots, relocate_hit_credit
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.pressure_churn import PressureChurnConfig, sample_pressure_churn
from soku_rl.rl.recurrent_action63 import causal_actor_distribution
from soku_rl.rl.response_window_ppo import ResponseCallback
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.source_training import tree_equal
from soku_rl.rl.teacher_churn import TeacherChurnConfig, sample_teacher_churn


ARCHIVE = ROOT / "rl/runs/protected-checkpoints/261104_3680"
CHECKPOINT = ARCHIVE / "BC_261104_3680.pt"
BC_HASH = "e98aaef3d0751e28587c58d143175dd36a1107764000d1668d70346de0549b95"
PREP = ROOT / "rl/runs/action-state-bc-20261103/prepared"
PPO_CONFIG = ROOT / "rl/config/action63_lstm256.yaml"
REFERENCE_CONFIG = ROOT / "rl/config/ppo_reference.yaml"
DEFAULT_GAMES = 20


class FactualContractEnv(ContractEnv):
    observation_space = spaces.Box(-np.inf, np.inf, (WIDTH,), np.float32)


class DecisionCount(BaseCallback):
    def __init__(self, response):
        super().__init__()
        self.response = response
        self.actions = Counter()
        self.continuations = 0

    def _on_step(self):
        actions = np.asarray(self.locals["actions"]).reshape(-1)
        for action, (_, new) in zip(actions, self.response.last, strict=True):
            if new:
                self.actions[ACTIONS[int(action)]] += 1
            else:
                self.continuations += 1
        return True


class NativeCreditAudit(BaseCallback):
    """Keep the decision clock and existing contact facts aligned with the buffer."""

    def __init__(self, folder, hit_credit_scale=None, include_counters=False, cut_incoming_hit=False):
        super().__init__()
        self.folder = folder
        self.hit_credit_scale = hit_credit_scale
        self.include_counters = include_counters
        self.cut_incoming_hit = cut_incoming_hit
        self.index = 0

    def _on_rollout_start(self):
        self.rows = []
        self.bindings = defaultdict(set)

    def _on_step(self):
        lanes = []
        for lane, info in enumerate(self.locals["infos"]):
            frames = info["decision_frame_infos"]
            if self.hit_credit_scale is not None:
                for frame in frames:
                    for feedback in frame.get("command_feedback_updates", ()):
                        record_matched_roots(self.bindings, lane, feedback)
            events = [event for frame in frames for event in frame["native_combat_events"]
                      if event.get("hit_or_block") in {"HIT", "BLOCK"}
                      or event.get("kind") == "ACTION_TRANSITION"]
            lanes.append(dict(segment=frames[-1]["segment"], seat=info["learner_seat"],
                              frame_start=frames[0]["frame"] - 1,
                              frame_end=frames[-1]["frame"], events=events,
                              forced=bool(frames[0]["forced_input_continuation"])))
        self.rows.append(lanes)
        return True

    def _on_rollout_end(self):
        self.index += 1
        self.folder.mkdir(exist_ok=True)
        if self.hit_credit_scale is not None:
            buffer = self.model.rollout_buffer
            buffer.actor_rewards, buffer.actor_local_credit, stats = relocate_hit_credit(
                buffer.rewards, self.rows, self.bindings, self.hit_credit_scale,
                include_counters=self.include_counters)
            buffer.actor_trace_cut = np.asarray([
                [any(event.get("hit_or_block") == "HIT" and event["defender_seat"] == row["seat"]
                     for event in row["events"]) for row in lanes] for lanes in self.rows
            ], dtype=bool) if self.cut_incoming_hit else None
            buffer.advantages, _ = duration_advantages(
                buffer.actor_rewards, buffer.values, buffer.episode_starts, buffer.durations,
                buffer.bootstrap_values, buffer.bootstrap_dones, buffer.gamma, buffer.gae_lambda,
                trace_cut=buffer.actor_trace_cut)
            local_advantages, _ = duration_advantages(
                buffer.actor_rewards, buffer.values, buffer.episode_starts, buffer.durations,
                buffer.bootstrap_values, buffer.bootstrap_dones, buffer.gamma, 0.)
            buffer.advantages[buffer.actor_local_credit] = local_advantages[buffer.actor_local_credit]
            stats["local_decisions"] = int(buffer.actor_local_credit.sum())
            atomic_json(self.folder / f"rollout-{self.index:03d}-credit.json", stats)
        atomic_json(self.folder / f"rollout-{self.index:03d}-native.json", self.rows)


def save_verified(model, path):
    model.save(path)
    restored = FactualHistoryPPO.load(path, device="cpu")
    if (parameter_hash(restored.policy) != parameter_hash(model.policy)
            or not tree_equal(restored.policy.optimizer.state_dict(), model.policy.optimizer.state_dict())
            or (restored.num_timesteps, restored._n_updates) != (model.num_timesteps, model._n_updates)):
        raise RuntimeError("1547 PPO checkpoint round trip mismatch")
    return restored


def verify_transfer(model, actor, data, game):
    episode = next(data.episodes(game))
    x = torch.from_numpy(episode["obs"][:96])
    state = tuple(torch.zeros(1, 1, 256) for _ in range(2))
    starts = x.new_zeros(len(x))
    starts[0] = 1
    model.policy.set_training_mode(False)
    actor.set_training_mode(False)
    with torch.no_grad():
        before, old_state = causal_actor_distribution(actor, x, state, starts)
        after, new_state = causal_actor_distribution(model.policy, x, state, starts)
        if not torch.equal(before.distribution.probs, after.distribution.probs) or not tree_equal(old_state, new_state):
            raise RuntimeError("1547 BC Actor/LSTM transfer changed outputs")
        old_values = actor.base.predict_values(x[:, :1481], state, starts)
        new_values = model.policy.predict_values(x, state, starts)
        if not torch.equal(old_values, new_values):
            raise RuntimeError("BC Critic transfer changed values")


def count_anchor_actions(batch, eligible_only):
    sets = batch.teacher_sets
    if eligible_only:
        sets = sets[batch.agreed.cpu().numpy()]
    return Counter({ACTIONS[i]: int(n) for i, n in enumerate(sets.sum(axis=0)) if n})


def drift_summary(initial, trained, data, games):
    before, original = score(initial.policy, data, games, "cpu")
    after, current = score(trained.policy, data, games, "cpu", baseline=original)
    changed = Counter()
    for node, row in current.items():
        if row["prediction"] != original[node]["prediction"]:
            changed[row["group"]] += 1
    return dict(games=games, before=before, after=after, changed_top_action_by_group=dict(changed),
                nodes=len(current), note="Fixed validation recordings, never used by monitor or PPO")


def run(args):
    churn_config = TeacherChurnConfig(args.attack_churn_coef, args.attack_churn_log_margin, max_nodes=4)
    pressure = PressureChurnConfig(args.pressure_churn_max_coef, args.pressure_churn_margin)
    if churn_config.coefficient and pressure.coefficient:
        raise ValueError("Test attack and pressure Churn separately")
    games = args.student_games
    rollout_cap = 256 if games == DEFAULT_GAMES else 512
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT / "rl/runs"):
        raise ValueError("Fresh project-local run required")
    if any((p.info["name"] or "").lower() == "th123.exe" for p in psutil.process_iter(["name"])):
        raise RuntimeError("Existing game process ownership unresolved")
    out.mkdir()
    for key in ("TEMP", "TMP", "MPLCONFIGDIR", "TORCH_HOME", "CUDA_CACHE_PATH"):
        folder = out / key
        folder.mkdir()
        os.environ[key] = str(folder)
    torch.set_num_threads(1)
    report = dict(status="PREPARING", pid=os.getpid(), started=time.time(), seed=args.seed,
                  checkpoint=str(CHECKPOINT), checkpoint_sha256=BC_HASH, student_games_target=games,
                  rollout_cap=rollout_cap,
                  training_games=[], cycles=[], teacher_controls_student=False,
                  teacher_churn_coefficient=churn_config.coefficient,
                  teacher_churn_log_margin=churn_config.log_mass_margin,
                  teacher_churn_in_optimizer=churn_config.coefficient > 0, bc_updates=0,
                  teacher_monitor_enabled=not args.no_teacher_monitor, milestones={},
                  pressure_churn=dict(**asdict(pressure), enabled=pressure.coefficient > 0,
                      weight_rule="clamped current attack-mass excess over frozen initial BC; no schedule"),
                  observation_width=WIDTH, decision_frames=4,
                  actor_filter="narrow stun mask" if args.narrow_stun_mask else "forced continuations only",
                  sealed_test_used=False)
    report_path = out / "report.json"
    atomic_json(report_path, report)
    dll = dll_hash = None
    try:
        if sha(CHECKPOINT) != BC_HASH or read(ARCHIVE / "PROTECTION.json")["sha256"] != BC_HASH:
            raise RuntimeError("Protected BC identity mismatch")
        raw_data = Data()
        data = FactualData(raw_data, PREP)
        # The sampler shares the existing verified train/validation memberships.
        data.train, data.validation = raw_data.train, raw_data.validation
        attack_index = None
        if churn_config.coefficient:
            spec = OmegaConf.load(REFERENCE_CONFIG)
            attack_index = AttackChurnIndex(data, ROOT / spec.bank, spec.bank_sha256)
            report["attack_churn"] = dict(bank_sha256=spec.bank_sha256, inventory=attack_index.inventory,
                family_order=attack_index.order, families_per_rollout=attack_index.families_per_rollout,
                attempts_per_family=attack_index.attempts_per_family, window=churn_config.window,
                max_nodes_per_family=churn_config.max_nodes)
        heldout = sorted(np.random.default_rng(args.seed).choice(data.validation, 8, replace=False).tolist())
        settings = OmegaConf.to_container(OmegaConf.load(PPO_CONFIG), resolve=True)["ppo"]
        if args.gae_lambda_per_4f is not None:
            if not 0 < args.gae_lambda_per_4f <= 1:
                raise ValueError("GAE lambda per 4F must be in (0, 1]")
            settings["gae_lambda"] = args.gae_lambda_per_4f ** .25
        report["gae_lambda_per_4f"] = settings["gae_lambda"] ** 4
        if args.critic_full_return:
            settings["critic_gae_lambda"] = 1.
        phase_rollouts = (args.rollout_decisions or settings["n_steps"], settings["n_steps"])
        report["rollout_decisions_by_phase"] = phase_rollouts
        report.update(settings=settings, heldout_games=heldout, dataset_sha256=sha(DATASET),
                      feature_report_sha256=sha(FEATURES / "report.json"), factual_report_sha256=sha(PREP / "report.json"))
        dummy = DummyVecEnv([FactualContractEnv])
        model, actor = initialize_factual_ppo(CHECKPOINT, dummy, settings, args.seed)
        model.preserve_advantage_sign = args.preserve_advantage_sign
        report["preserve_advantage_sign"] = args.preserve_advantage_sign
        verify_transfer(model, actor, data, data.train[0])
        del actor
        dummy.close()
        report["exact_BC_actor_lstm_critic_transfer"] = True
        initial_path = out / "initial.zip"
        initial = save_verified(model, initial_path)
        pins = pin_sources(out)
        for file in (PPO_CONFIG, BASE_CONFIG, REFERENCE_CONFIG):
            pins[str(file.relative_to(ROOT).as_posix())] = sha(file)
            target = out / "code" / file.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(file.read_bytes())
        identity = read(out / "identity.json")
        identity["files"] = pins
        atomic_json(out / "identity.json", identity)
        cfg = OmegaConf.to_container(OmegaConf.load(BASE_CONFIG), resolve=True)
        if args.relocate_hit_credit and not args.audit_rollout:
            raise ValueError("Relocated Actor hit credit requires rollout audit")
        if args.relocate_counter_credit and not args.relocate_hit_credit:
            raise ValueError("Counter credit requires native Actor hit-credit receipts")
        if args.cut_actor_trace_on_hit and not args.relocate_hit_credit:
            raise ValueError("Actor hit trace cuts require native Actor audit")
        hit_credit_scale = cfg["episode"]["combat_reward"]["scale"] if args.relocate_hit_credit else None
        report["actor_hit_credit_scale"] = hit_credit_scale
        report["actor_counter_credit"] = args.relocate_counter_credit
        report["cut_actor_trace_on_hit"] = args.cut_actor_trace_on_hit
        cfg["output"] = str(out)
        cfg["runtime"].update(game_directory=str(out / "game"), fresh_reset=True,
                              command=[str(ROOT / ".venv/python.exe"), "-B", str(ROOT / "rl/tools/rollout_worker.py")])
        if evaluation_contract(cfg) != read(ARCHIVE / "EVALUATION.json")["evaluation_contract"]:
            raise RuntimeError("Environment contract differs from the frozen 1547 evaluation")
        OmegaConf.save(OmegaConf.create(cfg), out / "environment.yaml")
        private_game(TEMPLATE, out / "game")
        dll = out / "game/modules/SokuRLBridge/SokuRLBridge.dll"
        dll_hash = sha(dll)
        os.environ.update(SOKURL_GAME_DIR=str(out / "game"), SOKURL_ANIMATION_PLAYERS_ONLY="1",
                          SOKURL_COMPACT_OBSERVATION="0", SOKURL_COMBAT_PROVENANCE_V10="1")
        for key in ("SOKURL_FAST_RESET_PROVIDER", "SOKURL_ISOLATED_GAME_ROOT"):
            os.environ.pop(key, None)
        scripts = package(ROOT / "rl/runs/event-bc-features-final-20261026/effective.yaml")
        current_path = initial_path
        live_actions, sampled_types, protected_types = Counter(), Counter(), Counter()
        continuations = 0
        monitor = TeacherChurnConfig()
        pressure_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 0x50524553]))
        for phase in range(2):
            remaining = games - len(report["training_games"])
            if not remaining:
                break
            lanes = 2 if phase == 0 else 1
            quota = games - 1 if lanes == 2 else remaining
            folder = out / f"phase-{phase}"
            folder.mkdir()
            prefix = list(report["training_games"])
            with native_view(cfg, folder, "student", args.seed + phase, lanes, scripts) as (_, original, backend):
                view = FactualHistoryView(original)
                model = FactualHistoryPPO.load(
                    current_path, env=view, device="cpu", force_reset=True,
                    n_steps=phase_rollouts[phase],
                )
                zero_state(model, lanes)
                torch.manual_seed(args.seed + phase)
                np.random.seed(args.seed + phase)
                model.set_logger(configure(str(folder / "scalars"), ["csv"]))
                response = ResponseCallback(
                    original, narrow_stun=True, apply_response_filter=args.narrow_stun_mask,
                    audit_folder=folder / "rollout-audit" if args.audit_rollout else None,
                )
                actions = DecisionCount(response)
                audit = AuditCallback(folder, limit=quota)
                history = ActualRecurrentHistory()
                callbacks = [history]
                if args.audit_rollout:
                    callbacks.append(NativeCreditAudit(folder / "rollout-audit", hit_credit_scale,
                                                       args.relocate_counter_credit, args.cut_actor_trace_on_hit))
                callbacks = CallbackList([*callbacks, response, actions, audit])
                report.update(status="TRAINING", phase=phase, runtime_identity=backend.identity)
                atomic_json(report_path, report)
                while len(audit.episodes) < quota:
                    if len(report["cycles"]) >= rollout_cap:
                        raise RuntimeError("Finite rollout cap reached")
                    started = time.perf_counter()
                    if pressure.coefficient:
                        batch = sample_pressure_churn(data, pressure, pressure_rng, initial.policy)
                    elif attack_index is None:
                        batch = (None if args.no_teacher_monitor else
                                 sample_teacher_churn(data, monitor, args.seed, model.num_timesteps))
                    else:
                        batch = attack_index.batch(churn_config, args.seed, sum(
                            row["full_rollout"] for row in report["cycles"]))
                    active_batch = batch is not None and (attack_index is not None or pressure.coefficient > 0)
                    if batch is not None and not active_batch:
                        batch.begin(model.policy)
                    policy_before = parameter_hash(model.policy)
                    updates_before = model._n_updates
                    learn_started = time.perf_counter()
                    if active_batch:
                        model.teacher_churn_batch = batch
                    try:
                        model.learn(model.n_steps * lanes, callback=callbacks, reset_num_timesteps=False)
                    finally:
                        if active_batch:
                            del model.teacher_churn_batch
                    learn_seconds = time.perf_counter() - learn_started
                    full = model.rollout_buffer.full
                    churn = None
                    pressure_report = None
                    if full:
                        if parameter_hash(model.policy) == policy_before:
                            raise RuntimeError("PPO failed to update")
                        if pressure.coefficient:
                            if active_batch:
                                pressure_report = model.teacher_churn_report
                                del model.teacher_churn_report
                            else:
                                pressure_report = dict(sampled=0, reason="no sustained damage window drawn")
                        elif attack_index is not None:
                            churn = model.teacher_churn_report
                            del model.teacher_churn_report
                            sampled_types.update(churn["teacher_types"])
                            protected_types.update(churn["protected_types"])
                        elif batch is not None:
                            churn = batch.audit(model.policy)
                            sampled_types.update(count_anchor_actions(batch, False))
                            protected_types.update(count_anchor_actions(batch, True))
                            churn.update(teacher_types=dict(count_anchor_actions(batch, False)),
                                         protected_types=dict(count_anchor_actions(batch, True)))
                        history.refresh(model)
                    elif parameter_hash(model.policy) != policy_before or model._n_updates != updates_before:
                        raise RuntimeError("Partial quota tail changed weights")
                    report["training_games"] = prefix + [dict(row, phase=phase) for row in audit.episodes]
                    if len(report["training_games"]) > games:
                        raise RuntimeError("Training game budget exceeded")
                    report["cycles"].append(dict(full_rollout=full, seconds=time.perf_counter()-started,
                        learn_seconds=learn_seconds, transitions=model.num_timesteps, updates=model._n_updates,
                        games=len(report["training_games"]), churn=churn, pressure_churn=pressure_report,
                        actor_mask=response.summaries[-1] if full else None))
                    model.logger.dump(model.num_timesteps)
                    model.save(folder / "latest.zip")
                    completed = len(report["training_games"])
                    for milestone in args.save_milestones:
                        if completed >= milestone and milestone not in report["milestones"]:
                            path = out / f"milestone-{milestone}.zip"
                            model.save(path)
                            report["milestones"][milestone] = dict(
                                games=completed, transitions=model.num_timesteps,
                                updates=model._n_updates, sha256=sha(path))
                    atomic_json(report_path, report)
                    print("PPO", len(report["training_games"]), len(report["cycles"]), flush=True)
                live_actions.update(actions.actions)
                continuations += actions.continuations
                current_path = folder / "final.zip"
                model = save_verified(model, current_path)
            if sha(dll) != dll_hash:
                raise RuntimeError("Private game DLL failed restoration")
        if len(report["training_games"]) != games:
            raise RuntimeError("Incomplete native game quota")
        final = save_verified(model, out / "final.zip")
        uncovered = {name: count for name, count in live_actions.items() if name not in protected_types}
        report["coverage"] = dict(
            actual_decisions=sum(live_actions.values()), forced_continuations=continuations,
            actual_actions=dict(live_actions), sampled_teacher_types=dict(sampled_types),
            protected_teacher_types=dict(protected_types), live_types_without_protected_anchor=uncovered,
            live_decisions_of_types_without_anchor=sum(uncovered.values()),
            actual_decisions_with_direct_teacher_monitor=0,
            note=("Pressure Churn uses unlabelled state windows; teacher action coverage is not measured"
                  if pressure.coefficient else "Type overlap is not a live state match; off-rollout recordings only"))
        report["status"] = "ANALYZING"
        atomic_json(report_path, report)
        report["fixed_validation"] = drift_summary(initial, final, data, heldout)
        if sha(CHECKPOINT) != BC_HASH or any(sha(ROOT / path) != digest for path, digest in pins.items()):
            raise RuntimeError("Protected BC or fixed source changed")
        report.update(status="PASS", final_sha256=sha(out / "final.zip"), finished=time.time())
    except BaseException as error:
        report.update(status="FAIL", error=repr(error), traceback=traceback.format_exc(), finished=time.time())
        raise
    finally:
        if dll is not None:
            report["dll_restored"] = sha(dll) == dll_hash
        atomic_json(report_path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--student-games", type=int, choices=(20, 100), default=DEFAULT_GAMES)
    parser.add_argument("--attack-churn-coef", type=float, default=0.,
                        help="Positive coefficient activates attack-stratified Churn in PPO Adam")
    parser.add_argument("--attack-churn-log-margin", type=float, default=0.,
                        help="Tolerated log probability mass drop on initially agreed attack sets")
    parser.add_argument("--narrow-stun-mask", action="store_true",
                        help="Historical comparison only: use post-response stun screening in the Actor loss")
    parser.add_argument("--pressure-churn-max-coef", type=float, default=0.,
                        help="Positive cap enables state-conditioned attack drift protection")
    parser.add_argument("--pressure-churn-margin", type=float, default=.03,
                        help="Tolerated increase in attack probability over the frozen initial BC")
    parser.add_argument("--gae-lambda-per-4f", type=float,
                        help="Fixed GAE decay over 4 native frames, converted to a per-frame decay")
    parser.add_argument("--audit-rollout", action="store_true",
                        help="Save complete GAE operands and recurrent states for each full rollout")
    parser.add_argument("--no-teacher-monitor", action="store_true",
                        help="Skip diagnostic-only teacher reference sampling")
    parser.add_argument("--save-milestones", type=int, nargs="+", default=(),
                        help="Save policy at the first completed rollout crossing each game count")
    parser.add_argument("--critic-full-return", action="store_true",
                        help="Use full available rewards plus rollout-tail bootstrap for Critic targets")
    parser.add_argument("--rollout-decisions", type=int, choices=(1024, 2048),
                        help="Long rollout in the two-lane phase; final quota phase uses the normal size")
    parser.add_argument("--relocate-hit-credit", action="store_true",
                        help="Move uniquely matched hit rewards to their original Actor decision")
    parser.add_argument("--relocate-counter-credit", action="store_true",
                        help="Also move confirmed counter damage to the still-active matched attack")
    parser.add_argument("--preserve-advantage-sign", action="store_true",
                        help="Scale Actor advantage by RMS without minibatch mean subtraction")
    parser.add_argument("--cut-actor-trace-on-hit", action="store_true",
                        help="Stop propagating subsequent Actor TD residuals across confirmed incoming hits")
    run(parser.parse_args())
