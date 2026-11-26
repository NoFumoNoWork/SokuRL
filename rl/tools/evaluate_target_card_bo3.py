"""Frozen target-card BO3s against original God Marisa."""

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import psutil
import torch
from omegaconf import OmegaConf

from bo3_native_smoke import reopen_private_game
from event_bc import package, private_game
from game_runtime.startup import configure_game
from train_bo3_cards import DEFAULT_ENV
from soku_rl.env.hisouten_env import EpisodeConfig
from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
from soku_rl.rl.bo3_training_env import BO3Vec, BO3World, native_batch, retire_lanes
from soku_rl.rl.card_hand_residual import (HAND_START, FrozenAction63WithTargetCards,
                                           FrozenAction63WithSharedTargetCards,
                                           RecurrentTargetCardResidual, SharedTargetCardResidual,
                                           confirmed_card_history)
from soku_rl.rl.card_use_accounting import CardUseAccounting
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.event_dataset import sha256
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO, FactualHistoryView
from soku_rl.rl.factual65_policy import FORWARD_BUFFER_VERSION
from soku_rl.rl.factual_no_attention import NoAttentionPPO
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.target_card_view import PREPARE_CHOICES, REJECTIONS, TargetCardView
from train_target_card_bc import SHARED_ARCHITECTURE


ROOT = Path(__file__).resolve().parents[2]
LANES = (("MarisaGod", 0), ("MarisaGod", 1), ("MarisaGod", 0), ("MarisaGod", 1))
QUOTA = 5


def read(path):
    return json.loads(path.read_bytes())


def publish_name(games, base, head, output, *, bbbc=False, bc_report=None):
    total = sum(row["reward_parts"]["damage_dealt"] for row in games)
    average = total / len(games)
    rounded = ((total + 50 * len(games)) // (100 * len(games))) * 100
    name = 'bBBC' if bbbc else f"aBC{rounded:d}"
    folder = Path("P:/SokuRL/models") / name
    manifest = dict(name=name, architecture=SHARED_ARCHITECTURE if bbbc else 'target_card_aBC',
                    base_sha256=sha256(base), head_sha256=sha256(head),
                    average_damage=average, matches=len(games), evaluation=str((output / "report.json").resolve()))
    if bbbc:
        manifest.update(input_executor=FORWARD_BUFFER_VERSION, actor_lstms=1, critic_lstms=1,
                        training_report=str(bc_report.resolve()), training_report_sha256=sha256(bc_report))
    if not folder.exists():
        staging = folder.with_name(f".{name}-{os.getpid()}.pending")
        staging.mkdir()
        for src, filename in ((base, "base.zip"), (head, "card-head.pt")):
            shutil.copyfile(src, staging / filename)
        atomic_json(staging / "manifest.json", manifest)
        if sha256(staging / "base.zip") != manifest["base_sha256"] or sha256(staging / "card-head.pt") != manifest["head_sha256"]:
            raise RuntimeError("Named model copy did not match weights")
        staging.rename(folder)
    if read(folder / "manifest.json") != manifest:
        raise RuntimeError(f"Existing named model differs: {folder}")
    return manifest


def run(args):
    out = args.output.resolve()
    if not out.is_relative_to(Path("P:/SokuRL/runs").resolve()) or out.exists() != args.resume:
        raise ValueError("Use a new isolated output, or --resume the existing evaluation")
    if any((p.info["name"] or "").lower() == "th123.exe" for p in psutil.process_iter(["name"])):
        raise RuntimeError("Existing native game resources are occupied")
    trained = read(args.aBC_report)
    bbbc = trained.get('architecture') == SHARED_ARCHITECTURE
    lanes = LANES + (("MarisaGod", 0), ("MarisaGod", 1)) if bbbc else LANES
    quota = 1 if bbbc else QUOTA
    if bbbc and (trained.get('input_executor') != FORWARD_BUFFER_VERSION or trained.get('pilot')):
        raise ValueError('Require final bBBC with the pending 236 executor')
    base = Path(trained['base']) if bbbc else next(Path(p) for p in trained['inputs'] if p.endswith('initial.zip'))
    head_path = Path(trained["selected"]["checkpoint"]["path"])
    if (trained["status"] != "COMPLETE" or sha256(base) != trained["inputs"][str(base)]
            or sha256(head_path) != trained["selected"]["checkpoint"]["sha256"]
            or sha256(args.bridge) != args.bridge_sha):
        raise ValueError("Expected verified frozen base, card head and Bridge")
    inputs = dict(bc=sha256(args.aBC_report), base=sha256(base), head=sha256(head_path),
                  bridge=args.bridge_sha, env=sha256(DEFAULT_ENV), seed=args.seed)
    path = out / "report.json"
    if bbbc:
        inputs.update(input_executor=FORWARD_BUFFER_VERSION, lanes=len(lanes), round_limit=7200,
                      executor_sha256=sha256(ROOT / 'rl/src/soku_rl/rl/factual65_policy.py'),
                      evaluator_sha256=sha256(Path(__file__)))
    report = dict(status="PREPARING", inputs=inputs, quota=quota, games=[], optimizer_updates=0)
    if args.resume:
        previous = read(path)
        if previous["inputs"] != inputs or previous["status"] != "FAILED" or not previous["native_closed"]:
            raise ValueError("Resume requires the same inputs and closed previous attempt")
        report["games"] = previous["games"]
        report["failures"] = previous.get("failures", []) + [previous["error"]]
    else:
        out.mkdir()
    counts = Counter(row["lane_id"] for row in report["games"])
    for slot, n in counts.items():
        assert slot in range(len(lanes)) and n <= quota
        assert sorted(g["context"]["match_ordinal"] for g in report["games"] if g["lane_id"] == slot) == list(range(n))
    slots = [slot for slot in range(len(lanes)) if counts[slot] < quota]
    atomic_json(path, report)
    game = out / "game"
    os.environ.update(SOKURL_GAME_DIR=str(game), SOKURL_TRAINING_BO3="1", SOKURL_FRESH_RESET="1",
                      SOKURL_HUMAN_MATCH="0", SOKURL_IDLE_WAIT="1", SOKURL_MUTE_AUDIO="1",
                      SOKURL_NATIVE_INPUT_COUNTERS="1", SOKURL_ANIMATION_PLAYERS_ONLY="1",
                      SOKURL_COMBAT_EVENTS="1", SOKURL_COMBAT_PROVENANCE_V10="1", SOKURL_WEATHER_HP_AUDIT="1")
    for key in ("SOKURL_FAST_RESET_PROVIDER", "SOKURL_FIXED_WEATHER", "SOKURL_ISOLATED_GAME_ROOT"):
        os.environ.pop(key, None)
    cfg = OmegaConf.to_container(OmegaConf.load(DEFAULT_ENV), resolve=True)
    episode = replace(EpisodeConfig.from_dict(cfg["episode"]), max_frames=50000, combat_reward=None)
    interface = LearningInterface(episode, replace(LearningConfig(**cfg["wrappers"]), health_potential_scale=0.))
    scripts = package(DEFAULT_ENV)
    torch.set_num_threads(1)
    batch = None
    try:
        if slots:
            if args.resume:
                reopen_private_game(game, out)
            else:
                private_game(ROOT / "rl/runs/post-reboot-startup-20261101/game", game, bridge=args.bridge)
            configure_game(str(game))
            model = (FactualHistoryPPO if bbbc else NoAttentionPPO).load(base, device='cpu').policy
            head = (SharedTargetCardResidual() if bbbc else RecurrentTargetCardResidual(model)).eval()
            head.load_state_dict(torch.load(head_path, map_location="cpu", weights_only=True)["head"])
            policy = (FrozenAction63WithSharedTargetCards if bbbc else FrozenAction63WithTargetCards)(model, head)
            books, pressed = {}, {}
            audits = {slot: Counter() for slot in slots}
            match_rng = {}

            def account(slot, native, timestep, step):
                frame = int(native.frameId)
                seat = lanes[slot][1]
                if frame == 0:
                    books[slot] = CardUseAccounting(seat, int(native.segmentId))
                    pressed[slot] = (False, False)
                    match_rng[slot] = np.random.default_rng(np.random.SeedSequence([args.seed, slot, world.counts[slot], 167]))
                else:
                    keys = (native.p1 if seat == 0 else native.p2).input
                    now = bool(keys.changeCard), bool(keys.spellcard)
                    for name, before, after in zip(("E", "F"), pressed[slot], now, strict=True):
                        audits[slot][f"native_{name}_edges"] += int(not before and after)
                    pressed[slot] = now
                details = timestep.diagnostics
                events = details.get('native_combat_events')
                books[slot].observe(frame, details["shared_native_context"][0].players,
                                    events, complete='native_combat_events' in details)
                if bbbc:
                    for event in events or ():
                        if (event['kind'] != 'ACTION_TRANSITION' or event.get('attacker_seat') != seat
                                or not event.get('accepted') or event.get('lineage') != 'DIRECT'):
                            continue
                        command = event.get('command_combination_before') or 0
                        if event['action_after'] == 560 and command & 2:
                            audits[slot]['native_236B'] += 1
                        if event['action_after'] == 520 and command & 512:
                            audits[slot]['native_623B'] += 1
                if step.terminated:
                    world.card_counts[slot] = books[slot].summary()

            batch = native_batch(7200 if bbbc else None, lanes=lanes,
                                 allow_terminal_double_ko=True, frame_hook=account)
            batch.fresh_reset, batch.cards_disabled, batch.fixed_weather = True, False, None
            batch.configure_observation(episode.backend_observation())
            world = BO3World(batch, episode, interface, {"MarisaGod": OriginalGodPolicy(scripts, "01_marisa_main.ai")},
                             args.seed, quota, lanes=lanes, paired_seeds=bbbc)
            world.games = report["games"]
            world.counts = [counts[slot] for slot in range(len(lanes))]
            raw = BO3Vec(world, slots=slots)
            commands = TargetCardView(raw, interface, scripts, cast_penalties=dict.fromkeys(REJECTIONS, 0.),
                                      forward_buffer_guard=bbbc)
            view = FactualHistoryView(commands)
            initial_state = tuple(torch.zeros(model.lstm_hidden_state_shape) for _ in range(2))
            states = {slot: initial_state if bbbc else (initial_state, None) for slot in slots}
            report.update(status="RUNNING", resets=world.resets)
            with fast_runtime(), torch.inference_mode():
                obs = view.reset()
                starts = np.ones(len(slots), dtype=bool)
                for decision in range(1000000):
                    active = raw.slots.copy()
                    before = len(world.games)
                    actions = []
                    for i, slot in enumerate(active):
                        frame = int(obs[i, 8 + 2 * FIGHTER_WIDTH])
                        book = books[slot]
                        if book.frame != frame or not book.available[lanes[slot][1]]:
                            raise RuntimeError(f"Card history incomplete at slot {slot}/{frame}")
                        history = confirmed_card_history(book.records, seat=lanes[slot][1], frames=[frame])
                        dist, states[slot] = policy.get_distribution(torch.from_numpy(obs[i:i+1]), states[slot],
                                                                    torch.tensor([float(starts[i])]), torch.from_numpy(history))
                        probs = dist.distribution.probs[0].numpy().astype(np.float64)
                        action = int(match_rng[slot].choice(len(probs), p=probs / probs.sum()))
                        actions.append(action)
                        prep = action % PREPARE_CHOICES
                        audits[slot]["decisions"] += 1
                        if prep:
                            card = int(obs[i, HAND_START + 2 * (prep - 1)])
                            audits[slot][f"prepare_slot_{prep}"] += 1
                            audits[slot][f"prepare_card_{card}"] += 1
                    obs, _, starts, infos = view.step(np.asarray(actions))
                    for slot, info in zip(active, infos, strict=True):
                        attempt = info["target_cast_attempt"]
                        if attempt is not None:
                            audits[slot]["cast_requests"] += 1
                            audits[slot]["cast_" + (attempt["rejection"] or "submitted")] += 1
                    for row in world.games[before:]:
                        slot = row["lane_id"]
                        row["target_card_audit"] = dict(audits[slot])
                        audits[slot].clear()
                    if len(world.games) != before or decision % 256 == 0:
                        report["frames"] = {slot: world.episodes[slot].frame for slot in active}
                        atomic_json(path, report)
                    if raw.retire:
                        keep = [i for i, slot in enumerate(active) if slot not in raw.retire]
                        commands.preparations = [commands.preparations[i] for i in keep]
                        commands.episode_costs = commands.episode_costs[keep]
                        result = retire_lanes(view, SimpleNamespace(histories=[None] * len(active)), model, obs, starts)
                        if result is None:
                            break
                        obs, starts = result
            batch.close()
        dll = game / "modules/SokuRLBridge/SokuRLBridge.dll"
        if (Counter(row["lane_id"] for row in report["games"]) != Counter(dict.fromkeys(range(len(lanes)), quota))
                or any(row["source_truncated"] or row["student_card_uses"] is None for row in report["games"])
                or not dll.exists() or sha256(dll) != inputs["bridge"]
                or sha256(base) != inputs["base"] or sha256(head_path) != inputs["head"]
                or (batch is not None and batch.processes)):
            raise RuntimeError("Full-match, card evidence, cleanup or input verification failed")
        report["named_model"] = publish_name(report["games"], base, head_path, out,
                                             bbbc=bbbc, bc_report=args.aBC_report)
        report["status"] = "COMPLETE"
    except BaseException as exc:
        report.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if batch is not None:
            batch.close()
        report["native_closed"] = batch is None or not batch.processes
        atomic_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aBC_report", "bridge", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--bridge-sha", required=True)
    parser.add_argument("--seed", type=int, default=2026111757)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
