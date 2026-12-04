"""Synchronous BO3 samplers. One learner owns all policy and optimizer state."""
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import dataclass

import numpy as np
import psutil
from stable_baselines3.common.vec_env import VecEnvWrapper


def frame_plan(slots, completed, replies, admit):
    """Reproduce the serial restart order when several games end together."""
    done = [s for ended, _ in replies for s in ended]
    reset = [s for _, candidates in replies for s in candidates]
    if (len(set(done)) != len(done) or not set(done) <= set(slots)
            or len(set(reset)) != len(reset) or not set(reset) <= set(done)):
        raise ValueError("Invalid sampler terminal or reset slots")
    if not reset:
        return bool(done), set()
    count = admit(completed + len(done), len(slots) - len(done), len(reset))
    return True, set(sorted(reset, key=slots.index)[:count])


class _Shutdown(Exception):
    """The learner cancelled an in-flight frame."""


def _receive(pipe, expected, timeout=180):
    if not pipe.poll(timeout):
        raise TimeoutError(f"Sampler timed out waiting for {expected}")
    kind, data = pipe.recv()
    if kind == "close" and expected == "continue":
        raise _Shutdown
    if kind == "error":
        raise RuntimeError(data)
    if kind != expected:
        raise RuntimeError(f"Expected {expected}, got {kind}")
    return data


def _worker(pipe, slots, args, report, phase, game, launch_lock):
    try:
        import train_target_card_bo3 as trainer
        from dataclasses import replace
        os.environ["SOKURL_GAME_DIR"] = str(game)
        trainer.configure_game(str(game))
        trainer.torch.set_num_threads(1)
        cfg = trainer.OmegaConf.to_container(trainer.OmegaConf.load(trainer.DEFAULT_ENV), resolve=True)
        episode = replace(trainer.EpisodeConfig.from_dict(cfg["episode"]),
                          max_frames=report["safety_frames"], combat_reward=None)
        interface = trainer.LearningInterface(episode, replace(
            trainer.LearningConfig(**cfg["wrappers"]), health_potential_scale=0.))
        with trainer.fast_runtime():
            trainer.stage(None, args, report, phase, episode, interface, trainer.package(trainer.DEFAULT_ENV),
                          game, None, sampler=(pipe, slots, launch_lock))
        pipe.send(("closed", None))
    except BaseException:
        try:
            pipe.send(("error", traceback.format_exc()))
        except OSError:
            pass
        raise
    finally:
        pipe.close()


def learner_info(info):
    """Send the fields consumed by PPO, decision audits and pressure attribution."""
    keys = ("episode", "episode_id", "learner_seat", "terminal_observation", "TimeLimit.truncated",
            "decision_native_frames", "decision_frame_rewards", "decision_action", "actor_source",
            "forced_input_continuation", "target_cast_attempt")
    frames = ("frame", "episode_id", "segment", "bo3_reward", "bo3",
              "native_combat_events", "target_cast_penalty")
    return {**{k: info[k] for k in keys if k in info},
            "decision_frame_infos": [{k: f[k] for k in frames if k in f}
                                     for f in info["decision_frame_infos"]]}


def serve(pipe, view, gates, launch_lock):
    from soku_rl.rl.bo3_training_env import retire_view
    raw = view.venv.venv
    world = raw.world

    def coordinate(ended, candidates):
        pipe.send(("frame", (ended, candidates)))
        return _receive(pipe, "continue")

    raw.coordinate_frame = coordinate
    # Launch and reset may both write the same private SkipIntro preset.
    reset_slots = world.reset_slots

    def serial_reset(slots):
        with launch_lock:
            reset_slots(slots)

    world.reset_slots = serial_reset
    pipe.send(("ready", raw.slots))
    while True:
        op, data = pipe.recv()
        if op == "close":
            return
        if op == "retire":
            retire_view(view)
            pipe.send(("retired", None))
            continue
        before = len(world.games)
        if op == "reset":
            result = (view.reset(), None, None, None)
        elif op == "step":
            try:
                obs, rewards, dones, infos = view.step(data)
            except _Shutdown:
                return
            result = obs, rewards, dones, [learner_info(i) for i in infos]
        else:
            raise ValueError(f"Unknown command {op}")
        sites = {s: (gates[s].frame, gates[s].site, world.passive_controls_observation(s))
                 for s in raw.slots if s in gates}
        pipe.send(("result", (result, sites, world.games[before:], world.resets, raw.retire)))
        world.resets.clear()


@dataclass
class Shard:
    slots: list
    process: object
    pipe: object


class ParallelBO3(VecEnvWrapper):
    """Coordinate one frame barrier per native step and return decisions in lane order."""

    def __init__(self, view, gates, args, report, phase, game, control):
        super().__init__(view)
        self.raw = view.venv.venv
        self.gates = gates
        self.passive = {}
        self.control = control
        self.workers = []
        self.pending = False
        ctx = mp.get_context("spawn")
        self.launch_lock = ctx.Lock()
        groups = np.array_split(self.raw.slots, min(args.sampler_workers, self.num_envs))
        try:
            for group in groups:
                slots = group.tolist()
                parent, child = ctx.Pipe()
                process = ctx.Process(target=_worker, args=(
                    child, slots, args, report, phase, game, self.launch_lock))
                process.start()
                child.close()
                self.workers.append(Shard(slots, process, parent))
            for w in self.workers:
                if _receive(w.pipe, "ready") != w.slots:
                    raise RuntimeError("Sampler started with incorrect lanes")
        except BaseException:
            self.close()
            raise

    def reset(self):
        for w in self.workers:
            w.pipe.send(("reset", None))
        return self._results(reset=True)

    def step_async(self, actions):
        if self.pending or np.shape(actions) != (self.num_envs,):
            raise ValueError("Expected one fresh action per live lane")
        self.pending = True
        offset = 0
        for w in self.workers:
            w.pipe.send(("step", actions[offset:offset + len(w.slots)]))
            offset += len(w.slots)

    def step_wait(self):
        if not self.pending:
            raise RuntimeError("step_async required")
        for duration in range(1, self.venv.venv.frames + 1):
            replies = [_receive(w.pipe, "frame") for w in self.workers]
            ended, allowed = frame_plan(self.raw.slots, len(self.raw.world.games),
                                        replies, self.control.admit)
            for w, (_, candidates) in zip(self.workers, replies, strict=True):
                w.pipe.send(("continue", (ended, len(allowed.intersection(candidates)))))
            if ended:
                break
        self.pending = False
        return self._results(duration=duration)

    def _results(self, reset=False, duration=None):
        world = self.raw.world
        packets = [_receive(w.pipe, "result", 360) for w in self.workers]
        for w, (result, sites, games, resets, retire) in zip(self.workers, packets, strict=True):
            if (len(result[0]) != len(w.slots) or not set(retire) <= set(w.slots)
                    or set(sites) != set(w.slots).intersection(self.gates)
                    or any(row["slot"] not in w.slots for row in resets)):
                raise RuntimeError("Sampler result does not match live slots")
            if not reset:
                done = [s for s, d in zip(w.slots, result[2], strict=True) if d]
                if [g["lane_id"] for g in games] != done or not set(retire) <= set(done):
                    raise RuntimeError("Unexpected sampler game settlement")
        results = [packet[0] for packet in packets]
        obs = np.concatenate([r[0] for r in results])
        if not reset:
            infos = [info for r in results for info in r[3]]
            if len(infos) != self.num_envs or any(info["decision_native_frames"] != duration for info in infos):
                raise RuntimeError("Sampler decision durations diverged")
            rewards, dones = (np.concatenate([r[i] for r in results]) for i in (1, 2))
        for result, sites, games, resets, retire in packets:
            for s, (frame, site, passive) in sites.items():
                self.gates[s].frame, self.gates[s].site = frame, site
                self.passive[s] = passive
            for row in games:
                row["index"] = len(world.games) + 1
                world.games.append(row)
                world.counts[row["lane_id"]] += 1
            world.resets.extend(resets)
            self.raw.retire.update(retire)
        return obs if reset else (obs, rewards, dones, infos)

    def retire(self, history, observations, dones):
        retired = self.raw.retire
        keep = [i for i, s in enumerate(self.raw.slots) if s not in retired]
        for w in list(self.workers):
            if not retired.intersection(w.slots):
                continue
            w.slots = [s for s in w.slots if s not in retired]
            if not w.slots:
                self.workers.remove(w)
                self._shutdown([w])
            else:
                w.pipe.send(("retire", None))
                _receive(w.pipe, "retired")
        if not keep:
            return None
        self.raw.slots = [self.raw.slots[i] for i in keep]
        retired.clear()
        self.num_envs = self.raw.num_envs = len(keep)
        self.reset_infos = [self.reset_infos[i] for i in keep]
        self._seeds = [None] * len(keep)
        self._options = [{} for _ in keep]
        history.histories = [history.histories[i] for i in keep]
        return np.asarray(observations)[keep].copy(), np.asarray(dones)[keep].copy()

    @staticmethod
    def _shutdown(workers):
        original = sys.exc_info()[1]
        errors = []
        for w in workers:
            try:
                w.pipe.send(("close", None))
            except OSError as error:
                errors.append(repr(error))
        deadline = time.monotonic() + 150
        for w in workers:
            try:
                while w.pipe.poll(max(0, deadline - time.monotonic())):
                    kind, data = w.pipe.recv()
                    if kind == "closed":
                        break
                    if kind == "error":
                        raise RuntimeError(data)
                else:
                    raise TimeoutError(f"Sampler {w.process.pid} shutdown timed out")
            except Exception as error:
                errors.append(repr(error))
            finally:
                w.pipe.close()
                w.process.join(15)
            if w.process.is_alive():
                from sokurl_platform.sokurl import shutdown_owned
                owner = psutil.Process(w.process.pid)
                games = [p for p in owner.children() if p.name().lower() == "th123.exe"]
                w.process.terminate()
                w.process.join(10)
                for game in games:
                    shutdown_owned(game, 5)
            if w.process.exitcode != 0:
                errors.append(f"Sampler {w.process.pid} exited with {w.process.exitcode}")
        if errors:
            message = f"Sampler shutdown failed: {errors}"
            if original is None:
                raise RuntimeError(message)
            original.add_note(message)

    def close(self):
        workers, self.workers = self.workers, []
        self._shutdown(workers)
