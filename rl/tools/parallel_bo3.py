"""BO3 samplers. One learner owns all policy and optimizer state."""
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import dataclass

import numpy as np
import psutil
from stable_baselines3.common.vec_env import VecEnvWrapper


def decision_plan(workers, completed, replies, admit):
    """Allocate the global restart budget once, in live lane order."""
    done, reset = set(), []
    for worker, (ended, candidates) in zip(workers, replies, strict=True):
        if (list(ended) != [s for s in worker.slots if s in ended]
                or list(candidates) != [s for s in ended if s in candidates]):
            raise ValueError("Invalid sampler terminal or reset slots")
        done.update(ended)
        reset.extend(candidates)
    if not reset:
        return done, set()
    active = sum(len(w.slots) for w in workers)
    count = admit(completed + len(done), active - len(done), len(reset))
    if type(count) is not int or not 0 <= count <= len(reset):
        raise ValueError("Invalid restart budget")
    return done, set(reset[:count])


class _Shutdown(Exception):
    """The learner cancelled an in-flight decision."""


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
        os.environ["SOKURL_SPLIT_SEAT_READERS"] = "1" if getattr(args, "split_seat_readers", False) else "0"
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


def serve(pipe, view, gates, launch_lock, profile=False):
    from soku_rl.rl.bo3_training_env import retire_view
    raw = view.venv.venv
    world = raw.world

    def coordinate(ended, candidates):
        if op == "advance" and not ended:
            return 0
        reply = (ended, candidates)
        if profile and op == "step":
            reply += (started, time.perf_counter())
        pipe.send(("decision", reply))
        return _receive(pipe, "continue")

    raw.coordinate_decision = coordinate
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
        elif op in ("step", "advance"):
            started = time.perf_counter()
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
    """Let each shard finish its decision before coordinating restarts."""

    def __init__(self, view, gates, args, report, phase, game, control):
        super().__init__(view)
        self.raw = view.venv.venv
        self.gates = gates
        self.passive = {}
        self.control = control
        self.workers = []
        self.pending = False
        self.profile = getattr(args, 'profile_sampling', False)
        self.samples = []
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
        return self._results()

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
        replies = [_receive(w.pipe, "decision") for w in self.workers]
        if self.profile:
            self.samples.append([r[2:] for r in replies])
            replies = [r[:2] for r in replies]
        ended, allowed = decision_plan(self.workers, len(self.raw.world.games),
                                       replies, self.control.admit)
        for w, (_, candidates) in zip(self.workers, replies, strict=True):
            w.pipe.send(("continue", len(allowed.intersection(candidates))))
        self.pending = False
        return self._results(settlement=(ended, allowed))

    def _results(self, *, settlement=None):
        return self.merge([_receive(w.pipe, "result", 360) for w in self.workers], settlement)

    def merge(self, packets, settlement):
        world = self.raw.world
        reset = settlement is None
        if not reset:
            ended, allowed = settlement
            frames = self.venv.venv.frames
        if [s for w in self.workers for s in w.slots] != self.raw.slots:
            raise RuntimeError("Sampler lane order diverged")
        for w, (result, sites, games, resets, retire) in zip(self.workers, packets, strict=True):
            expected_resets = set(w.slots) if reset else allowed.intersection(w.slots)
            if (len(result[0]) != len(w.slots) or set(sites) != set(w.slots).intersection(self.gates)
                    or len(resets) != len(expected_resets)
                    or {row["slot"] for row in resets} != expected_resets):
                raise RuntimeError("Sampler result does not match live slots")
            if reset:
                if games or retire:
                    raise RuntimeError("Unexpected settlement on sampler reset")
                continue
            if any(len(column) != len(w.slots) for column in result[1:]):
                raise RuntimeError("Sampler decision columns differ in length")
            done = {s for s, d in zip(w.slots, result[2], strict=True) if d}
            if (done != ended.intersection(w.slots) or set(retire) != done - expected_resets
                    or len(games) != len(done) or {g["lane_id"] for g in games} != done):
                raise RuntimeError("Unexpected sampler game settlement")
            for terminal, info in zip(result[2], result[3], strict=True):
                duration = info["decision_native_frames"]
                if (not isinstance(duration, (int, np.integer)) or isinstance(duration, bool)
                        or not 1 <= duration <= frames or (not terminal and duration != frames)
                        or len(info["decision_frame_infos"]) != duration
                        or len(info["decision_frame_rewards"]) != duration):
                    raise RuntimeError("Invalid sampler decision duration or frame data")
        results = [packet[0] for packet in packets]
        obs = np.concatenate([r[0] for r in results])
        if not reset:
            infos = [info for r in results for info in r[3]]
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
