"""Explicit ownership for co-located full-health, six-lane frozen evaluations."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import psutil

from runtime_storage import owner_alive
from soku_rl.rl.source_stream import atomic_json


def _read(path):
    return json.loads(path.read_bytes())


def _games():
    return (p for p in psutil.process_iter(['name'])
            if (p.info['name'] or '').lower() == 'th123.exe')


def _lease_path(game):
    return game.parent / 'frozen-cohort-lease.json'


@contextmanager
def _exclusive_lock(path):
    import msvcrt
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(f'Frozen evaluation resource already leased: {path}') from exc
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


@dataclass
class FrozenEvaluationCohort:
    game: Path
    output: Path
    manifest: Path
    digest: str
    jobs: dict
    bridge_sha: str

    @classmethod
    def from_options(cls, args, storage):
        game = getattr(args, 'frozen_cohort_scope', None)
        manifest = getattr(args, 'frozen_cohort_manifest', None)
        if game is None and manifest is None:
            return None
        if game is None or manifest is None:
            raise ValueError('Frozen cohort requires both its private game and its manifest')
        if not (args.frozen and args.initial_checkpoint and args.single_role in ('MarisaGod', 'MarisaPassive')
                and args.matches == args.lane_count == 6 and args.wins_required == 2 and args.round_limit == 7200
                and args.passive_profile == 'responsive_keepaway' and args.opponent_start_hp == 10000
                and not any((args.stop_at is not None, args.opponent_start_edge, getattr(args, 'corner_break_task', False),
                             args.opponent_start_spirit_cap, args.damage_goal_hp, args.fixed_weather,
                             args.full_mix_arm, args.passive_god_two_cycle, args.expanded_roster,
                             args.world_seed_override, args.oge_artifact))):
            raise ValueError('Frozen cohort requires six full-health frozen standard BO3s with a fixed checkpoint')
        run_root = (storage / 'runs').resolve()
        runtime_root = (storage / 'runtime-games').resolve()
        manifest = Path(manifest).resolve(strict=True)
        data = manifest.read_bytes()
        spec = json.loads(data)
        if spec.get('schema') != 'frozen_evaluation_cohort_v1' or not isinstance(spec.get('jobs'), list):
            raise ValueError('Invalid frozen evaluation cohort manifest')
        jobs = {}
        for job in spec['jobs']:
            output, runtime = Path(job['output']), Path(job['game'])
            if not (output.is_absolute() and runtime.is_absolute()):
                raise ValueError('Frozen cohort paths must be absolute')
            output, runtime = output.resolve(), runtime.resolve()
            if (output.parent != run_root or output in jobs or runtime.name.lower() != 'game'
                    or not any(runtime.parent != root and runtime.is_relative_to(root) for root in (run_root, runtime_root))):
                raise ValueError('Frozen cohort requires unique isolated outputs and private runtimes')
            jobs[output] = runtime
        output, game = Path(args.output).resolve(), Path(game).resolve()
        if jobs.get(output) != game:
            raise ValueError('Requested output and private game are not paired in the frozen cohort')
        return cls(game, output, manifest, hashlib.sha256(data).hexdigest(), jobs, args.bridge_sha.lower())

    def metadata(self):
        return dict(manifest=str(self.manifest), manifest_sha256=self.digest, game=str(self.game))

    def _check_peer(self, process):
        executable = process.exe()
        if not executable:
            raise RuntimeError(f'Cannot identify native game PID {process.pid}')
        exe = Path(executable).resolve()
        game = exe.parent
        if exe.name.lower() != 'th123.exe' or game == self.game or game not in self.jobs.values():
            raise RuntimeError(f'Native game path is occupied or outside this frozen cohort: {exe}')
        lease = _read(_lease_path(game))
        marker = _read(game / 'private-runtime-owner.json')
        owner = marker['owner']
        if not (lease['manifest_sha256'] == self.digest and Path(lease['game']).resolve() == game
                and self.jobs.get(Path(lease['output']).resolve()) == game and marker['schema'] == 'private_game_archives_v1'
                and Path(marker['game']).resolve() == game and marker['bridge_sha256'].lower() == self.bridge_sha
                and not marker['owner_completed'] and owner == lease['owner'] and owner['pid'] == process.ppid()
                and owner_alive(owner)):
            raise RuntimeError(f'Native game PID {process.pid} lacks a live matching cohort owner: {game}')

    @contextmanager
    def claim(self):
        # Windows releases both byte locks even after an abnormal worker exit.
        output_lock = self.output.parent / '.frozen-cohort-locks' / (self.output.name + '.lock')
        with _exclusive_lock(output_lock), _exclusive_lock(self.game.parent / 'frozen-cohort.lock'):
            for p in _games():
                try:
                    self._check_peer(p)
                except psutil.NoSuchProcess:
                    continue
                except (OSError, ValueError, KeyError, RuntimeError):
                    if p.is_running():
                        raise
            marker = self.game / 'private-runtime-owner.json'
            if marker.exists() and owner_alive(_read(marker)['owner']):
                raise RuntimeError(f'This private game already has a live owner: {self.game}')
            owner = psutil.Process(os.getpid())
            atomic_json(_lease_path(self.game), dict(**self.metadata(), output=str(self.output),
                        owner=dict(pid=owner.pid, created=owner.create_time())))
            yield

    def native_closed(self):
        target = self.game / 'th123.exe'
        for process in _games():
            try:
                exe = process.exe()
            except psutil.NoSuchProcess:
                continue
            except psutil.AccessDenied:
                return False
            if not exe or Path(exe).resolve() == target:
                return False
        return True
