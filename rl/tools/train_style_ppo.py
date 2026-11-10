"""Six tactical Marisa opponents, exactly100 completed learner games per style."""
import argparse
import ast
from collections import Counter
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import time
import traceback
from types import SimpleNamespace

import numpy as np
import psutil
from omegaconf import OmegaConf

from soku_rl.env import hisouten_env
from soku_rl.env.reward import CombatReward
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.settlement_labels import check_file, sha256
from soku_rl.rl.style_training import StyleStarts, style_counts, active_indices
from soku_rl.rl.source_training import tree_equal
from sokurl_platform.weather_log import logged_weather_batch
import continue_pure4200
import train_action63
import train_pure4200


ROOT = Path(__file__).resolve().parents[2]
BRIDGE = Path('P:/SokuRL/runs/fresh-reset-new-roles-20261108/build/Release/SokuRLBridge.dll')


def build_engine(out):
    # Freeze the reviewed continuation loop with only explicit scheduling changes.
    source = inspect.getsource(continue_pure4200.train)
    changes = {
        'lanes=4 if remaining>=4 else 1;quota=remaining-3 if lanes==4 else remaining':
            'lanes=len(active_indices(report));quota=remaining',
        'while len(audit.episodes)<quota:':
            'while len(audit.episodes)<quota and not audit.lane_quota_reached:',
    }
    for before, after in changes.items():
        if source.count(before) != 1:
            raise RuntimeError('Reviewed training-loop anchor changed: '+before)
        source = source.replace(before, after)
    path = out/'training-engine.py'
    path.write_text(source, encoding='utf-8')
    scope = dict(continue_pure4200.__dict__, active_indices=active_indices)
    exec(compile(source, str(path), 'exec'), scope)
    return scope['train'], dict(source=sha256(continue_pure4200.__file__), generated=sha256(path), changes=changes)


def parent_reward(parent):
    # Load ONLY the existing, already-used reward class; do not execute its driver.
    path = parent/'train.py'
    source = path.read_text(encoding='utf-8')
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name=='NativeWeatherHPReward']
    if len(nodes) != 1:
        raise RuntimeError('Expected exact inherited weather-aware HP reward')
    node = nodes[0]
    scope = dict(CombatReward=CombatReward)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    return scope['NativeWeatherHPReward'], dict(source=str(path),sha256=sha256(path),
        class_source_sha256=hashlib.sha256(ast.get_source_segment(source,node).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=202611099)
    args = parser.parse_args()
    out, parent = args.output.resolve(), args.parent.resolve()
    if out.exists() or not out.is_relative_to(Path('P:/SokuRL/runs').resolve()):
        parser.error('A fresh P:/SokuRL/runs output directory is required')
    state = json.loads((parent/'report.json').read_text())
    if state['status'] != 'PASS_TRAINING' or not state['dll_restored'] or state['cumulative_completed'] != 3500:
        raise RuntimeError('Completed and restored PPO3500 required')
    if psutil.pid_exists(state['pid']):
        process = psutil.Process(state['pid'])
        if str(parent).lower() in ' '.join(process.cmdline()).lower():
            raise RuntimeError('Completed parent process has not exited')
    check_file(parent/'final.zip',state['final_sha256'])
    identity = json.loads((parent/'identity.json').read_text())
    for path, digest in identity['files'].items(): check_file(ROOT/path,digest)
    cfg = OmegaConf.load(parent/'environment.yaml')
    if not cfg.runtime.fresh_reset or cfg.runtime.fixed_weather is not None:
        raise RuntimeError('Preserve natural weather and existing fresh reset')
    if psutil.virtual_memory().available < 6*2**30:
        raise RuntimeError('Less than6GiB free memory before six-game startup')
    out.mkdir(parents=True)
    report = dict(status='PREPARING',pid=os.getpid(),started=time.time(),parent=str(parent),
        parent_games=3500,cumulative_budget=4100,cumulative_completed=3500,
        additional_games=[],cycles=[],lanes=6,per_style_games=100,
        opponent_assignment='one style per lane: five handwritten styles and original GodAI, all Marisa',
        weather='original natural weather',bc_updates=0,churn=0,
        lane_retirement='stop on first per-style quota, save/reload, retain only unfinished styles',
        note='No other-character curriculum in this run; user supersedes prior1800-game plan')
    atomic_json(out/'report.json',report)
    reward, binding = parent_reward(parent)
    report['reward_binding'] = binding
    engine, engine_identity = build_engine(out)
    report['engine_identity'] = engine_identity
    base_audit = train_action63.AuditCallback

    class LaneQuotaAudit(base_audit):
        def __init__(self, folder, limit=None):
            super().__init__(folder,limit)
            self.before = style_counts(report['additional_games'])
            self.lane_quota_reached = False

        def _on_step(self):
            result = super()._on_step()
            count = self.before + style_counts(self.episodes)
            if any(n > 100 for n in count.values()):
                raise RuntimeError('A style exceeded100 complete games')
            self.lane_quota_reached = any(count[i] >= 100 for i in self.indices)
            return result and not self.lane_quota_reached

        def _on_training_start(self):
            self.indices = tuple(active_indices(report))
            return super()._on_training_start()

    class Starts(StyleStarts):
        def __init__(self, raw, rows, seed, probability):
            scripts = raw.opponents[0].policy.package
            super().__init__(raw,scripts,indices=active_indices(report),
                completed=style_counts(report['additional_games']))
            report['lane_styles'] = self.snapshot()
            report['active_lanes'] = len(self.indices)
            atomic_json(out/'report.json',report)

    try:
        protected = Path('P:/SokuRL/models/PPO3500_261109/model.zip')
        protected.parent.mkdir(parents=True,exist_ok=True)
        if not protected.exists(): shutil.copyfile(parent/'final.zip',protected)
        check_file(protected,state['final_sha256'])
        report['protected_parent'] = str(protected)
        # Original four-lane settings remain intact; only parallel rollout width grows.
        model = FactualHistoryPPO.load(parent/'final.zip',device='cpu')
        report['ppo_settings'] = {k:getattr(model,k) for k in ('n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef','max_grad_norm')}
        report['optimizer_lrs'] = [group['lr'] for group in model.policy.optimizer.param_groups]
        del model
        state.update(hard_pool=[],hard_probability=0)
        hisouten_env.CombatReward = reward
        train_pure4200.HardStarts = Starts
        train_action63.AuditCallback = LaneQuotaAudit
        os.environ['SOKURL_WEATHER_HP_AUDIT']='1'
        os.environ['SOKURL_WEATHER_LOG_ROOT']=str(out/'weather-records')
        extra = [Path(__file__),ROOT/'rl/src/soku_rl/rl/style_training.py',ROOT/'rl/src/soku_rl/rl/style_opponents.py']
        extra += list((ROOT/'rl/config/opponents/styles').glob('*'))
        report['style_sources'] = {str(p.relative_to(ROOT)):sha256(p) for p in extra if p.is_file()}
        for path in extra:
            if path.is_file():
                target=out/'code'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        config = SimpleNamespace(seed=args.seed,total_games=4100,summary_games=10,fast_runtime=True,
            weather_seed=None,fresh_reset=True,bridge=BRIDGE)
        launch = json.loads((parent/'launch-plan.json').read_text())
        check_file(BRIDGE,launch['bridge_sha256'])
        report['bridge_sha256']=launch['bridge_sha256']
        atomic_json(out/'report.json',report)
        with fast_runtime() as counters:
            engine(config,out,parent,state,report)
            report['fast_runtime']=counters
        counts=style_counts(report['additional_games'])
        if dict(counts) != {i:100 for i in range(6)}:
            raise RuntimeError('Final six style quotas are not exactly100 each')
        report['completed_style_games'] = dict(counts)
        check_file(parent/'final.zip',state['final_sha256'])
        for path,digest in report['style_sources'].items():check_file(ROOT/path,digest)
        report['status']='PASS_TRAINING'
    except BaseException:
        report.update(status='BLOCKED',error=traceback.format_exc(),finished=time.time())
        raise
    finally:
        atomic_json(out/'report.json',report)


if __name__=='__main__': main()
