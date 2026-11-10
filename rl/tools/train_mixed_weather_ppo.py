"""Continue the verified PPO1000 policy for 500 mixed-weather games."""
import argparse
from pathlib import Path
import time
import traceback

import numpy as np
import psutil

from continue_pure4200 import train
from finetune_event_choice import native_view
from runtime_storage import native_output_allowed
from sokurl_platform.bridge_shared import WEATHER_CLEAR, WEATHER_TYPHOON
from soku_rl.rl.factual_history_ppo import FactualHistoryView
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import check_file, read_json
from soku_rl.rl.source_stream import atomic_json

PPO1000_SHA = '6ffed251f6a728e98a74681aab822173aeb799b60ffd18e91d33db474b2f9cc6'


def verify_weather_runtime(model, cfg, out, seed, scripts):
    folder = out/'weather-smoke'
    folder.mkdir()
    slots = list(range(4))
    with native_view(cfg, folder, 'weather', seed, 4, scripts) as (raw, base, backend):
        view = FactualHistoryView(base)
        view.seed(seed)
        obs = view.reset()
        initial = backend.request('status', slots)
        history = [[initial[i]['weather']] for i in slots]
        starts = np.ones(4, dtype=bool)
        memory = None
        for step in range(1, 721):
            actions, memory = model.predict(obs, state=memory, episode_start=starts, deterministic=True)
            obs, _, starts, _ = view.step(actions)
            if starts.any():
                raise RuntimeError('Smoke reached an episode end before the weather gate')
            if step % 15:
                continue
            current = backend.request('status', slots)
            for i in slots:
                weather = current[i]['weather']
                if weather != history[i][-1]:
                    history[i].append(weather)
            if all(WEATHER_TYPHOON in h and len(h) >= 3 for h in history) and any(
                    current[i]['weather'] == WEATHER_TYPHOON for i in slots):
                break
        else:
            raise RuntimeError(f'Weather switch gate did not exercise both directions: {history}')
        view.seed(seed + 1)
        view.reset()
        reset = backend.request('status', slots)
        if any(reset[i]['pid'] != initial[i]['pid'] or not reset[i]['fresh_reset'] or
               reset[i]['frame'] != 0 or reset[i]['weather'] != WEATHER_CLEAR or
               reset[i]['segment'] == initial[i]['segment'] for i in slots):
            raise RuntimeError('Same-PID Clear frame-zero reset failed')
    result = dict(status='PASS', history=history, initial=initial, before_reset=current,
                  after_reset=reset, updates=0, policy_hash=parameter_hash(model.policy))
    atomic_json(folder/'report.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protected', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261107)
    parser.add_argument('--weather-seed', type=int, default=20261109)
    args = parser.parse_args()
    out = args.output.resolve()
    if not native_output_allowed(out) or out.exists():
        raise ValueError('Fresh P:/SokuRL/runs output required')
    if any((p.info['name'] or '').lower() == 'th123.exe' for p in psutil.process_iter(['name'])):
        raise RuntimeError('Another native task owns game processes')
    source = read_json(args.source/'report.json')
    receipt = read_json(args.protected/'receipt.json')
    if receipt['cumulative_games'] != 1000 or receipt['sha256'] != PPO1000_SHA:
        raise ValueError('Expected the verified PPO1000 checkpoint')
    check_file(args.protected/'final.zip', PPO1000_SHA)
    check_file(Path(receipt['original']), PPO1000_SHA)
    check_file(args.protected/'environment.yaml', receipt['config_sha256'])
    if source['cumulative_completed'] != 1000 or source['status'] != 'STOPPED_AT_USER_CAP':
        raise ValueError('Source PPO did not stop at 1000')
    earlier = Path(source['parent'])
    check_file(earlier/'final.zip', source['parent_final_sha256'])
    source['hard_pool'] = read_json(earlier/'report.json')['hard_pool']
    args.total_games = 1500
    args.summary_games = 10
    args.fast_runtime = True
    out.mkdir()
    report = dict(status='PREPARING', pid=psutil.Process().pid, started=time.time(),
                  parent=str(args.protected), parent_games=1000, requested_additional=500,
                  cumulative_budget=1500, cumulative_completed=1000, additional_games=[], cycles=[],
                  weather=dict(interval_frames=240, typhoon_probability=0.5, seed=args.weather_seed))
    atomic_json(out/'report.json', report)
    try:
        with fast_runtime() as counters:
            train(args, out, args.protected, source, report)
            report['fast_runtime'] = counters
        check_file(args.protected/'final.zip', PPO1000_SHA)
        check_file(Path(receipt['original']), PPO1000_SHA)
    except BaseException:
        report.update(status='BLOCKED', error=traceback.format_exc(), finished=time.time())
        raise
    finally:
        atomic_json(out/'report.json', report)


if __name__ == '__main__':
    main()
