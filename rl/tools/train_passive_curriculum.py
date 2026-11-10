"""PPO3500: up to three exact300-passive/100-God cycles, four shared-policy lanes."""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json
import os
import time
import traceback

import numpy as np
import psutil
from omegaconf import OmegaConf

from soku_rl.env import hisouten_env
from soku_rl.env.match import PlayerSetup
from soku_rl.rl.cross_teaching import OriginalGodPolicy
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.passive_opponents import PassiveOpponent
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.settlement_labels import check_file,sha256
from soku_rl.rl.style_training import StyleSchedule
from sokurl_platform.weather_log import logged_weather_batch
from train_style_ppo import parent_reward,BRIDGE
from continue_pure4200 import train
import train_pure4200


ROOT=Path(__file__).resolve().parents[2]


def stages(cycles):
    if type(cycles) is not int or not 1<=cycles<=3:
        raise ValueError('Approved budget is one to three400-game cycles')
    count=3500
    result=[]
    for cycle in range(1,cycles+1):
        for kind,games in (('passive',300),('god',100)):
            count+=games
            result.append(dict(name=f'cycle-{cycle}-{kind}{games}',kind=kind,games=games,target=count))
    return result


class FixedStarts:
    def __init__(self,raw,kind):
        if kind not in ('passive','god'):
            raise ValueError('Explicit passive or original God stage required')
        self.raw=raw
        self.original=raw._reset_slots
        self.counts=Counter()
        self.rounds=Counter()
        scripts=raw.opponents[0].policy.package
        opponent=(PassiveOpponent('evasive_keepaway') if kind=='passive'
                  else OriginalGodPolicy(scripts,'01_marisa_main.ai'))
        raw.opponents=[opponent];raw.probabilities=np.array([1.])
        raw.setups=[PlayerSetup(1,0,0)]
        raw.curriculum=StyleSchedule(raw)
        raw._reset_slots=self.reset

    def reset(self,seeds):
        for slot,seed in seeds.items():
            self.raw.player=(slot+self.rounds[slot])%2
            self.original({slot:seed})
            self.rounds[slot]+=1
            name=self.raw.opponents[0].name
            self.raw.episode_context[slot].update(style_lane=slot,style_profile=name,
                style_round=self.rounds[slot],seat_rule='alternate each match within lane')
            self.counts[name]+=1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cycles',type=int,choices=(1,2,3),default=3)
    p.add_argument('--seed',type=int,default=202611101)
    args=p.parse_args()
    initial=args.parent.resolve();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(Path('P:/SokuRL/runs').resolve()):
        p.error('Fresh P:/SokuRL/runs output required')
    source=json.loads((initial/'report.json').read_text())
    if source['status']!='PASS_TRAINING' or source['cumulative_completed']!=3500 or not source['dll_restored']:
        raise RuntimeError('Completed verified3500 stage required, not the stopped3871 continuation')
    if psutil.pid_exists(source['pid']):
        other=psutil.Process(source['pid'])
        if str(initial).lower() in ' '.join(other.cmdline()).lower():
            raise RuntimeError('Initial3500 owner has not exited')
    expected=source['final_sha256'];check_file(initial/'final.zip',expected)
    cfg=OmegaConf.load(initial/'environment.yaml')
    if cfg.runtime.fixed_weather is not None or not cfg.runtime.fresh_reset:
        raise RuntimeError('Original natural weather and fresh-reset contract required')
    plan=stages(args.cycles)
    out.mkdir(parents=True)
    atomic_json(out/'plan.json',dict(parent=str(initial),parent_sha256=expected,stages=plan,
        lanes=4,maximum_additional=400*args.cycles,passive_profile=PassiveOpponent('evasive_keepaway').identity(),
        weather='original natural weather',reward='unchanged netHP plus terminal',bc=0,churn=0))
    reward,binding=parent_reward(initial)
    hisouten_env.CombatReward=reward
    os.environ['SOKURL_WEATHER_HP_AUDIT']='1'
    parent=initial
    stage=None
    try:
        for index,stage in enumerate(plan):
            state=json.loads((parent/'report.json').read_text())
            if state['status']!='PASS_TRAINING' or not state['dll_restored']:
                raise RuntimeError('Prior stage did not complete and restore')
            check_file(parent/'final.zip',state['final_sha256'])
            for file,digest in json.loads((parent/'identity.json').read_text())['files'].items():
                check_file(ROOT/file,digest)
            folder=out/stage['name'];folder.mkdir()
            report=dict(status='PREPARING',pid=os.getpid(),started=time.time(),parent=str(parent),
                parent_games=state['cumulative_completed'],cumulative_completed=state['cumulative_completed'],
                cumulative_budget=stage['target'],additional_games=[],cycles=[],reward_binding=binding,
                opponent_kind=stage['kind'],opponent_assignment='all four Marisa matchups; alternating learner seats',
                weather='original natural weather',lanes=4,bc_updates=0,churn=0)
            atomic_json(folder/'report.json',report)
            atomic_json(out/'controller-status.json',dict(status='TRAINING',active=str(folder),
                child_pid=os.getpid(),target=stage['target'],final_target=plan[-1]['target']))
            kind=stage['kind']
            class Starts(FixedStarts):
                def __init__(self,raw,rows,seed,probability): super().__init__(raw,kind)
            train_pure4200.HardStarts=Starts
            state.update(hard_pool=[],hard_probability=0)
            os.environ['SOKURL_WEATHER_LOG_ROOT']=str(folder/'weather-records')
            extra={str(Path(__file__).relative_to(ROOT)):sha256(__file__)}
            if kind=='passive':
                package=PassiveOpponent('evasive_keepaway').policy.package
                for name,data in package.files.items():
                    target=folder/'opponent-source'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
            options=SimpleNamespace(seed=args.seed+index,total_games=stage['target'],summary_games=10,
                fast_runtime=True,weather_seed=None,fresh_reset=True,bridge=BRIDGE)
            check_file(BRIDGE,json.loads((initial/'launch-plan.json').read_text())['bridge_sha256'])
            try:
                with fast_runtime() as counts:
                    train(options,folder,parent,state,report)
                    report['fast_runtime']=counts
                if len(report['additional_games'])!=stage['games']:
                    raise RuntimeError('Exact stage game count mismatch')
                expected_name=('passive:evasive_keepaway' if kind=='passive' else 'original-source-opponent')
                if any(row['context']['opponent']!=expected_name for row in report['additional_games']):
                    raise RuntimeError('Wrong opponent executed a stage')
                for path,digest in extra.items():check_file(ROOT/path,digest)
            except BaseException:
                report.update(status='BLOCKED',error=traceback.format_exc(),finished=time.time())
                raise
            finally:atomic_json(folder/'report.json',report)
            check_file(initial/'final.zip',expected)
            parent=folder
        atomic_json(out/'controller-status.json',dict(status='PASS_TRAINING',active=str(parent),
            target=plan[-1]['target'],final_target=plan[-1]['target'],finished=time.time()))
    except BaseException:
        atomic_json(out/'controller-status.json',dict(status='BLOCKED',active=str(out/stage['name']) if stage else str(initial),
            error=traceback.format_exc(),finished=time.time()))
        raise


if __name__=='__main__':main()
