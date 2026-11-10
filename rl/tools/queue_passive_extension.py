"""Wait for verified4700 completion, then preserve Adam through1200 more games."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import psutil
from omegaconf import OmegaConf

from soku_rl.env import hisouten_env
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.settlement_labels import check_file,sha256
from soku_rl.rl.passive_opponents import PassiveOpponent
from sokurl_platform.weather_log import logged_weather_batch
from train_passive_curriculum import FixedStarts
from train_style_ppo import parent_reward,BRIDGE
from continue_pure4200 import train
import train_pure4200


ROOT=Path(__file__).resolve().parents[2]


def extension_stages():
    count=4700
    plan=[]
    for cycle in range(1,4):
        for kind,games in (('passive',300),('god',100)):
            count+=games
            plan.append(dict(name=f'extension-{cycle}-{kind}{games}',kind=kind,games=games,target=count))
    return plan


def validate_completed_parent(value):
    if (value.get('status')!='PASS_TRAINING' or not value.get('dll_restored')
            or value.get('cumulative_completed')!=4700 or value.get('cumulative_budget')!=4700
            or value.get('parent_games',0)+len(value.get('additional_games',()))!=4700
            or not value.get('final_sha256') or not value.get('cycles')):
        raise ValueError('Completed, restored, exact4700 parent required')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent-controller',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=202611201)
    args=p.parse_args()
    controller=args.parent_controller.resolve(strict=True)
    base=controller.parent
    out=args.output.resolve()
    if (out.exists() or not out.is_relative_to(base)
            or not out.is_relative_to(Path('P:/SokuRL/runs').resolve())):
        p.error('Fresh extension directory inside the existing P controller run required')
    first=json.loads(controller.read_text())
    if first.get('final_target')!=4700 or first.get('status') not in ('TRAINING','PASS_TRAINING'):
        raise RuntimeError('Only the authorized4700 controller may be followed')
    owner=None
    if first['status']=='TRAINING':
        owner=psutil.Process(first['child_pid'])
        if ('train_passive_curriculum' not in owner.cmdline()
                or str(base).lower() not in ' '.join(owner.cmdline()).lower()):
            raise RuntimeError('Live parent identity mismatch')
        owner_identity=dict(pid=owner.pid,created=owner.create_time())
    else:
        owner_identity=None
    out.mkdir(parents=True)
    master=base/'extended-controller-status.json'
    if master.exists():
        raise RuntimeError('Extension master already exists; duplicate launch rejected')
    plan=extension_stages()
    script_hash=sha256(__file__)
    state=dict(status='WAITING_PARENT',pid=os.getpid(),created=psutil.Process().create_time(),
        parent_controller=str(controller),parent_owner=owner_identity,stages=plan,
        approved_additional=1200,start_games=4700,final_target=5900,seed=args.seed,
        source_sha256=script_hash)
    atomic_json(out/'plan.json',state)

    def publish(status,active,target,**extra):
        value=dict(status=status,active=str(active),target=target,final_target=5900,
            extension_pid=os.getpid(),extension_run=str(out),**extra)
        atomic_json(master,value)
        atomic_json(out/'queue-status.json',value)

    current=None
    try:
        deadline=time.monotonic()+12*3600
        while True:
            current=json.loads(controller.read_text())
            active=Path(current['active']).resolve()
            if not active.is_relative_to(base):raise RuntimeError('Parent active path escaped its run')
            if current['status']=='PASS_TRAINING':break
            if current['status']!='TRAINING':
                raise RuntimeError('Parent stopped or failed: '+current['status'])
            if owner is None or not owner.is_running() or owner.create_time()!=owner_identity['created']:
                raise RuntimeError('Parent exited without completed receipt')
            if time.monotonic()>deadline:raise RuntimeError('Finite12hour parent wait exceeded')
            publish('WAITING_PARENT',active,current['target'],child_pid=owner.pid,
                waiting_for=4700,parent_status=current['status'])
            time.sleep(15)
        if owner is not None:
            exit_deadline=time.monotonic()+180
            while owner.is_running() and owner.create_time()==owner_identity['created']:
                if time.monotonic()>exit_deadline:raise RuntimeError('Completed parent has not exited')
                time.sleep(2)
        parent=Path(current['active']).resolve()
        source=json.loads((parent/'report.json').read_text())
        validate_completed_parent(source)
        check_file(parent/'final.zip',source['final_sha256'])
        binding=source['reward_binding']
        reward_source=Path(binding['source'])
        check_file(reward_source,binding['sha256'])
        reward,verified_binding=parent_reward(reward_source.parent)
        if verified_binding!=binding:raise RuntimeError('Inherited reward binding mismatch')
        cfg=OmegaConf.load(parent/'environment.yaml')
        if cfg.runtime.fixed_weather is not None or not cfg.runtime.fresh_reset:
            raise RuntimeError('Natural weather/fresh-reset contract changed')
        for process in psutil.process_iter(['name']):
            if (process.info['name'] or '').lower()=='th123.exe':
                try:
                    if Path(process.exe()).resolve().is_relative_to(base):
                        raise RuntimeError('Parent-owned game remains after completion')
                except (psutil.NoSuchProcess,psutil.AccessDenied):
                    pass
        hisouten_env.CombatReward=reward
        os.environ['SOKURL_WEATHER_HP_AUDIT']='1'
        state.update(status='PARENT_VERIFIED',parent_final=str(parent),parent_sha256=source['final_sha256'],
            reward_binding=binding,source_process_exited=True)
        atomic_json(out/'plan.json',state)
        for index,stage in enumerate(plan):
            source=json.loads((parent/'report.json').read_text())
            if source['status']!='PASS_TRAINING' or not source['dll_restored']:
                raise RuntimeError('Prior stage incomplete/restoration unverified')
            check_file(parent/'final.zip',source['final_sha256'])
            for path,digest in json.loads((parent/'identity.json').read_text())['files'].items():
                check_file(ROOT/path,digest)
            check_file(__file__,script_hash)
            folder=out/stage['name'];folder.mkdir()
            report=dict(status='PREPARING',pid=os.getpid(),started=time.time(),parent=str(parent),
                parent_games=source['cumulative_completed'],cumulative_completed=source['cumulative_completed'],
                cumulative_budget=stage['target'],additional_games=[],cycles=[],reward_binding=binding,
                opponent_kind=stage['kind'],lanes=4,bc_updates=0,churn=0,
                opponent_assignment='four shared-policy Marisa lanes, alternating learner seats',
                weather='original natural weather')
            atomic_json(folder/'report.json',report)
            publish('TRAINING',folder,stage['target'],child_pid=os.getpid())
            kind=stage['kind']
            class Starts(FixedStarts):
                def __init__(self,raw,rows,seed,probability):super().__init__(raw,kind)
            train_pure4200.HardStarts=Starts
            source.update(hard_pool=[],hard_probability=0)
            os.environ['SOKURL_WEATHER_LOG_ROOT']=str(folder/'weather-records')
            if kind=='passive':
                package=PassiveOpponent('evasive_keepaway').policy.package
                for name,data in package.files.items():
                    target=folder/'opponent-source'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
            options=SimpleNamespace(seed=args.seed+index,total_games=stage['target'],summary_games=10,
                fast_runtime=True,weather_seed=None,fresh_reset=True,bridge=BRIDGE)
            check_file(BRIDGE,json.loads((reward_source.parent/'launch-plan.json').read_text())['bridge_sha256'])
            try:
                with fast_runtime() as counters:
                    train(options,folder,parent,source,report)
                    report['fast_runtime']=counters
                if len(report['additional_games'])!=stage['games']:
                    raise RuntimeError('Exact extension stage budget mismatch')
                expected=('passive:evasive_keepaway' if kind=='passive' else 'original-source-opponent')
                if any(row['context']['opponent']!=expected for row in report['additional_games']):
                    raise RuntimeError('Extension opponent contract changed')
            except BaseException:
                report.update(status='BLOCKED',error=traceback.format_exc(),finished=time.time());raise
            finally:atomic_json(folder/'report.json',report)
            parent=folder
        state.update(status='PASS_TRAINING',finished=time.time(),final_checkpoint=str(parent/'final.zip'))
        atomic_json(out/'plan.json',state)
        publish('PASS_TRAINING',parent,5900,finished=time.time())
    except BaseException:
        state.update(status='BLOCKED',finished=time.time(),error=traceback.format_exc())
        atomic_json(out/'plan.json',state)
        active=Path(current['active']) if current else base
        # Queue failure must not overwrite a healthy parent's state or stop it.
        atomic_json(out/'queue-status.json',dict(status='BLOCKED',error=state['error'],active=str(active)))
        raise


if __name__=='__main__':main()
