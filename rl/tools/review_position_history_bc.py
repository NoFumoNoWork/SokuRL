"""Review the completed history-BC gate and run exactly five frozen games.

The selected initial adapter is provably the original policy for every valid
history: its final history Linear is zero and every base tensor is identical.
Only this proven case uses the existing native 1481 evaluator. Learned 1511
adapters must use a separate live history interface, never zero-filled history.
"""
from pathlib import Path
from collections import Counter
import argparse,json,os,time,traceback
import numpy as np
import torch
import psutil
from omegaconf import OmegaConf
from event_bc import private_game,package
from finetune_event_choice import native_view,terminal_row
from soku_rl.rl.position_history_bc import load_actor
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_stream import atomic_json
from game_runtime.identity import fingerprints

ROOT=Path(__file__).resolve().parents[2]
TRAIN=ROOT/'rl/runs/position-history-bc-20261102/train'
SOURCE=ROOT/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922/model.zip'
SOURCE_HASH='a5396922bac9b19e9ecd6111ae8d016b0573e035875c03029df74c22d4b0abd0'

def run(out):
    out=out.resolve()
    if not out.is_relative_to(ROOT/'rl/runs') or out.exists():raise ValueError('Fresh project-local output required')
    if any((p.info['name'] or '').lower()=='th123.exe' for p in psutil.process_iter(['name'])):raise RuntimeError('Existing game ownership must be resolved')
    out.mkdir()
    for key in ('TEMP','TMP','TORCH_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH'):
        path=out/key;path.mkdir();os.environ[key]=str(path)
    torch.set_num_threads(1)
    report=dict(status='VERIFYING_BC',started=time.time(),pid=os.getpid(),games=[],training_games=0,sealed_test_used=False)
    dll=None;dll_hash=None
    try:
        bc=json.loads((TRAIN/'report.json').read_text())
        if bc['status']!='PASS_POSITION_HISTORY_BC':raise RuntimeError('BC has not passed')
        pins=json.loads((TRAIN/'identity.json').read_text())['files']
        if any(sha256(ROOT/f)!=h for f,h in pins.items()):raise RuntimeError('BC fixed source changed')
        if sha256(SOURCE)!=SOURCE_HASH:raise RuntimeError('Protected source changed')
        selected=TRAIN/bc['best_checkpoint'];actor,payload=load_actor(selected)
        model=Action63RecurrentPPO.load(SOURCE,device='cpu')
        identical=all(torch.equal(v,model.policy.state_dict()[k]) for k,v in actor.base.state_dict().items())
        last=actor.history_encoder.network[-1]
        zero=not torch.count_nonzero(last.weight).item() and not torch.count_nonzero(last.bias).item()
        if not identical or not zero:raise RuntimeError('Learned history policy requires exact live-history deployment; source substitution forbidden')
        final,_=load_actor(TRAIN/'final.pt')
        frozen=all(torch.equal(v,final.base.state_dict()[k]) for k,v in model.policy.state_dict().items())
        if not frozen:raise RuntimeError('History-only stage changed original policy')
        metrics=[]
        for m in bc['metrics']:
            metrics.append(dict(epoch=m['epoch'],games=m['games'],macro_nll=m['macro_nll'],
                validation=m['validation']['branches']['groups'],validation_accuracy=m['validation']['branches']['accuracy'],
                train_probe=m['train_probe']['branches']['groups'],
                nll_gap=m['validation']['branches']['nll']-m['train_probe']['branches']['nll']))
        report.update(status='EVALUATING_FIVE',bc_status=bc['status'],bc_updates=bc['updates'],bc_games=bc['games_completed'],
            selected_checkpoint=str(selected),selected_sha256=sha256(selected),source_sha256=SOURCE_HASH,
            exact_equivalence=dict(base_all_tensors_identical=identical,history_final_linear_zero=zero,all_original_blocks_frozen=frozen),
            execution='Original native evaluator for mathematically identical selected initial policy; NOT deployment of learned1511 final',
            offline_metrics=metrics,new_node=False,ppo100_authorized_condition_met=False,
            gate_reason='Best is unchanged initialization, so new BC improvement cannot be inferred from game sampling noise',
            identity=fingerprints())
        atomic_json(out/'report.json',report)
        cfg=OmegaConf.to_container(OmegaConf.load(ROOT/'rl/runs/residual-gate-20261101/C50-gate50/environment.yaml'),resolve=True)
        cfg['output']=str(out);cfg['num_envs']=1
        cfg['runtime'].update(game_directory=str(out/'game'),command=[str(ROOT/'.venv/python.exe'),'-B',str(ROOT/'rl/tools/rollout_worker.py')],fresh_reset=True)
        OmegaConf.save(OmegaConf.create(cfg),out/'environment.yaml')
        private_game(ROOT/'rl/runs/post-reboot-startup-20261101/game',out/'game')
        dll=out/'game/modules/SokuRLBridge/SokuRLBridge.dll';dll_hash=sha256(dll)
        os.environ.update(SOKURL_GAME_DIR=str(out/'game'),SOKURL_ANIMATION_PLAYERS_ONLY='1',SOKURL_COMPACT_OBSERVATION='0',SOKURL_COMBAT_PROVENANCE_V10='1')
        os.environ.pop('SOKURL_FAST_RESET_PROVIDER',None);os.environ.pop('SOKURL_ISOLATED_GAME_ROOT',None)
        scripts=package(ROOT/'rl/runs/event-bc-features-final-20261026/effective.yaml')
        pairs=[(2026102801+i//2*1009,i%2) for i in range(5)]
        before={k:v.clone() for k,v in model.policy.state_dict().items()}
        with native_view(cfg,out,'frozen-five',pairs[0][0],1,scripts) as(raw,view,_):
            raw.auto_reset=False;model.policy.set_training_mode(False)
            for seed,seat in pairs:
                raw.player=seat;raw.rng=np.random.default_rng(seed^0x51A7);view.seed(seed)
                obs=view.reset();state=None;starts=np.ones(1,bool);choices=Counter();started=time.perf_counter()
                for _ in range(cfg['episode']['max_frames']):
                    actions,state=model.predict(obs,state=state,episode_start=starts,deterministic=True)
                    choices[int(actions[0])]+=1
                    obs,_,dones,infos=view.step(actions);starts=dones
                    if sum(choices.values())%128==0:
                        atomic_json(out/'live.json',dict(completed=len(report['games']),seed=seed,seat=seat,frame=int(infos[0]['frame'])))
                    if dones[0]:
                        report['games'].append(dict(terminal_row(infos[0]),seed=seed,seat=seat,actions=dict(choices),seconds=time.perf_counter()-started))
                        atomic_json(out/'report.json',report);break
                else:raise RuntimeError('Game exceeded existing explicit horizon')
        if any(not torch.equal(v,model.policy.state_dict()[k]) for k,v in before.items()):raise RuntimeError('Frozen evaluation changed policy')
        if sha256(dll)!=dll_hash or sha256(SOURCE)!=SOURCE_HASH:raise RuntimeError('Deployment or protected model restoration failed')
        rows=report['games']
        report.update(status='PASS_BC_REVIEW_FIVE',finished=time.time(),private_dll_restored=True,protected_source_unchanged=True,
            mean_damage=float(np.mean([g['reward_parts']['damage_dealt'] for g in rows])),
            mean_damage_taken=float(np.mean([g['reward_parts']['damage_taken'] for g in rows])),
            wins=sum(g['outcome']==f"p{g['seat']+1}_win" for g in rows))
        (out/'summary.txt').write_text(
            f"Completed history BC: {bc['games_completed']} recordings, {bc['updates']} updates; stopped after two validation checks.\n"
            f"Best checkpoint: {selected.name}, exactly original BC2100; no improved BC model selected.\n"
            f"Five deterministic full games: damage {report['mean_damage']:.3f}, taken {report['mean_damage_taken']:.3f}, wins {report['wins']}/5.\n"
            "No new node or PPO100: same-policy sampling variation cannot demonstrate a new history-model improvement.\n"
            "History-only warmup stopped before joint Actor stage; this is near-no-change, not evidence of overfitting or failure of position history itself.\n",
            encoding='utf-8')
    except BaseException as error:
        report.update(status='FAIL',error=repr(error),traceback=traceback.format_exc(),finished=time.time())
        raise
    finally:
        if dll is not None:report['private_dll_restored']=sha256(dll)==dll_hash
        atomic_json(out/'report.json',report)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
