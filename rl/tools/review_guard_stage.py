"""Review a completed guard-PPO stage on fixed causal validation and paired games."""
import argparse,csv,math,os
from pathlib import Path
import time
import numpy as np
import torch
from train_hit_guard import Data,score,FEATURES,DATASET
from summarize_bc_ppo_diagnosis import paired_summary
from soku_rl.rl.recurrent_action63 import Action63RecurrentPPO
from soku_rl.rl.ppo import parameter_hash
from soku_rl.rl.settlement_labels import read_json,check_file,sha256
from soku_rl.rl.source_stream import atomic_json

ROOT=Path(__file__).resolve().parents[2]
REFERENCE=ROOT/'rl/runs/protected-checkpoints/cp_bc_hitguard_20261029_a5396922'


def completed_stage_kind(source):
    if (source['status']=='PASS_BOUNDED_REFERENCE_PPO' and source['teacher_bc'] is True
            and source.get('reference_retention')):return 'reference'
    if source['status']=='PASS_BOUNDED_GUARD_ANCHORED_PPO':return 'guard'
    if source['status']=='PASS_BOUNDED_BC_TO_PPO' and source['teacher_bc'] is False:return 'pure'
    raise ValueError('Completed explicitly identified PPO objective required')


def paired(before,after):
    rows=[]
    for phase,source in [('bc',before),('ppo',after)]:
        for game in source['games']:
            rows.append(dict(seed=game['seed'],seat=game['seat'],phase=phase,
                damage=game['reward_parts']['damage_dealt']))
    return paired_summary(rows,'damage')


def native_metric(data):
    games=data['games']
    return dict(games=len(games),damage=float(np.mean([g['reward_parts']['damage_dealt'] for g in games])),
        frames=float(np.mean([g['frame'] for g in games])),hits=sum(g['reward_parts']['hits'] for g in games),
        zero_damage=sum(g['reward_parts']['damage_dealt']==0 for g in games),
        wins=sum(g['outcome']==('p1_win' if g['seat']==0 else 'p2_win') for g in games))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run=args.run.resolve();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs') or not run.is_relative_to(ROOT/'rl/runs'):
        raise ValueError('Project-local source and fresh output required')
    source=read_json(run/'report.json')
    kind=completed_stage_kind(source);pure=kind=='pure'
    if kind=='reference':
        from soku_rl.rl.ppo_reference import validate_joint
        validate_joint(run,source['reference_retention'])
    out.mkdir(parents=True)
    for key in ('TEMP','TMP','MPLCONFIGDIR','TORCH_HOME','CUDA_CACHE_PATH'):
        folder=out/key;folder.mkdir();os.environ[key]=str(folder)
    proof=read_json(REFERENCE/'PROTECTION.json');check_file(REFERENCE/'model.zip',proof['sha256'])
    for name in ('config.json','report.json','identity.json'):
        check_file(REFERENCE/'provenance'/name,proof['files']['provenance/'+name]['sha256'])
    cfg=read_json(REFERENCE/'provenance/config.json')
    check_file(FEATURES/'report.json',cfg['feature_report_sha256']);check_file(DATASET,cfg['labels_dataset_sha256'])
    bc=read_json(REFERENCE/'provenance/report.json')
    if bc['best_checkpoint']!='epoch-001.zip':raise ValueError('Protected validation selection changed')
    cached=next(m['validation'] for m in bc['metrics'] if m['epoch']==1)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('Explicit CUDA required, no implicit fallback')
    model=Action63RecurrentPPO.load(run/'final.zip',device='cuda');initial=parameter_hash(model.policy)
    if initial!=source['cycles'][-1]['parameter_hash']:raise ValueError('Final model differs from stage receipt')
    atomic_json(out/'status.json',dict(status='FIXED74_VALIDATION',pid=os.getpid(),source_run=str(run)))
    started=time.perf_counter();data=Data();metric=score(model,data,data.validation)
    if initial!=parameter_hash(model.policy):raise RuntimeError('Frozen validation updated policy')
    before,after=read_json(run/'before.json'),read_json(run/'after.json')
    original=read_json(ROOT/'rl/runs/hit-guard-training3-20261028/ppo/before.json')
    records=list(csv.DictReader((run/'scalars/progress.csv').open()))
    health={}
    for key in ('train/approx_kl','train/clip_fraction','train/entropy_loss','train/value_loss','train/explained_variance'):
        values=[float(r[key]) for r in records if r.get(key)]
        if not values or not all(math.isfinite(v) for v in values):raise ValueError('Missing or nonfinite PPO metrics')
        health[key]=dict(mean=float(np.mean(values)),last=values[-1],min=min(values),max=max(values))
    result=dict(status='PASS_COMPLETED_STAGE_REVIEW',run=str(run),
        cumulative_games=source['cumulative_training_games'],protected_bc=proof['sha256'],
        training_objective={'pure':'pure_student_ppo','guard':'guard_anchored_student_ppo','reference':'recorded_reference_student_ppo'}[kind],
        fixed_bc=cached,fixed_ppo=metric,model_parameter_hash=initial,
        native=dict(protected_bc=native_metric(original),previous=native_metric(before),current=native_metric(after)),
        paired_previous=paired(before,after),paired_bc=paired(original,after),health=health,
        policy_updates=0,sealed_test_used=False,seconds=time.perf_counter()-started,
        caveats=['Cached BC metric is hash/data-contract validated, not newly measured.',
          'Sparse accepted-event labels measure retained choices, not all pressure/wait decisions.',
          'No complete native trajectory capture: opportunity creation and observation insufficiency remain hypotheses.',
          'Repeated16pairedgames/8worldseeds are not independent new validation samples.'],
        sources=dict(stage_report_sha256=sha256(run/'report.json'),final_checkpoint_sha256=sha256(run/'final.zip'),
            feature_report_sha256=sha256(FEATURES/'report.json'),labels_dataset_sha256=sha256(DATASET),tool_sha256=sha256(__file__)))
    if kind in ('pure','reference'):
        result['caveats'].append('Historical protected-BC native games used the old executor. Current before/after games are the primary paired control; historical guard-PPO campaigns also differ in auxiliary objective.')
    atomic_json(out/'report.json',result);atomic_json(out/'status.json',dict(status=result['status'],training=False))
    print({k:result[k] for k in ('status','cumulative_games','native','paired_previous','paired_bc','seconds')},flush=True)


if __name__=='__main__':main()
