"""Aggregate frozen danger/ID interventions and plot per-token CLS attention."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from analyze_pressure_retention import contexts, groups, summary
from audit_danger_attention import ENEMY_ID
from soku_rl.policy.action63 import ACTIONS


def weighted(rows, field, count='samples'):
    return sum(np.asarray(r[field])*r[count] for r in rows)/sum(r[count] for r in rows)


def main(args):
    root=args.root
    output=root/'analysis'
    output.mkdir(exist_ok=True)
    raw=json.loads((root/'offline40/report.json').read_text())
    assert raw['status']=='PASS_FROZEN_CAUSAL_DIAGNOSTICS'
    rows=raw['records']
    result=dict(checkpoint=raw['checkpoint'],checkpoint_sha256=raw['checkpoint_sha256'],
                games=len(rows),all_decisions=sum(r['samples'] for r in rows),groups={},
                attention_reconstruction_max_error=raw['maximum_attention_output_error'])
    for group in sorted(set(k for r in rows for k in r['attention'])):
        ar=[r['attention'][group] for r in rows if group in r['attention']]
        result['groups'][group]=dict(samples=sum(r['samples'] for r in ar),interventions={})
        for variant in rows[0]['interventions']:
            vr=[r['interventions'][variant][group] for r in rows if group in r['interventions'][variant]]
            result['groups'][group]['interventions'][variant]={k:float(weighted(vr,k)) for k in ('top1_change','mean_kl','mean_tv')}
    ar=[r['attention']['autonomous'] for r in rows]
    attention=weighted(ar,'mean_cls_to_token')
    result['attention']=dict(mean_cls_to_token=attention.tolist(),
        mean_normalized_entropy=weighted(ar,'mean_normalized_entropy').tolist(),
        danger_group_mass=attention[:,:,3:].sum(-1).tolist(),
        most_attended_token=attention.argmax(-1).tolist())

    # Natural stratification: same opponent ID, different geometric situations.
    # Other covariates still differ; this rejects a pure ID lookup description,
    # without claiming a causal distance intervention or optimality.
    bins=defaultdict(lambda:defaultdict(list))
    for folder in sorted(set(r['source'] for r in rows)):
        for game,terminal,data,_ in contexts(Path(folder)):
            obs=data['obs'];g=groups(obs)
            p=np.load(root/'offline40'/f'{Path(folder).parent.name}-{game}.npz')['base']
            for distance in ('near','far'):
                for ident in np.unique(obs[g[distance],ENEMY_ID].astype(int)):
                    m=g[distance] & (obs[:,ENEMY_ID]==ident)
                    bins[(Path(folder).parent.name,int(ident))][distance].append(p[m])
    result['same_id_geometry']=[]
    for (opponent,ident),parts in bins.items():
        if not all(k in parts for k in ('near','far')):continue
        near,far=(np.concatenate(parts[k]) for k in ('near','far'))
        if min(len(near),len(far))<100:continue
        a,b=near.mean(0),far.mean(0)
        result['same_id_geometry'].append(dict(opponent=opponent,enemy_action_id=ident,
            near_samples=len(near),far_samples=len(far),mean_policy_tv=float(abs(a-b).sum()/2),
            near_top=ACTIONS[int(a.argmax())],far_top=ACTIONS[int(b.argmax())],
            near_top_probability=float(a.max()),far_top_probability=float(b.max())))
    result['same_id_geometry'].sort(key=lambda x:-x['mean_policy_tv'])
    content=json.loads((root/'content8/report.json').read_text())
    assert content['status']=='PASS_FROZEN_ATTENTION_CONTENT'
    cr=content['records']
    result['attention_content8']={k:weighted(cr,k).tolist() for k in ('attention_tv','top_attention_token_changed')}
    result['attention_content8'].update({k:weighted(cr,k,'active_patch_samples').tolist()
        for k in ('active_patch_mass','uniform_active_patch_mass')})

    baseline={1:[],5:[],16:[]}
    for lane in (0,1):
        baseline[1]+=json.loads((Path('P:/SokuRL/runs/ppo5000-frozen40-20261110-r2')/f'god-{lane}/evaluation.json').read_text())['games']
    for char,name in ((5,'youmu'),(16,'cirno')):
        baseline[char]=json.loads((Path('P:/SokuRL/runs/pressure-next-stage-20261111')/f'baseline-{name}20/evaluation.json').read_text())['games']
    def key(r):return r['world_seed'],r['opponent_seed'],r['seat']
    result['native']=[]
    for kind in ('danger','id'):
        for char in (1,5,16):
            folder=root/f'native-{kind}-{char}'
            receipt=json.loads((folder/'report.json').read_text())
            assert receipt['status']=='PASS_FROZEN_ROSTER',str(folder)
            new=json.loads((folder/'evaluation.json').read_text())['games']
            oldmap={key(r):r for r in baseline[char]};old=[oldmap[key(r)] for r in new]
            pairs=[]
            for index,(a,b) in enumerate(zip(old,new)):
                seat=b['seat']
                pairs.append(dict(seed=b['world_seed'],opponent_seed=b['opponent_seed'],seat=seat,
                    same_hp_frame_outcome=(a['hp']==b['hp'] and a['frame']==b['frame'] and a['outcome']==b['outcome']),
                    net_hp_change=(b['hp'][seat]-b['hp'][1-seat])-(a['hp'][seat]-a['hp'][1-seat]),
                    old_hp=a['hp'],new_hp=b['hp'],old_frames=a['frame'],new_frames=b['frame']))
                if kind=='danger' and char in (5,16):
                    role={5:'youmu',16:'cirno'}[char]
                    source=Path('P:/SokuRL/runs/pressure-next-stage-20261111')/f'baseline-{role}20/evaluation-context'
                    before=np.load(source/f'game-{index:03d}.npz')
                    after=np.load(folder/'evaluation-context'/f'game-{index:03d}.npz')
                    pairs[-1]['same_entire_action_sequence']=bool(np.array_equal(before['actions'],after['actions']))
                    keep=np.r_[0:329,1481:1547]
                    pairs[-1]['same_observations_outside_map']=bool(np.array_equal(before['obs'][:,keep],after['obs'][:,keep]))
                    assert not after['obs'][:,329:1481].any()
            result['native'].append(dict(intervention=kind,character=char,baseline=summary(old),
                changed=summary(new),pairs=pairs,unchanged_terminal=sum(p['same_hp_frame_outcome'] for p in pairs)))

    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    if args.plot_libraries:
        sys.path.append(str(args.plot_libraries.resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10})
    fig,axs=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    vmax=float(attention[:,:,3:].max())
    for layer in range(2):
        for head in range(4):
            ax=axs[layer,head];a=attention[layer,head]
            im=ax.imshow(a[3:].reshape(4,6),origin='lower',extent=(-640,640,-240,720),
                         aspect='auto',vmin=0,vmax=vmax,cmap='viridis')
            ax.plot(0,0,'w+',ms=10)
            ax.set_title(f'L{layer+1} H{head+1}: map total {a[3:].sum():.1%}\nContext {a[0]:.1%} | Self {a[1]:.1%}\nEnemy {a[2]:.1%}',fontsize=10)
            ax.set_xlabel('Relative x (facing aligned)');ax.set_ylabel('Relative y')
    fig.colorbar(im,ax=axs,label='CLS attention per danger token (not causal importance)',shrink=.8)
    fig.suptitle(f"PPO5000: {len(rows)} games, {result['groups']['autonomous']['samples']:,} autonomous decisions\n24 map tokens; each combines current / +4F / +8F projected coverage")
    fig.savefig(output/'attention.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    labels=['Zero map','Mirror map','Lag map 24F','Zero enemy ID','Zero current + history ID']
    variants=['danger_zero','danger_mirror','danger_lag24','enemy_id_zero','enemy_id_history_zero']
    for ax,metric,title in zip(axs,('top1_change','mean_tv'),('Changed greedy decisions (%)','Mean policy total variation (%)')):
        values=[100*result['groups']['autonomous']['interventions'][v][metric] for v in variants]
        ax.barh(labels,values,color=['#2686a8']*3+['#e18538']*2)
        for i,v in enumerate(values):ax.text(v+.3,i,f'{v:.4f}',va='center')
        ax.set_xlim(0,32);ax.set_title(title);ax.invert_yaxis()
    fig.savefig(output/'sensitivity.png',dpi=170);plt.close(fig)
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(dict(games=result['games'],autonomous=result['groups']['autonomous'],native=result['native'],content=result['attention_content8'],same_id=result['same_id_geometry'][:5]),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--plot-libraries',type=Path,help='Optional isolated matplotlib installation')
    main(parser.parse_args())
