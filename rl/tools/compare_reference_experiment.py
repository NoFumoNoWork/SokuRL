"""Join frozen validation, factual combat and source provenance; never trains."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from audit_reference_validation import compare,rows_metric
from soku_rl.rl.combat_branch_bc import GROUPS
from soku_rl.rl.reference_retention import neighbor_distribution
from soku_rl.rl.settlement_labels import sha256
from soku_rl.rl.source_stream import atomic_json
from train_hit_guard import Data

ROOT=Path(__file__).resolve().parents[2]

def clustered_delta(delta,cluster,clusters,seed=20261031):
    counts=np.bincount(cluster,minlength=clusters);sums=np.bincount(cluster,weights=delta,minlength=clusters)
    boot=np.random.default_rng(seed).integers(0,clusters,size=(2000,clusters))
    denominators=counts[boot].sum(1)
    if not (denominators>0).all():raise ValueError('Empty bootstrap sample')
    return dict(mean=float(delta.mean()),cluster_bootstrap95=np.quantile(sums[boot].sum(1)/denominators,[.025,.975]).tolist(),clusters=clusters)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('campaign','validation-ab','validation-c','native','output'):p.add_argument('--'+arg,type=Path,required=True)
    args=p.parse_args();out=args.output.resolve();campaign=args.campaign.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('Fresh project-local output required')
    out.mkdir(parents=True)
    reports=[json.loads((folder/'report.json').read_text()) for folder in (args.validation_ab,args.validation_c)]
    nodes=[dict(np.load(folder/'node-identities.npz')) for folder in (args.validation_ab,args.validation_c)]
    for key in nodes[0]:assert np.array_equal(nodes[0][key],nodes[1][key]),'Validation node identity mismatch'
    assert reports[0]['validation_games']==reports[1]['validation_games'] and len(reports[0]['validation_games'])==74
    ids=nodes[0]['ids'];group=nodes[0]['group'];aliases={};arrays={};metrics={};selection={}
    for folder,report in zip((args.validation_ab,args.validation_c),reports):
        assert report['status']=='PASS_FIXED74_PHASE_AUDIT' and not report['sealed_test_used']
        aliases.update(report['aliases']);metrics.update(report['models']);selection.update(report['checkpoint_selection'])
        for h in report['models']:arrays[h]=dict(np.load(folder/(h+'.npz')))
    initial=[aliases[f'{g}/0/before'] for g in ('A','B','C')];assert len(set(initial))==1
    phases={};retention={};finals={};top=[]
    for g in ('A','B','C'):
        for cycle in (0,7,15):
            prefix=f'{g}/{cycle}/';before,ppo,ref=(arrays[aliases[prefix+name]] for name in ('before','after-ppo','after-reference'))
            phases[prefix]=dict(ppo=compare(before,ppo,group),reference=compare(ppo,ref,group),net=compare(before,ref,group))
        final=arrays[aliases[f'{g}/15/after-reference']];finals[g]=final
        retention[g]=compare(arrays[initial[0]],final,group)
        delta=final['nll']-arrays[initial[0]]['nll']
        for i in np.argsort(delta)[-100:][::-1]:
            game,seat,phase,index=map(int,ids[i]);top.append(dict(group=g,game=reports[0]['validation_games'][game],seat=seat,frame=phase+4*index,
                stratum=GROUPS[int(group[i])],nll_before=float(arrays[initial[0]]['nll'][i]),nll_after=float(final['nll'][i]),
                nll_delta=float(delta[i]),mode_before=int(arrays[initial[0]]['mode'][i]),mode_after=int(final['mode'][i]),
                acceptable_actions=','.join(map(str,np.flatnonzero(nodes[0]['acceptable_actions'][i])))))
    with (out/'largest-node-regressions.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(top[0]));writer.writeheader();writer.writerows(top)
    paired={}
    for a,b in (('A','B'),('A','C'),('B','C')):
        paired[b+'-minus-'+a]={}
        for i,g in enumerate(GROUPS):
            mask=group==i
            paired[b+'-minus-'+a][g]=dict(nll=clustered_delta(finals[b]['nll'][mask]-finals[a]['nll'][mask],ids[mask,0],74),
                accuracy=clustered_delta(finals[b]['correct'][mask].astype(float)-finals[a]['correct'][mask].astype(float),ids[mask,0],74))
    bankroot=ROOT/'rl/runs/decision-retrieval-20261030/full';bank=dict(np.load(bankroot/'train.npz',allow_pickle=False));bank_report=json.loads((bankroot/'report.json').read_text())
    train=bank_report['selected']['train'];data=Data()
    assert len(train)==569 and set(train)==set(data.train) and reports[0]['validation_games']==data.validation
    assert not set(train)&set(reports[0]['validation_games'])
    provenance={};sampling={};initial_rollout={}
    baseline=dict(np.load(campaign/'A/policy-context/rollout-00001.npz'))
    for g in ('A','B','C'):
        r=json.loads((campaign/g/'report.json').read_text());assert r['initial_parameter_hash']==initial[0]
        assert r['student_transitions']==8192 and r['ppo_updates']==64 and len(r['cycles'])==16 and r['private_dll_restored']
        observed=np.load(campaign/g/'policy-context/rollout-00001.npz')
        initial_rollout[g]={key:bool(np.array_equal(value,observed[key])) for key,value in baseline.items()};assert all(initial_rollout[g].values())
        if g=='A':continue
        labels=neighbors=source_steps=soft_steps=0;samples=[];recoveries=[];cos=[];unique_rows=set();source_games=set()
        for c in r['cycles']:
            ref=c['reference'];q=ref['query'];rows=np.asarray(q['source_rows'],int)
            assert train[int(bank['game'][rows[0]])]==ref['game']
            assert np.all(bank['game'][rows]==train.index(ref['game']))
            assert np.array_equal(bank['frame'][rows],ref['phase']+4*np.asarray(ref['indices']))
            assert np.all(bank['seat'][rows]==ref['seat'])
            assert np.array_equal(bank['chain'][rows],q['source_chains'])
            assert max(q['source_chains'].count(chain) for chain in set(q['source_chains']))<=2
            neighbor=np.asarray(q['neighbor_rows'],int);distance=np.asarray([[float('inf') if v is None else v for v in row] for row in q['neighbor_distances']],np.float32)
            ok=neighbor>=0
            assert np.all(bank['game'][neighbor[ok]]!=np.broadcast_to(bank['game'][rows,None],neighbor.shape)[ok])
            assert np.all(bank['group'][neighbor[ok]]==np.broadcast_to(bank['group'][rows,None],neighbor.shape)[ok])
            assert np.all(distance[ok]<=bank_report['radius'])
            targets,_=neighbor_distribution(bank,neighbor,distance);assert np.array_equal(targets.astype(np.float32),np.asarray(q['soft_targets'],np.float32))
            labels+=len(rows);neighbors+=int(ok.sum());source_steps+=sum(x['kind']=='recorded_source' and x['updated'] for x in ref['rows'])
            unique_rows.update(map(int,rows));source_games.add(ref['game'])
            soft_steps+=sum(x['kind']=='cross_game_neighbors' and x['updated'] for x in ref['rows'])
            samples.append((ref['group'],ref['game'],ref['seat'],ref['phase'],ref['indices'],q['source_rows'],q['neighbor_rows']))
            recoveries.append(ref['recovery']);cos.append(ref['parameter_changes'])
        if g=='B':assert soft_steps==0
        else:assert soft_steps==16
        sampling[g]=samples;provenance[g]=dict(labels=labels,unique_source_nodes=len(unique_rows),source_games=sorted(source_games),neighbor_links=neighbors,source_sgd_steps=source_steps,soft_sgd_steps=soft_steps,
            mean_targets_met=sum(x['met'] for x in recoveries),cycles=16,individual_unrecovered=sum(x['unrecovered_nodes'] for x in recoveries),
            recovery=recoveries,parameter_changes=cos,all_training_only=True,original_intents_preserved=True)
    assert sampling['B']==sampling['C'],'Reference sample pairing differs'
    native=json.loads((args.native/'report.json').read_text());assert native['status']=='PASS_FACTUAL_ABC_AUDIT'
    battle={};base=native['baseline_games'];worlds=sorted({g['seed'] for g in base})
    for name in ('A','B','C'):
        games=native['groups'][name]['games'];cluster=np.array([worlds.index(g['seed']) for g in games]);assert len(worlds)==4
        battle[name]={}
        for metric in ('damage_dealt','net_damage','native_frames','confirmed_damaging_starters'):
            battle[name][metric]=clustered_delta(np.array([g[metric] for g in games])-np.array([g[metric] for g in base]),cluster,4)
    battle_between={}
    for a,b in (('A','B'),('A','C'),('B','C')):
        left=native['groups'][a]['games'];right=native['groups'][b]['games']
        cluster=np.array([worlds.index(g['seed']) for g in right])
        battle_between[b+'-minus-'+a]={metric:clustered_delta(np.array([g[metric] for g in right])-np.array([g[metric] for g in left]),cluster,4)
            for metric in ('damage_dealt','net_damage','native_frames','confirmed_damaging_starters')}
    result=dict(status='COMPLETE_BOUNDED_ABC_COMPARISON',nodes=len(group),sealed_test_used=False,training_updates=0,
        initial_same_parameter_hash=initial[0],first_rollout_bitwise_equal=initial_rollout,
        validation_metrics=metrics,aliases=aliases,phase_comparisons=phases,final_vs_initial=retention,
        checkpoint_selection=selection,paired_final_validation=paired,provenance=provenance,
        native=native,paired_combat_vs_BC=battle,paired_combat_between_groups=battle_between,sources=dict(validation=[sha256(p/'report.json') for p in (args.validation_ab,args.validation_c)],
            native=sha256(args.native/'report.json'),bank=sha256(bankroot/'train.npz'),tool=sha256(__file__)),
        caveats=['One training seed; cluster intervals describe sampled games only, not repeat-training robustness.',
            'Each treatment has8192 decisions/16rollouts/64PPO epochs, not equal completed games or fixed native frames.',
            'Adaptive source-repair step counts can differ between B and C; their entire configured treatment is compared.',
            'Reference labels are only31 recorded training nodes in this bounded pilot, not coverage of the569-game bank.',
            'All stages remain within full-strength reference hold; reference fade/long-run transition is untested.',
            'Validation value shifts are not true value errors; use native CPU audit for shared-encoder Critic effects.'])
    atomic_json(out/'report.json',result);print(result['status'])

if __name__=='__main__':main()
