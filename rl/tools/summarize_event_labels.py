"""Reconcile full-pool source commands, old strict receipts and semantic events."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import shutil

from event_bc import fresh,pin_identity,ROOT
from soku_rl.rl.event_dataset import read_json,sha256,native_target_matches
from soku_rl.policy.action63 import INDEX
from soku_rl.rl.source_stream import atomic_json


def source_aliases(name, raw):
    base=name.removesuffix('_24').removesuffix('_48')
    names={base,'tap'+base}
    if len(base)==3 and base.startswith('66'):names.add('tap6D'+base[-1])
    return {n:raw[n] for n in sorted(names) if raw.get(n)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict',type=Path,required=True)
    parser.add_argument('--semantic',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=fresh(args.output);pin_identity(out)
    paths=('rl/tools/audit_event_labels.py','rl/tools/convert_event_commands.py',
           'rl/tools/summarize_event_labels.py','rl/src/soku_rl/rl/event_command_receipts.py',
           'rl/tests/test_event_command_receipts.py','rl/tests/test_event_dataset.py')
    snapshot={}
    for relative in paths:
        source=ROOT/relative;target=out/'code'/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        if sha256(target)!=sha256(source):raise ValueError('Source copy/hash changed')
        snapshot[relative]=sha256(source)
    atomic_json(out/'source-preservation.json',snapshot)
    strict=read_json(args.strict/'dataset.json');semantic=read_json(args.semantic/'dataset.json')
    if strict['error'] or semantic['error']:raise ValueError('Blocked conversions are not completed datasets')
    if strict['completed']!=720 or semantic['completed']!=720:raise ValueError('Full720 required')
    if strict['manifest_sha256']!=semantic['manifest_sha256']:raise ValueError('Different source pools')
    by_id={g['game_id']:g for g in strict['games']}
    native_counts=Counter();five_a_native=Counter();five_a_helpers=Counter();recovered=Counter()
    missed=Counter();missed_damage=Counter();groups=defaultdict(Counter);per_game=[]
    receipt_losses=Counter();native_total=0;native_damage=0;strict_damage=0;semantic_damage=0
    reconciled_cases=[];exact_holds=Counter();final_counts=Counter();final_rejections=Counter()
    for case in semantic['games']:
        old=by_id.pop(case['game_id'])
        for source in (args.strict/old['labels'],args.semantic/case['labels']):
            wanted=old['labels_sha256'] if source.parent==args.strict else case['labels_sha256']
            if sha256(source)!=wanted:raise ValueError('Derived label hash changed')
        a=read_json(args.strict/old['labels']);b=read_json(args.semantic/case['labels'])
        if a['source_sha256']!=b['source_sha256'] or a['index_sha256']!=b['index_sha256']:
            raise ValueError('Mismatched game binding')
        if a['audit']['source_commands']!=b['source_commands']:
            raise ValueError('Independent source-name counts disagree')
        roots={d['decision_id']:d for d in a['audit']['native_attacks']}
        if set(roots)!={d['decision_id'] for d in b['native_attacks']}:
            raise ValueError('Native attack inventory changed')
        old_ids={x['attack_root'] for x in a['labels'] if x['attack_root'] is not None}
        new_ids={x['attack_root'] for x in b['labels'] if x['attack_root'] is not None}
        # Keep every previously PROVEN exact24/48 hold. The semantic converter
        # intentionally does not guess durations; that must not discard a
        # duration which the strict original-input receipt has already proved.
        positions={(x['frame'],x['seat']) for x in b['labels']}
        for label in a['labels']:
            if '_' not in label['command'] or label['attack_root'] in new_ids:continue
            if (label['frame'],label['seat']) in positions:
                raise ValueError('Exact hold conflicts with another semantic choice')
            if label['evidence']!='SOURCE_ONSET_AND_EXACT_EXECUTOR_RECEIPT':
                raise ValueError('Unproven duration cannot be promoted')
            promoted=dict(label,native_root=label['attack_root'],
                evidence='STRICT_CANONICAL_INPUT_RECEIPT_AND_NATIVE_OUTCOME',
                canonical_input_equality='PASS_RECORDED_INPUTS',
                canonical_counterfactual_acceptance='SOURCE_STATE_INPUT_PARITY_ONLY')
            b['labels'].append(promoted);new_ids.add(label['attack_root'])
            positions.add((label['frame'],label['seat']))
            exact_holds[label['command']]+=1
            for key in ('valid_labels','attack','labeled_native_attacks','command:'+label['command']):
                b['counts'][key]=b['counts'].get(key,0)+1
            for operation in b['operations']:
                if operation['frame']==label['frame'] and operation['seat']==label['seat']:
                    if operation['entry_id']==label['source_call'].get('entry_id'):
                        key=operation['source_command']+'|'+operation['status']
                        if b['rejection_counts'].get(key,0)>0:
                            b['rejection_counts'][key]-=1
                        operation['status']='ADMITTED_EXACT_CANONICAL_HOLD'
        b['labels'].sort(key=lambda x:(x['frame'],x['seat']))
        for node in b['native_attacks']:node['labeled']=node['decision_id'] in new_ids
        b['schema']='source_operation_native_receipts_action63_v3_1_exact_hold_union'
        b['counts']['labeled_native_attacks']=len(new_ids)
        final_counts.update(b['counts'])
        final_rejections.update(b['rejection_counts'])
        if len(new_ids)!=sum(x['attack_root'] is not None for x in b['labels']):
            raise ValueError('Native root duplicated')
        new_by_root={x['attack_root']:x for x in b['labels'] if x['attack_root'] is not None}
        for row in a['audit']['candidate_receipts']:
            if not row['receipt']['valid']:
                receipt_losses[row['source_command']+'|'+row['receipt']['reason']]+=1
        for row in b['labels']:
            groups[case['split']][row['command']]+=1
            if row['command']=='5A':
                entry=row['source_call'];node=roots[row['attack_root']]
                if entry['command'] not in ('5A','tap5A') or not native_target_matches(INDEX['5A'],node):
                    raise ValueError('Unproven5A label')
                five_a_native[str(node['action_id'])]+=1
                five_a_helpers[entry['helper']+'|'+str(entry['arguments'])]+=1
        for root,node in roots.items():
            native_total+=1;native_counts[str(node['action_id'])]+=1
            damage=node['outcome'].get('damage',0);native_damage+=damage
            if root in old_ids:strict_damage+=damage
            if root in new_ids:semantic_damage+=damage
            if root in new_ids and root not in old_ids:recovered[new_by_root[root]['command']]+=1
            if root not in new_ids:
                missed[str(node['action_id'])]+=1;missed_damage[str(node['action_id'])]+=damage
        per_game.append(dict(game_id=case['game_id'],number=case['number'],split=case['split'],
            old_valid=len(a['labels']),new_valid=len(b['labels']),native_attacks=len(roots),
            old_labeled_attacks=len(old_ids),new_labeled_attacks=len(new_ids),
            recovered_attacks=len(new_ids-old_ids),old_only_attacks=len(old_ids-new_ids)))
        target=out/(case['game_id']+'.json.gz')
        with gzip.open(target,'wt',encoding='utf-8',compresslevel=1) as stream:
            json.dump(b,stream,separators=(',',':'))
        reconciled_cases.append(dict(case,labels=target.name,labels_sha256=sha256(target),counts=b['counts']))
    if by_id:raise ValueError('Game set mismatch')
    report=dict(status='PASS_720_GAME_SOURCE_AND_NATIVE_RECONCILIATION',
        strict_dataset_sha256=sha256(args.strict/'dataset.json'),semantic_dataset_sha256=sha256(args.semantic/'dataset.json'),
        manifest_sha256=semantic['manifest_sha256'],native_attacks=native_total,native_attack_counts=dict(native_counts),
        strict_counts=strict['totals']['counts'],semantic_counts=dict(final_counts),
        exact_canonical_hold_union=dict(exact_holds),
        original_source_commands=semantic['totals']['source_commands'],
        old_candidate_losses=strict['totals']['candidate_losses'],old_receipt_losses=dict(receipt_losses),
        semantic_rejection_counts=dict(+final_rejections),
        pre_exact_hold_union_rejection_counts=semantic['totals']['rejection_counts'],
        verified_five_a_native_outcomes=dict(five_a_native),verified_five_a_helpers=dict(five_a_helpers),
        recovered_attack_commands=dict(recovered),unlabeled_native_counts=dict(missed),
        unlabeled_native_damage=dict(missed_damage),native_contact_hp_damage=native_damage,
        strict_labeled_contact_hp_damage=strict_damage,semantic_labeled_contact_hp_damage=semantic_damage,
        damage_definition='Positive HP loss from attributed HIT and BLOCK contacts, including block chip.',
        split_commands={s:dict(c) for s,c in groups.items()},per_game=per_game,
        fabricated_five_a=0,unknown_to_neutral=0,trained=False,
        canonical_counterfactual_replay='NOT_TESTED',
        caveats=['Source-command label is not a tactical purpose category.',
                 'Original helper timing is verified; student canonical timing is not claimed identical.',
                 'Uncertain holds, repeated buffered launches and conflicting native outcomes remain explicit.',
                 'This converts720 games of labels, not a native1481-feature export or model training.'])
    atomic_json(out/'analysis.json',report)
    atomic_json(out/'dataset.json',dict(status='PASS_RECONCILED720_SOURCE_LABELS_NOT_FEATURE_EXPORT',
        schema='source_operation_native_receipts_action63_v3_1_exact_hold_union',
        games=reconciled_cases,counts=dict(final_counts),
        manifest=semantic['manifest'],manifest_sha256=semantic['manifest_sha256'],
        parent_strict=str(args.strict.resolve()),parent_strict_sha256=report['strict_dataset_sha256'],
        parent_semantic=str(args.semantic.resolve()),parent_semantic_sha256=report['semantic_dataset_sha256'],
        source_coverage='720_OF720_FULL_GAMES',fallback=False,feature_export=False,training=False))
    lines=['FULL720 EVENT LABEL CORRECTION','Status: '+report['status'],
           f"Native attacks: {native_total}",
           f"Old valid labels: {strict['totals']['counts'].get('valid_labels',0)}",
           f"Corrected semantic labels: {final_counts.get('valid_labels',0)}",
           f"Corrected labeled attacks: {final_counts.get('labeled_native_attacks',0)}",
           'Unproven default5A labels:0; UNKNOWN-to-neutral:0',
           'IMPORTANT: labels only; not full native feature export or policy training.',
           f"Corrected5A/all labels: {final_counts.get('command:5A',0)}/{final_counts['valid_labels']} "
           f"({100*final_counts.get('command:5A',0)/final_counts['valid_labels']:.3f}%)",
           f"Corrected5A/attack labels: {final_counts.get('command:5A',0)}/{final_counts['attack']} "
           f"({100*final_counts.get('command:5A',0)/final_counts['attack']:.3f}%)",
           f"Native attack label coverage: {final_counts['labeled_native_attacks']}/{native_total} "
           f"({100*final_counts['labeled_native_attacks']/native_total:.3f}%)",
           f"HP loss (hits + block chip) covered by labeled attacks: {semantic_damage}/{native_damage} "
           f"({100*semantic_damage/native_damage:.3f}%)",
           f"Exact verified hold union: {dict(exact_holds)}",
           '', 'COMMAND: OLD / CORRECTED / RAW_SOURCE_ALIASES (holds share duration-family counts)']
    commands=sorted(set(k.removeprefix('command:') for k in strict['totals']['counts'] if k.startswith('command:'))|
                    set(k.removeprefix('command:') for k in final_counts if k.startswith('command:')))
    for name in commands:
        lines.append(f"{name}: {strict['totals']['counts'].get('command:'+name,0)} / "
                     f"{final_counts.get('command:'+name,0)} / "
                     f"{source_aliases(name,semantic['totals']['source_commands'])}")
    lines.extend(['','5A LABELS BY ACTUAL NATIVE ANIMATION (not all standing near5A):',str(dict(five_a_native)),
                  '', 'ROOT CAUSE: The old adapter required equality with the student canonical program,',
                  'including release/direction timing outside the original source operation. That rejects',
                  'genuine tap-direction normals and can miss buffered acceptance after the receipt window.',
                  'Corrected labels independently rederive the original helper name, verify its actual',
                  'consumed program, then require a compatible unique native outcome within a bounded2F',
                  'acceptance allowance. No arbitrary relabeling to5A/neutral; source/target conflicts stay unresolved.',
                  'Example game0 seat1: source tap6A at287F, actual native6A at290F; old exact recipe rejected it.',
                  'A5A command includes neutral A in the air and A-chain inputs; it is not only animation300.',
                  'Existing raw sources, old reports and checkpoints remain unchanged; no new model trained.',
                  '',*report['caveats']])
    (out/'report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(report['status'],flush=True)


if __name__=='__main__':main()
