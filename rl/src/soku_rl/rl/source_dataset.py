"""Strict reload of versioned source intentions, never teacher trajectories."""
from collections import Counter
import copy
from types import SimpleNamespace

import numpy as np

from soku_rl.policy.god.command_intents import IntentSourceTeacher, intent_catalog
from soku_rl.policy.god.source_adapter import SOURCES, digest
from soku_rl.rl.source_wait import fixed_wait_choice,REASON as WAIT_REASON
from soku_rl.rl.source_attack import attack_request_choice,REASONS as ATTACK_REASONS,SCOPE as ATTACK_SCOPE


def validate_source_rows(observations,actions,contexts,compiler,*,width=3539,allow_wait_prefix=False,allow_attack_requests=False):
    if (observations.dtype!=np.float32 or observations.ndim!=2 or observations.shape[1]!=width
            or actions.dtype!=np.int64 or actions.shape!=(len(observations),)
            or len(contexts)!=len(actions) or not np.isfinite(observations).all()):
        raise ValueError('finite float32 observations/int64 actions with matching row contract required')
    catalog=intent_catalog()
    mapper=SimpleNamespace(compiler=compiler,catalog=catalog,
                           by_name={e['name']:i for i,e in enumerate(catalog)})
    identities=set();last={};counts=Counter();rows=[]
    for index,(target,original) in enumerate(zip(actions,contexts)):
        context=copy.deepcopy(original)
        allowed=('EXACT_FINITE_SOURCE_PROGRAM',)+( (WAIT_REASON,) if allow_wait_prefix else ())+(ATTACK_REASONS if allow_attack_requests else ())
        if (context.get('actor_source')!='student' or context.get('label_source')!='STUDENT_STATE_DAGGER'
                or context.get('valid') is not True or context.get('reason') not in allowed
                or context.get('teacher_action')!=int(target) or not 0<=int(target)<620 or int(target)%4):
            raise ValueError('student-state exact finite teacher-label provenance required')
        lane,episode,frame,seat=(context[k] for k in ('lane','episode','frame','seat'))
        policy_boundary=bool(allow_attack_requests and context.get('policy_boundary_contract')=='actual_vecenv_decision_v1')
        if (any(type(v) is not int for v in (lane,episode,frame,seat)) or lane<0 or episode<1
                or frame<0 or (frame%4 and not policy_boundary) or seat not in (0,1)):
            raise ValueError('explicit lane/episode/seat and current4F frame required')
        identity=(lane,episode,frame)
        if identity in identities or (lane in last and (episode,frame)<=last[lane]):
            raise ValueError('duplicate/out-of-order source decision or Reset boundary')
        identities.add(identity);last[lane]=(episode,frame)
        waiting=context['reason']==WAIT_REASON
        attacking=context['reason'] in ATTACK_REASONS
        calls=copy.deepcopy(context['teacher_source_calls'])
        if not waiting and not attacking:
            calls=[c for c in calls if c['helper'] not in ('key_reset','key_resetEX')]
            if len(calls)!=1:raise ValueError('exactly one finite source operation required')
        for call in calls:
            source=call['source']
            if not source.startswith('@community/'):raise ValueError('pinned community callsite required')
            filename=source[len('@community/'):]
            if filename not in SOURCES or digest(compiler.package.files[filename])!=SOURCES[filename]:
                raise ValueError('source hash mismatch')
            line=call['line'];lines=compiler.package.files[filename].splitlines()
            if (type(line) is not int or not 1<=line<=len(lines)
                    or (call['helper']+'(').encode() not in lines[line-1].replace(b' ',b'')):
                raise ValueError('source helper/callsite mismatch')
            if call['frame']!=frame or type(call['plan_id']) is not int or call['plan_id']<1:
                raise ValueError('stale source operation')
            call['requested']=tuple(call['requested'])
        if attacking:
            mapped,reason=attack_request_choice(calls,frame,compiler,policy_boundary=policy_boundary)
            if (mapped!=int(target) or reason!=context['reason']
                    or context.get('teacher_target_scope')!=ATTACK_SCOPE
                    or catalog[int(target)//4]['name']!=context['teacher_command']):
                raise ValueError('source attack initiation/target mismatch')
        elif waiting:
            mapped,reason=fixed_wait_choice(calls,frame,catalog,policy_boundary=policy_boundary)
            if (mapped!=int(target) or reason!=WAIT_REASON
                    or catalog[int(target)//4]['name']!=context['teacher_command']):
                raise ValueError('source wait prefix/target mismatch')
        else:
            choice,reason=IntentSourceTeacher.map_entry(mapper,calls[0],strict_program=True)
            if (choice is None or catalog[choice]['kind']!='source' or choice*4!=int(target)
                    or catalog[choice]['name']!=context['teacher_command']
                    or reason!='SOURCE_ENTRY_AND_EXECUTOR_PROGRAM_MATCH'):
                raise ValueError('source recipe/target mismatch')
        counts[context['teacher_command']]+=1
        rows.append(dict(observation=observations[index].copy(),action=int(target),context=context))
    return rows,dict(rows=len(rows),commands=dict(counts),
        student_disagreements=sum(r['context']['student_action']!=r['action'] for r in rows),
        episodes=sorted({(r['context']['lane'],r['context']['episode']) for r in rows}),
        semantics='current student-state exact finite source intention; not native acceptance')
