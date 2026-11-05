"""Explicit finite-source extension of the two-node student-state supervisor.

Default: exact finite helpers only. Opt-in attack requests prove initiation,
not release duration or native acceptance. No neutral/current-key fallback.
"""
from soku_rl.policy.god.source_nodes import ObservedNodeTeacher
from soku_rl.rl.delayed_commands import decode,encode
from soku_rl.rl.node_dagger import NodeDAgger
from soku_rl.rl.source_wait import fixed_wait_choice
from soku_rl.rl.source_attack import attack_request_choice,SCOPE as ATTACK_SCOPE


def finite_source_choice(advice,actor,catalog):
    if advice.get('execution_label') is None or actor.pending is None:
        return None,'UNTRUSTED_SOURCE_QUERY'
    calls=[c for c in advice.get('source_calls',[]) if c['helper'] not in ('key_reset','key_resetEX')]
    if not calls:return None,'NO_NEW_SOURCE_OPERATION'
    if len(calls)!=1:return None,'COMPOUND_SOURCE_OPERATIONS'
    call=calls[0]
    if call['frame']!=advice['frame'] or call['plan_id']!=actor.serial:
        return None,'STALE_SOURCE_OPERATION'
    if not call['valid'] or type(call['choice']) is not int:
        return None,call['reason']
    choice=call['choice']
    if not 0<=choice<len(catalog) or catalog[choice]['kind']!='source':
        return None,'NOT_FINITE_SOURCE_PROGRAM'
    return encode(choice,0),'EXACT_FINITE_SOURCE_PROGRAM'


class SourceDAgger(NodeDAgger):
    def __init__(self,*args,query_schedule='legacy_per_frame',attack_requests=False,
                 fresh_query_recovery=False,**kwargs):
        if query_schedule not in ('legacy_per_frame','student_boundary'):
            raise ValueError('explicit supported source query schedule required')
        self.query_schedule=query_schedule
        if type(attack_requests) is not bool or (attack_requests and query_schedule!='student_boundary'):
            raise ValueError('attack requests require explicit student-boundary contract')
        self.attack_requests=attack_requests
        self.actual_policy_boundaries=attack_requests
        if (type(fresh_query_recovery) is not bool
                or (fresh_query_recovery and not self.actual_policy_boundaries)):
            raise ValueError('fresh-query recovery requires actual student-boundary attack contract')
        self.fresh_query_recovery=fresh_query_recovery
        super().__init__(*args,**kwargs)
        self.source_plans={}

    def create_actor(self,*args,**kwargs):
        if self.query_schedule=='student_boundary':kwargs['capture_wait']=True
        return ObservedNodeTeacher(*args,**kwargs)

    def query_boundary(self,receipt,boundary,native):
        proven=super().query_boundary(receipt,boundary,native)
        return bool(proven and (self.query_schedule=='legacy_per_frame' or native.world['frame']%4==0))

    def query_boundary_in_view(self,view,receipt,boundary,native):
        if self.actual_policy_boundaries:
            if self.fresh_query_recovery:
                if receipt.proof_version!=2:raise ValueError('fresh query requires input-proof v2')
                # Reconcile still invalidates interrupted plans before a NEW scan.
                # This admits advice, never a student action or native acceptance.
                # The producer boundary also includes "not interrupted". Relax
                # only that case for a live player's fresh scan, not input proof.
                reentry=bool(boundary or (receipt.interrupted and native.players[0]['hp']>0))
                proven=bool(reentry and receipt.sample_verified and not receipt.scope_conflict
                            and native.players[0]['hp']>0)
                allowed=bool(proven and view.supervision_boundary)
                if allowed and receipt.interrupted:
                    self.counts['fresh_query_interrupt_boundaries']+=1
                return allowed
            proven=super().query_boundary(receipt,boundary,native)
            return bool(proven and view.supervision_boundary)
        return self.query_boundary(receipt,boundary,native)

    def reset(self):
        super().reset()
        self.source_plans.clear()

    def _admit(self,lane,advice,decision_boundary):
        if advice.get('node_offer') is not None:return super()._admit(lane,advice,decision_boundary)
        actor=self.actors[lane]
        if (self.query_schedule=='student_boundary' and actor.pending is not None
                and actor.pending['done'] and not any(c['helper'] not in ('key_reset','key_resetEX')
                                                     for c in advice.get('source_calls',()))):
            # A completed scan with no input helper is not a failed action plan.
            # Do not invent CONTINUE or neutral supervision for it.
            actor.finish_empty_scan()
            self.trusted[lane]=False
            self.counts['completed_scans_without_choice']+=1
            return dict(actor.result(None,'NO_SOURCE_ACTION_CHOICE'),
                        source_calls=advice.get('source_calls',()),source_scan_completed=True)
        choice,reason=finite_source_choice(advice,actor,actor.catalog)
        if (choice is None and self.attack_requests and decision_boundary
                and advice.get('execution_label') is not None and actor.pending is not None):
            target,attack_reason=attack_request_choice(advice.get('source_calls',()),advice['frame'],self.compiler,
                policy_boundary=self.actual_policy_boundaries)
            if target is not None:
                advice.update(finite_source_target=target,finite_source_reason=attack_reason,
                              teacher_target_scope=ATTACK_SCOPE)
                return advice
        if (choice is None and decision_boundary and self.query_schedule=='student_boundary'
                and advice.get('execution_label') is not None and actor.pending is not None):
            target,wait_reason=fixed_wait_choice(advice.get('source_calls',()),advice['frame'],actor.catalog,
                policy_boundary=self.actual_policy_boundaries)
            if target is not None:
                from soku_rl.env.encoding import decode_action
                keys=decode_action(actor.interface.command(advice['execution_label'])).inputs
                k=advice['source_calls'][-1]['requested']
                if tuple(keys)==(k[3]-k[2],k[1]-k[0],*k[4:]):
                    advice['finite_source_target']=target
                    advice['finite_source_reason']=wait_reason
                    return advice
        if choice is not None and self.is_decision_boundary(advice['frame'],decision_boundary):
            advice['finite_source_target']=choice
            return advice
        if (self.trusted[lane] and self.source_plans.get(lane)==actor.serial
                and actor.pending is not None and reason=='NO_NEW_SOURCE_OPERATION'):
            return advice
        if advice.get('source_calls'):
            self.reasons['SOURCE:'+reason]+=1
        result=self._admit_unmapped(lane,advice,decision_boundary)
        if self.query_schedule=='student_boundary':
            result=dict(result,source_calls=advice.get('source_calls',()),source_gate_reason=reason)
        return result

    def _admit_unmapped(self,lane,advice,decision_boundary):
        return super()._admit(lane,advice,decision_boundary)

    def _route_non_node(self,lane,advice,student,controller):
        target=advice.get('finite_source_target')
        if target is None:return super()._route_non_node(lane,advice,student,controller)
        actor=self.actors[lane]
        # A label describes the teacher's original operation at this student
        # state even when the student rejects it. Rejection never changes action.
        self.trusted[lane]=student==target
        choice,_=decode(target)
        name=controller.catalog[choice]['name']
        if self.trusted[lane]:
            self.source_plans[lane]=actor.serial
            advice['command_intents']=[dict(valid=True,plan_id=actor.serial,
                frame=advice['frame'],command=name,evidence=advice.get('finite_source_reason','EXACT_FINITE_SOURCE_PROGRAM'))]
        else:
            self.source_plans.pop(lane,None)
            actor.invalidate('STUDENT_REJECTED_FINITE_SOURCE')
        return target,advice.get('finite_source_reason','EXACT_FINITE_SOURCE_PROGRAM'),name if self.trusted[lane] else None

    def save_state(self):
        return dict(super().save_state(),finite_source_contract=1,source_query_schedule=self.query_schedule,
                    attack_request_contract=2,attack_requests=self.attack_requests,
                    fresh_query_recovery=self.fresh_query_recovery,fresh_query_recovery_contract=1)

    def restore_state(self,state):
        if (state.get('fresh_query_recovery',False)!=self.fresh_query_recovery
                or (self.fresh_query_recovery and state.get('fresh_query_recovery_contract')!=1)):
            raise ValueError('fresh-query recovery contract mismatch')
        if state.get('finite_source_contract')!=1:raise ValueError('finite-source contract mismatch')
        if state.get('source_query_schedule','legacy_per_frame')!=self.query_schedule:
            raise ValueError('source query schedule mismatch')
        if (state.get('attack_requests',False)!=self.attack_requests
                or (self.attack_requests and state.get('attack_request_contract')!=2)):
            raise ValueError('attack request contract mismatch')
        return super().restore_state(state)

    def report(self):
        return dict(super().report(),adapter='exact_finite_source_plus_two_nodes',
                    raw_hold_fallback=False,training_ready=False,source_query_schedule=self.query_schedule,
                    attack_requests=self.attack_requests,attack_request_scope=ATTACK_SCOPE,
                    fresh_query_recovery=self.fresh_query_recovery,fresh_query_recovery_contract=1)
