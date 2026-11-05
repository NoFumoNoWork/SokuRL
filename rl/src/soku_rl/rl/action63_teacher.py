"""Intent projection over the existing stateful source teacher, not takeover."""
import copy
import re
from types import SimpleNamespace
from soku_rl.policy.action63 import ACTIONS,INDEX,character_mask
from soku_rl.policy.god.command_intents import intent_catalog
from soku_rl.rl.source_dagger import SourceDAgger
from soku_rl.rl.node_commands import resolve_student_command,command_for_branch
from soku_rl.env.observation.shared_native import decode_shared,SCHEMA
from soku_rl.rl.storage import PackedObservation
from soku_rl.rl.source_training import actor_hash,critic_state,tree_equal

LEGACY=intent_catalog();OLD={e['name']:i*4 for i,e in enumerate(LEGACY)}


def project_target(target,character):
    if target is None:return None,'NO_TRUSTED_SOURCE_TARGET'
    if type(target) is not int or not 0<=target<len(LEGACY)*4:
        raise ValueError('Malformed legacy teacher target')
    name=LEGACY[target//4]['name']
    if target%4:return None,'NONZERO_TEACHER_DELAY'
    match=re.fullmatch(r'tap([1-9][ABCD])',name)
    projected=match[1] if match else name
    dash=re.fullmatch(r'tap6D([ABC])',name)
    if dash:projected='66'+dash[1]
    if projected not in INDEX:return None,'NO_EXACT_RETAINED_OPERATION_OR_FIXED_HOLD_DURATION'
    index=INDEX[projected]
    if not character_mask(character)[index]:return None,'TEACHER_CHARACTER_MASK'
    return index,'SOURCE_OPERATION_INTENT_PROJECTION' if match or dash else 'RETAINED_SOURCE_INTENT'


def forward_dash_attack_target(advice,actor):
    """Source-proven forward+D+attack intent, not identical input timing."""
    calls=advice.get('source_calls',())
    if (advice.get('execution_label') is None or actor.pending is None or not calls
            or any(c['frame']!=advice['frame'] or c['plan_id']!=actor.serial
                   or c.get('reason')=='UNTRUSTED_SOURCE_QUERY' for c in calls)):
        return None
    ops=[c for c in calls if c['helper'] not in ('key_reset','key_resetEX')]
    if len(ops)!=2 or calls[-1] is not ops[-1]:return None
    direction,attack=ops
    facing=attack.get('facing')
    if (facing not in (-1,1) or direction.get('facing')!=facing
            or direction['helper']!='key_on'
            or direction['arguments']!=[3 if facing==1 else 2]
            or attack['helper']!='key_event2'
            or attack['arguments'] not in ([7,4],[7,5],[7,6])
            or not attack.get('valid')):return None
    name='tap6D'+'ABC'[attack['arguments'][1]-4]
    choice=attack.get('choice')
    if (type(choice) is not int or not 0<=choice<len(LEGACY)
            or LEGACY[choice]['name']!=name):return None
    return choice*4


def source_operation_target(advice,actor):
    """Project current, source-proven operations; never infer a future helper."""
    from sokurl_platform.command_input import DIRECTIONS
    from soku_rl.env.encoding import decode_action
    calls=advice.get('source_calls',())
    if (advice.get('execution_label') is None or actor.pending is None or not calls
            or any(c['frame']!=advice['frame'] or c['plan_id']!=actor.serial
                   or c.get('reason')=='UNTRUSTED_SOURCE_QUERY' for c in calls)):
        return None
    # A full reset erases preceding input writes, not arbitrary helper effects.
    allowed={'key_reset','key_resetEX','key_on','key_off','key_event','key_event2'}
    last_reset=max((i for i,c in enumerate(calls) if c['helper']=='key_reset'),default=-1)
    if last_reset>=0 and any(c['helper'] not in allowed for c in calls[:last_reset]):return None
    tail=calls[last_reset+1:]
    ops=[c for c in tail if c['helper'] not in ('key_reset','key_resetEX')]
    if len(ops)==1 and ops[0]['helper'] in ('lvr44','lvr66'):
        call=ops[0];choice=call.get('choice')
        if (calls[-1] is call and call.get('valid') and type(choice) is int
                and 0<=choice<len(LEGACY) and LEGACY[choice]['name'] in ('44','66')):
            return choice*4,'SOURCE_CLEARED_DOUBLE_TAP_INTENT'
        return None
    for call in ops:
        if (call['helper'] not in ('key_on','key_off','key_event') or len(call['arguments'])!=1
                or call['arguments'][0] not in (0,1,2,3,7,10,11,12,13)):
            return None
        if call['helper']=='key_event' and call['arguments']!=[7]:return None
    facing=calls[-1]['facing']
    if facing not in (-1,1):return None
    keys=decode_action(actor.interface.command(advice['execution_label'])).inputs
    x,y,*buttons=keys
    if any(buttons[i] for i in (0,1,2,4,5)):return None
    direction=next((d for d,axes in DIRECTIONS.items() if axes==(x*facing,y)),None)
    if direction is None:return None
    # Bare D has no Action63 equivalent; do not guess an evade direction.
    name=str(direction)+('D' if buttons[3] else 'move')
    if name not in OLD or name not in INDEX:return None
    if not ops and name!='5move':return None
    if ops and not any(c['helper']=='key_on' for c in ops) and name!='5move':return None
    return OLD[name],'SOURCE_CURRENT_OPERATION_INTENT_NOT_FIXED4F_DURATION'


class Action63DAgger(SourceDAgger):
    def create_actor(self,*args,**kwargs):
        kwargs['known_nil_typo']=True
        return super().create_actor(*args,**kwargs)

    def _admit(self,lane,advice,decision_boundary):
        if self.attack_requests and self.is_decision_boundary(advice['frame'],decision_boundary):
            target=forward_dash_attack_target(advice,self.actors[lane])
            if target is not None:
                return dict(advice,finite_source_target=target,
                    finite_source_reason='SOURCE_FORWARD_DASH_ATTACK_INTENT',
                    teacher_target_scope='operation_intent_not_identical_input_or_native_acceptance')
            operation=source_operation_target(advice,self.actors[lane])
            if operation is not None:
                target,reason=operation
                return dict(advice,finite_source_target=target,finite_source_reason=reason,
                    teacher_target_scope='current_operation_intent_not_fixed_duration_or_native_acceptance')
        return super()._admit(lane,advice,decision_boundary)

    def __init__(self,*args,attack_bc_weight=1.,reaction_bc_weight=1.,**kwargs):
        import math
        values=(float(attack_bc_weight),float(reaction_bc_weight))
        if any(not math.isfinite(v) or not 1<=v<=100 for v in values):
            raise ValueError('teacher BC multipliers must be finite within1..100')
        self.bc_weighting=dict(version=1,attack=values[0],reaction=values[1],combine='max',
            gradient_clip_scaling='mean_sample_weight_PPO_unchanged',
            reaction_scope='native_action_50_to_199_including_guard_tech_wakeup')
        kwargs.setdefault('bc_schedule','fresh_once')
        super().__init__(*args,**kwargs)

    def bc_sample_weights(self,rows):
        if self.bc_weighting['attack']==self.bc_weighting['reaction']==1.:
            return None
        weights=[]
        for row in rows:
            context=row['context'];action=row['action']
            if (context.get('valid') is not True or context.get('teacher_action')!=action
                    or type(action) is not int or not 0<=action<63
                    or type(context.get('own_action')) is not int):
                raise ValueError('trusted Action63 context required for weighted supervision')
            attack=action<44
            reaction=50<=context['own_action']<200
            weights.append(max(self.bc_weighting['attack'] if attack else 1.,
                self.bc_weighting['reaction'] if reaction else 1.))
        return weights

    def save_state(self):
        from soku_rl.policy.action63 import contract
        return dict(super().save_state(),action63_contract=contract(),bc_weighting=self.bc_weighting.copy(),
                    source_label_compatibility=3)

    def restore_state(self,state):
        from soku_rl.policy.action63 import contract
        if state.get('action63_contract')!=contract():raise ValueError('Action63 supervision contract mismatch')
        if state.get('source_label_compatibility')!=3:
            raise ValueError('Action63 source label compatibility mismatch; explicit warmstart required')
        saved=state.get('bc_weighting')
        if saved is None and self.bc_weighting['attack']==self.bc_weighting['reaction']==1.:
            saved=self.bc_weighting
        if saved!=self.bc_weighting:raise ValueError('Action63 BC weighting contract mismatch')
        return super().restore_state(state)

    def begin_decision(self,view,actions,observations):
        for lane,student in enumerate(actions):
            if lane not in self.actors:self._start(view,lane)
            controller=view.controllers[lane];actor=self.actors[lane];advice=self.advice[lane]
            native=decode_shared(view.current[lane],schema=SCHEMA)
            if advice['frame']!=int(native.world['frame']):raise ValueError('Stale Action63 teacher state')
            if controller.attack_busy:
                self.counts['forced_attack_continuations']+=1
                offer=advice.get('node_offer')
                if offer is not None:
                    waiting=actor.waiting_node
                    if (waiting is None or waiting['token']!=offer['token']
                            or waiting['frame']!=advice['frame']):
                        raise ValueError('Stale protected Action63 source node')
                    # No autonomous choice exists while the executor owns input.
                    # Discard only this unexecuted plan, not calculation memory.
                    reason='PROTECTED_ATTACK_SOURCE_NODE'
                    actor.invalidate(reason)
                    self.advice[lane]=actor.result(None,reason)
                    self.trusted[lane]=False
                    self.source_plans.pop(lane,None)
                    self.counts['protected_source_node_rejections']+=1
                    self.reasons[reason]+=1
                    self._log('action63-protected-nodes.jsonl',dict(lane=lane,
                        episode=self.episodes[lane],frame=advice['frame'],
                        reason=reason,node_offer=copy.deepcopy(offer),
                        valid=False,teacher_action=None,actor_source='forced_continuation'))
                continue
            student=int(student);name=ACTIONS[student]
            # Exact legacy correspondence can reconcile input progress. New
            # finite holds/dash attacks have no fabricated legacy action number.
            old_student=OLD.get(name)
            proxy=SimpleNamespace(catalog=LEGACY,execution=controller.execution)
            offer=advice.get('node_offer');followed=None;old_target=None
            if offer is not None:
                if old_student is not None:
                    routed=resolve_student_command(actor,offer,old_student,self.compiler,policy_boundary=True)
                    old_target=routed['teacher_action'];followed=routed['followed_choice']
                    self.advice[lane]=routed['plan_result']
                else:
                    old_target,_=command_for_branch(offer,offer['recommendation'],self.compiler,policy_boundary=True)
                    self.advice[lane]=actor.resolve_node(offer['token'],'UNMAPPED_STUDENT_COMMAND')
                self.trusted[lane]=followed is not None and actor.pending is not None
            elif old_student is not None:
                old_target,_,followed=self._route_non_node(lane,advice,old_student,proxy)
            else:
                old_target=advice.get('finite_source_target')
                actor.invalidate('STUDENT_ACTION63_OUTSIDE_SOURCE_PROGRAM');self.trusted[lane]=False
            target,reason=project_target(old_target,int(native.players[0]['char']))
            row=dict(lane=lane,episode=self.episodes[lane],frame=int(native.world['frame']),
                seat=int(view.venv.players[lane]),student_action=student,teacher_action=target,
                actor_source='student',label_source='STUDENT_STATE_DAGGER',valid=target is not None,
                reason=reason,teacher_source_action=old_target,teacher_source_calls=copy.deepcopy(advice.get('source_calls',[])),
                teacher_node=copy.deepcopy(offer),source_reason=advice.get('finite_source_reason',advice.get('reason')),
                own_action=int(native.players[0]['act']),enemy_action=int(native.players[1]['act']),
                own_hitstop=int(native.players[0]['hitstop']),native_verified=False,
                label_scope='OPERATION_INTENT_NOT_IDENTICAL_KEY_TIMING_OR_ACCEPTANCE')
            self.counts['decision_queries']+=1
            if len(self.probes)<self.probe_capacity:self.probes.append(PackedObservation.pack(observations[lane]))
            if target is not None:
                row['teacher_command']=ACTIONS[target]
                self.samples.append(dict(observation=PackedObservation.pack(observations[lane]),action=target,context=row.copy()))
                self.counts['valid_labels']+=1
                self.counts['attack_labels']+=int(target<44)
                self.counts['student_matches']+=int(student==target)
            else:self.reasons[reason]+=1
            self._log('action63-decisions.jsonl',row)

    def finish_rollout(self,model,bc,before):
        if model.action_space.n!=63:raise ValueError('Action63 model required')
        branch=getattr(model.policy,'state_branch',None)
        branch_before=copy.deepcopy(branch.state_dict()) if branch is not None else None
        critic=critic_state(model.policy);adam=copy.deepcopy(model.policy.optimizer.state_dict())
        actor=actor_hash(model.policy)
        for row in self.samples:
            if not 0<=row['action']<63 or row['observation'].unpack().shape!=(1481,):
                raise ValueError('Bad Action63 teacher row')
        result=super().finish_rollout(model,bc,before)
        if not tree_equal(critic,critic_state(model.policy)) or not tree_equal(adam,model.policy.optimizer.state_dict()):
            raise RuntimeError('ActorBC changed exclusive critic or PPO optimizer state')
        result['bc_actor_changed']=actor_hash(model.policy)!=actor
        if branch is not None:result['bc_state_branch_changed']=not tree_equal(branch_before,branch.state_dict())
        if hasattr(self,'cycle_start_actor'):
            result['ppo_actor_changed']=actor!=self.cycle_start_actor
            result['ppo_critic_changed']=not tree_equal(critic,self.cycle_start_critic)
        return result
