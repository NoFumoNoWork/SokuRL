"""Opt-in two-node student-owned rollout; no teacher action replacement.

Uses opt-in input-proof v2; native acceptance still requires parser evidence.
Only current 4F node offers produce labels. Other source operations are masked.
"""
import copy
import json

from soku_rl.env.encoding import encode_action
from soku_rl.env.observation.shared_native import SCHEMA, decode_shared
from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.policy.god.native_feedback import NativeTeacherFeedback
from soku_rl.policy.god.node_following import NodeFollowingTeacher
from soku_rl.rl.delayed_commands import decode
from soku_rl.rl.node_commands import resolve_student_command
from soku_rl.rl.shadow_dagger import ShadowDAgger
from soku_rl.rl.storage import PackedObservation


class NodeDAgger(ShadowDAgger):
    """Exact branch routing with inherited bounded post-PPO data aggregation.

    No training entry enables this adapter. Native readiness is not inferred
    from label counts or generic acceptance; the existing training gate stays.
    """
    actual_policy_boundaries=False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compiler = SourceCommandCompiler(self.package)

    def _start(self, view, lane):
        value = view.current[lane]
        native = decode_shared(value, schema=SCHEMA)
        if native.world['frame'] != 0 or native.players[0]['char'] != 1:
            raise ValueError('node teacher requires actual Marisa frame zero')
        self.episodes[lane] += 1
        actor = self.create_actor(self.package, self.spec['script'],
            self.seed + 1009*lane + 7919*self.episodes[lane], self.interface,
            initial_action=self.interface.action(encode_action((0,)*8)),
            instruction_limit=self.spec['instruction_limit'], allow_hitstop_replan=True,
            input_proof_version=2)
        self.actors[lane] = actor
        self.trusted[lane] = False
        self.joins[lane] = NativeTeacherFeedback(self.interface, view.venv.players[lane],
            view.venv.reset_infos[lane]['segment'], initial_facing=int(native.players[0]['dir']),proof_version=2)
        self.advice[lane] = self._admit(lane, actor.query(value, schema=SCHEMA,
            trusted_boundary=True, legal_actions=self.mask), True)

    def create_actor(self,*args,**kwargs):
        return NodeFollowingTeacher(*args,**kwargs)

    def _route_non_node(self,lane,advice,student,controller):
        actor=self.actors[lane]
        command,_=decode(student)
        keep=bool(self.trusted[lane] and actor.pending is not None
                  and controller.execution is not None and controller.catalog[command]['kind']=='continue')
        if actor.pending is not None and not keep:actor.invalidate('STUDENT_CHANGED_NODE_PLAN')
        self.trusted[lane]=keep
        return None,advice['reason'],None

    def query_boundary(self,receipt,boundary,native):
        if receipt.proof_version!=2:raise ValueError('node consumer requires input-proof v2')
        return bool(boundary and receipt.sample_verified and not receipt.scope_conflict
                    and not receipt.interrupted)

    def query_boundary_in_view(self,view,receipt,boundary,native):
        return self.query_boundary(receipt,boundary,native)

    def is_decision_boundary(self,frame,supplied):
        return bool(supplied and (self.actual_policy_boundaries or frame%4==0))

    def _admit(self, lane, advice, decision_boundary):
        actor = self.actors[lane]
        current = actor.api.observation
        self._log('node-source-evaluations.jsonl', dict(lane=lane, episode=self.episodes[lane],
            frame=advice['frame'], plan_id=advice['plan_id'], reason=advice['reason'],
            source=advice.get('source'), intent=advice.get('intent'), detail=advice.get('detail'),
            decision_boundary=bool(decision_boundary), node_offer=advice.get('node_offer'),
            own_action=int(current.players[0]['act']), enemy_action=int(current.players[1]['act']),
            own_hitstop=int(current.players[0]['hitstop'])))
        if advice.get('node_offer') is not None:
            self.counts['source_node_offers'] += 1
            if not self.is_decision_boundary(advice['frame'],decision_boundary):
                actor.invalidate('OFFGRID_SOURCE_NODE')
                self.trusted[lane] = False
                self.reasons['OFFGRID_SOURCE_NODE'] += 1
                return actor.result(None, 'OFFGRID_SOURCE_NODE')
            return advice
        # A pending source operation may progress only if it belongs to the
        # selected node and every actual input receipt still matches that plan.
        active = actor.active_node
        followed = bool(self.trusted[lane] and active is not None
                        and active['plan_id'] == actor.serial and actor.pending is not None)
        if actor.pending is not None and not followed:
            actor.invalidate('UNREVIEWED_SOURCE_OPERATION')
            self.reasons['UNREVIEWED_SOURCE_OPERATION'] += 1
            advice = actor.result(None, 'UNREVIEWED_SOURCE_OPERATION')
        if actor.pending is None:
            self.trusted[lane] = False
        return advice

    def begin_decision(self, view, actions, observations):
        for lane, student in enumerate(actions):
            if lane not in self.actors:
                self._start(view, lane)
            actor = self.actors[lane]
            advice = self.advice[lane]
            native = decode_shared(view.current[lane], schema=SCHEMA)
            if advice['frame'] != int(native.world['frame']):
                raise ValueError('stale pre-decision teacher observation')
            student = int(student)
            target = None
            reason = advice['reason']
            followed = None
            offer = advice.get('node_offer')
            if offer is not None:
                routed = resolve_student_command(actor, offer, student, self.compiler,
                    policy_boundary=self.actual_policy_boundaries)
                target, reason = routed['teacher_action'], routed['label_reason']
                followed = routed['followed_choice']
                self.advice[lane] = routed['plan_result']
                self.trusted[lane] = followed is not None and actor.pending is not None
                if self.trusted[lane]:
                    # This describes the actually followed source branch, not
                    # the immutable original-recommendation BC target.
                    self.advice[lane]['command_intents']=[dict(valid=True,
                        plan_id=actor.serial,frame=int(native.world['frame']),
                        command=followed,evidence='EXACT_SOURCE_NODE_PROGRAM')]
                self.counts['source_node_resolutions'] += 1
            else:
                target,reason,followed=self._route_non_node(lane,advice,student,view.controllers[lane])
            row = dict(lane=lane, episode=self.episodes[lane], frame=int(native.world['frame']),
                seat=int(view.venv.players[lane]), student_action=student,
                teacher_action=target, valid=target is not None, reason=reason,
                actor_source='student', label_source=self.label_source,
                teacher_node=copy.deepcopy(offer), followed_choice=followed,
                teacher_source_calls=copy.deepcopy(advice.get('source_calls',[])),
                teacher_target_scope=advice.get('teacher_target_scope'),
                policy_boundary_contract='actual_vecenv_decision_v1' if self.actual_policy_boundaries else None,
                own_action=int(native.players[0]['act']),enemy_action=int(native.players[1]['act']),
                own_hitstop=int(native.players[0]['hitstop']),
                teacher_plan_trusted=self.trusted[lane], native_verified=False)
            self.counts['decision_queries'] += 1
            if len(self.probes) < self.probe_capacity:
                self.probes.append(PackedObservation.pack(observations[lane]))
            if target is not None:
                command, _ = decode(target)
                row['teacher_command'] = view.controllers[lane].catalog[command]['name']
                self.samples.append(dict(observation=PackedObservation.pack(observations[lane]),
                                         action=target, context=row.copy()))
                self.counts['valid_labels'] += 1
                self.counts['attack_labels'] += int(row['teacher_command'][-1:] in 'ABC')
                self.counts['student_matches'] += int(student == target)
                self.counts['student_alternative_branch'] += int(followed is not None and student != target)
            else:
                self.reasons[reason] += 1
            self._log('node-decisions.jsonl', row)

    def _log(self, name, row):
        if self.out is not None:
            with (self.out/name).open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row)+'\n')

    def observe(self, view, lane, previous, following, done, info):
        actor = self.actors[lane]
        native = decode_shared(following, schema=SCHEMA)
        submitted = int(view.last_primitive_actions[lane])
        expected = None if actor.pending is None else actor.pending['candidate']
        receipt, boundary, evidence = self.joins[lane].observe(int(native.world['frame']),
            info.get('native_combat_events', ()), submitted, actor, native)
        self.counts['native_frames'] += 1
        self.counts['consumed_frames'] += int(receipt.consumed)
        self.counts['acquired_frames'] += int(receipt.sample_verified)
        self.counts['accepted_frames'] += int(receipt.accepted)
        self.counts['intent_matched_frames'] += int(evidence.get('intent_status') == 'MATCHED')
        if not actor.input_progress_proven(receipt) or receipt.interrupted or submitted != expected:
            self.trusted[lane] = False
        if evidence.get('intent_status')=='MISMATCH':
            self.trusted[lane]=False
            actor.invalidate('NATIVE_INTENT_MISMATCH')
        advice = actor.query(following, schema=SCHEMA, receipt=receipt, terminal=bool(done),
            trusted_boundary=self.query_boundary_in_view(view,receipt, boundary, native), legal_actions=self.mask)
        self.advice[lane] = self._admit(lane, advice, view.supervision_boundary)
        self._log('node-frames.jsonl', dict(lane=lane, episode=self.episodes[lane],
            frame=int(native.world['frame'])-1, student_primitive=submitted,
            expected_primitive=expected, receipt=vars(receipt), evidence=evidence,
            teacher_reason=self.advice[lane]['reason'], actor_source='student'))
        if done:
            self.closed.append(dict(lane=lane, episode=self.episodes[lane], report=actor.report()))
            del self.actors[lane]
            self.counts['episode_resets'] += 1

    def report(self):
        return dict(super().report(), adapter='two_node_student_rollout_opt_in',
                    intended_native_acceptance='NOT_ESTABLISHED_BY_THIS_ADAPTER',
                    teacher_controls_game=False, training_ready=False,input_proof_version=2)

    def save_state(self):
        return dict(super().save_state(),node_input_proof_version=2)

    def restore_state(self,state):
        if state.get('node_input_proof_version')!=2:
            raise ValueError('node input-proof contract mismatch')
        return super().restore_state(state)
