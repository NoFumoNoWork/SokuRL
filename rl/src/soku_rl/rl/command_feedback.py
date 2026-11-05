"""Diagnostic command outcomes over existing public execution feedback.

Native call observations are temporal evidence, not proof that a particular
command was rejected. This module never grants legality or changes reward.
"""
from copy import deepcopy


class CommandFeedback:
    def __init__(self, attempt_id, command, state):
        self.row = dict(schema='command_feedback_v1', attempt_id=attempt_id,
            command=command, segment=state['segment'], start_frame=state['frame'],
            status='PENDING', reason='INPUT_PROGRAM_ACTIVE', submitted_frames=0,
            closed_by=None, native_calls=[], acceptance_checks=[],
            rejection_proven=False, reward_eligible=False)

    def observe(self, execution, events, seat, state):
        self.row['acceptance_checks'] = deepcopy(execution.acceptance)
        for event in events:
            if (event.get('kind') != 'ACTION_TRANSITION'
                    or event.get('attacker_seat') != seat
                    or event.get('segment') != self.row['segment']
                    or state['segment'] != self.row['segment']
                    or event.get('frame', -1) < self.row['start_frame']
                    or event.get('frame', -1) > state['frame']
                    or execution.player.last_frame is None):
                continue
            # Preserve published fields without upgrading caller/return values
            # into a command-level refusal. The requested target is not present.
            call = {key: deepcopy(event.get(key)) for key in (
                'segment', 'frame', 'order', 'source_address', 'caller',
                'action_before', 'action_after', 'accepted',
                'native_input_scope', 'attack_instance', 'lineage')}
            call.update(attribution='TEMPORAL_ONLY_NOT_COMMAND_PROOF',
                requested_action_available=False)
            if call not in self.row['native_calls']:
                self.row['native_calls'].append(call)
        if execution.accepted:
            self.row.update(status='MATCHED_EXISTING_ACCEPTANCE_CHECK',
                reason='EXISTING_EXECUTOR_INTENT_AND_ROOT_CHECK')
        elif execution.native_action_accepted:
            self.row.update(status='OTHER_OR_UNRESOLVED_NATIVE_ACCEPTANCE',
                reason='NATIVE_ACCEPTANCE_DOES_NOT_PROVE_SELECTED_INTENT')
        self.row['last_observed_frame'] = state['frame']

    def close(self, reason):
        self.row['closed_by'] = reason
        if self.row['status'] == 'PENDING':
            if reason == 'PROGRAM_END':
                self.row['reason'] = 'INPUT_FINISHED_NATIVE_OUTCOME_UNRESOLVED'
            else:
                self.row.update(status='UNKNOWN', reason=reason)

    def snapshot(self, submitted_frames):
        result = deepcopy(self.row)
        result['submitted_frames'] = submitted_frames
        return result
