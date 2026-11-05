"""Read-only source observer: label admission is not plan execution proof."""
from soku_rl.rl.action63_teacher import Action63DAgger


class ReadOnlyAction63Observer(Action63DAgger):
    """Follow real 1F receipts without fabricating a student command choice.

    ContinuousSourceTeacher reconciles every preceding candidate before it
    resumes Lua. A fresh candidate may wait for its next receipt even when no
    high-level supervision label exists. This never marks it adopted/accepted.
    Node offers still require an explicit resolution or invalidation by caller.
    """

    def begin_decision(self,*args,**kwargs):
        raise RuntimeError('read-only observer cannot route student decisions')

    def _admit_unmapped(self,lane,advice,decision_boundary):
        actor=self.actors[lane]
        if (actor.pending is not None and advice.get('execution_label') is not None
                and advice.get('plan_id')==actor.serial):
            self.counts['observer_candidates_without_fresh_target']+=1
            return dict(advice,observer_continuation='AWAIT_NEXT_REAL_INPUT_RECEIPT')
        return super()._admit_unmapped(lane,advice,decision_boundary)
