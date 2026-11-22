"""Opt-in 2F Action65 execution view for the learnable conservative opponent.

This is an executor/observation contract, not a trained policy. The existing
4F TargetCard and Action65 views retain their original cadence and checkpoint.
"""
from soku_rl.rl.factual65_policy import Action65View


class ConservativeAction65View(Action65View):
    def __init__(self, *args, **kwargs):
        if 'frames' in kwargs:
            raise ValueError('Conservative view fixes native decision cadence at 2F')
        super().__init__(*args, frames=2, **kwargs)

    def observation_contract(self):
        return dict(super().observation_contract(), decision_frames=2,
                    schema_variant='conservative_action65_2f_v1',
                    checkpoint_compatible_with_4f=False)
