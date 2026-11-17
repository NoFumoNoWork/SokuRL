"""Process-local RL representation optimization; native reader/capture unchanged."""
from contextlib import contextmanager
import numpy as np


@contextmanager
def fast_runtime(*, verify_observations=128):
    from soku_rl.env.observation import shared_native as shared
    import finetune_event_choice
    old_assemble=shared.assemble_shared
    old_view=finetune_event_choice.native_view
    counts=dict(assembled=0,exact_native_parity=0,feedback_disabled_views=0)

    def assemble(public,native,*,public_frame):
        if (not isinstance(public,np.ndarray) or public.shape!=(shared.PUBLIC_FEATURES,) or
                public.dtype!=np.float32 or not np.isfinite(public).all() or
                type(public_frame) is not int or public_frame<0 or native.world['frame']!=public_frame):
            raise ValueError('Invalid same-frame public/native input')
        shared._validate_alignment(public,native)
        shared.validate_native(native)
        value=shared.SharedFrame(public,shared.sanitize_native(native))
        if counts['exact_native_parity']<verify_observations:
            reference=shared.decode_shared(old_assemble(public,native,public_frame=public_frame),schema=shared.SCHEMA)
            actual=shared.decode_shared(value,schema=shared.SCHEMA)
            if reference.world!=actual.world or reference.players!=actual.players:
                raise RuntimeError('Object transport differs from original encoded native data')
            counts['exact_native_parity']+=1
        counts['assembled']+=1
        return value

    @contextmanager
    def view(*args,**kwargs):
        with old_view(*args,**kwargs) as (raw,base,backend):
            # Feedback snapshots are diagnostic copies, not executor acceptance/control.
            # Native events, CommandExecution.observe, protection and interruptions remain intact.
            base.audit_feedback=False
            for controller in base.controllers:controller.audit_feedback=False
            counts['feedback_disabled_views']+=1
            yield raw,base,backend

    shared.assemble_shared=assemble
    finetune_event_choice.native_view=view
    try:yield counts
    finally:
        shared.assemble_shared=old_assemble
        finetune_event_choice.native_view=old_view
