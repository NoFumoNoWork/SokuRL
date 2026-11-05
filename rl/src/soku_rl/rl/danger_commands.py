"""Opt-in observation adapter over the unchanged155/4F command controller."""
import numpy as np
from gymnasium import spaces

from soku_rl.env.observation.shared_native import PUBLIC_FEATURES,SCHEMA,decode_shared
from soku_rl.rl.intent_commands import CommandDecisionView
from soku_rl.rl.danger_tokens import DangerBuilder,DangerLayout,SCHEMA as DANGER_SCHEMA
from soku_rl.env.observation.danger_field import DangerConfig
from soku_rl.rl.combat_context import SCHEMA as COMBAT_SCHEMA, STATE_NAMES


class DangerCommandView(CommandDecisionView):
    def __init__(self,*args,special_slots=16,ordinary_keys=(),danger=None,combat_state=False,current_only=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.danger_layout=DangerLayout(special_slots,DangerConfig(**danger) if danger is not None else DangerConfig(),combat_state,current_only)
        self.builders=[DangerBuilder(self.danger_layout,ordinary_keys) for _ in range(self.num_envs)]
        self.observation_space=spaces.Box(-np.inf,np.inf,(self.danger_layout.width,),np.float32)

    def reset(self):
        for builder in self.builders:builder.reset()
        return super().reset()

    def _encode(self,observations):
        self.current=observations
        return np.stack([b.build(x[:PUBLIC_FEATURES],decode_shared(x,schema=SCHEMA),
            segment=self.venv.reset_infos[i].get('segment',0),control=self.controllers[i].context())
            for i,(b,x) in enumerate(zip(self.builders,observations))])

    def _terminal_observation(self,observation,lane):
        return self.builders[lane].build(observation[:PUBLIC_FEATURES],decode_shared(observation,schema=SCHEMA),
            segment=self.venv.reset_infos[lane].get('segment',0),control=self.terminal_context[lane])

    def observation_contract(self):
        return dict(schema='current_danger_no_objects_v1' if self.danger_layout.current_only else COMBAT_SCHEMA if self.danger_layout.combat_state else DANGER_SCHEMA,width=self.danger_layout.width,
            **(dict(combat_state_features=list(STATE_NAMES),combo_semantics='counter plus victim reaction hint, not a confirmed legal continuation') if self.danger_layout.combat_state else {}),
            special_slots=self.danger_layout.special_slots,danger=self.danger_layout.config.__dict__,
            ordinary_keys=sorted(self.builders[0].ordinary),
            source='existing shared native/public history; source transport NOT compressed by this adapter',
            history_offsets=(0,) if self.danger_layout.current_only else (12,9,6,4,3,2,1,0),own_input_history_frames=0 if self.danger_layout.current_only else 8,
            motion='past sampled positions; pointer/action/age association heuristic; unknown explicitly encoded')
