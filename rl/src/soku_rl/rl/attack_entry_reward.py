"""Opt-in action-choice cost and native attack-animation entry reward."""
from dataclasses import asdict, dataclass
from math import isfinite


@dataclass(frozen=True)
class AttackEntryRewardConfig:
    attempt_hp: float = 25.
    entry_hp: float = 100.
    scale_hp: float = 10000.

    def __post_init__(self):
        if (any(not isfinite(v) or v < 0 for v in asdict(self).values())
                or self.scale_hp <= 0):
            raise ValueError('finite nonnegative reward units and positive scale required')

    def contract(self):
        return dict(schema='attack_choice_native_entry_v1', **asdict(self),
            entry='accepted input-scope DIRECT player action300..699; unique attack_instance',
            cost='autonomous attack command only; forced continuation excluded',
            rejection_inferred=False)


class AttackEntryReward:
    def __init__(self, config):
        self.config=config
        self.reset()

    def reset(self):
        self.pending_hp=0.
        self.seen=set()
        self.frame=None
        self.segment=None
        self.totals=dict(attempts=0,entries=0,attempt_cost_hp=0.,entry_reward_hp=0.,
            missing_entry_identity=0)

    def decision(self, *, attack, forced):
        if attack and not forced:
            self.pending_hp+=self.config.attempt_hp
            self.totals['attempts']+=1

    def step(self, events, seat, frame, segment):
        if seat not in (0,1):raise ValueError('explicit learner seat required')
        if self.frame is not None and (frame!=self.frame+1 or segment!=self.segment):
            raise RuntimeError('attack entry reward requires consecutive frames and reset')
        cost=self.pending_hp;bonus=0.;entries=[]
        for event in events:
            if event.get('frame')!=frame or event.get('segment')!=segment:
                raise RuntimeError('attack entry reward event frame/segment mismatch')
            action=event.get('action_after')
            if not (event.get('kind')=='ACTION_TRANSITION'
                    and event.get('attacker_seat')==seat and event.get('accepted') is True
                    and event.get('native_input_scope') and event.get('lineage')=='DIRECT'
                    and type(action) is int and 300<=action<700):
                continue
            root=event.get('attack_instance')
            if type(root) is not int or root<=0:
                self.totals['missing_entry_identity']+=1
                continue
            key=(segment,root)
            if key in self.seen:continue
            self.seen.add(key)
            self.totals['entries']+=1
            bonus+=self.config.entry_hp
            entries.append(dict(frame=frame,segment=segment,attack_instance=root,
                action=action,order=event.get('order')))
        self.frame,self.segment=frame,segment
        self.pending_hp=0.
        self.totals['attempt_cost_hp']+=cost
        self.totals['entry_reward_hp']+=bonus
        return dict(attempt_cost_hp=-cost,entry_reward_hp=bonus,
            normalized_reward=(bonus-cost)/self.config.scale_hp,entries=entries)

    def summary(self):
        result=self.totals.copy()
        result['normalized_reward']=(result['entry_reward_hp']-result['attempt_cost_hp'])/self.config.scale_hp
        return result
