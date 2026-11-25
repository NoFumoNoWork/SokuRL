"""Opt-in BO3 result rewards, separate from HP rewards and existing trainers.

All coefficients are REQUIRED HP-unit values; no experiment defaults selected.
Round timeout is charged once on native-confirmed round_finished, not on the
forfeit request/ack/HP patch. Match reward is charged once at native two wins.
The final timeout and match loss are additive, deliberately exposed separately.

This does not implement HP shaping: BO3Step.damage_* counts positive decreases
and is NOT the inherited signed net-HP reward (which also includes healing).
The future runner must independently exclude native refill and synthetic HP0
from its HP term and use the same scale. Never feed forced HP0 as real damage.
"""
from dataclasses import dataclass
from math import isfinite

from .bo3_contract import BO3Step


@dataclass(frozen=True)
class BO3ResultRewardConfig:
    round_forfeit_hp: float
    match_win_hp: float
    match_loss_hp: float
    scale_hp: float

    def __post_init__(self):
        if any(type(x) not in (int, float) or not isfinite(x) for x in (
                self.round_forfeit_hp, self.match_win_hp, self.match_loss_hp, self.scale_hp)):
            raise ValueError('Explicit finite numeric HP-unit coefficients required')
        if (self.round_forfeit_hp > 0 or self.match_win_hp < 0
                or self.match_loss_hp > 0 or self.scale_hp <= 0):
            raise ValueError('Forfeit/loss nonpositive, win nonnegative, scale positive required')


@dataclass(frozen=True)
class BO3ResultRewardParts:
    round_forfeit_hp: float
    match_terminal_hp: float
    reward: float


class BO3ResultReward:
    """One ledger per native match. step(BO3Step) returns result-only parts.

    Consume accounting steps chronologically. Duplicate confirmed results pay
    zero; skipped/conflicting scores raise before mutation. Create a new ledger
    for a new match (BO3Step itself carries no native match identifier).
    Zero coefficients explicitly disable their terms. To penalize a forfeit
    numerically, choose a strictly negative round_forfeit_hp, not merely zero.
    """
    def __init__(self, student_seat, config, *, wins_required=2):
        if type(student_seat) is not int or student_seat not in (0, 1):
            raise ValueError('Explicit student seat required')
        if not isinstance(config, BO3ResultRewardConfig):
            raise TypeError('Explicit BO3ResultRewardConfig required')
        if type(wins_required) is not int or wins_required not in (1, 2):
            raise ValueError('Round episode requires one or two native wins')
        self.student_seat, self.config = student_seat, config
        self.wins_required = wins_required
        self.scores = (0, 0)
        self.seen = {}

    def step(self, step):
        if not isinstance(step, BO3Step):
            raise TypeError('BO3Step required')
        zero = BO3ResultRewardParts(0., 0., 0.)
        round_end = 'round_finished' in step.events
        match_end = 'match_finished' in step.events
        if match_end and not round_end:
            raise ValueError('Match result requires its confirmed final round')
        if not round_end:
            if step.scores != self.scores:
                raise ValueError('Score changed without confirmed round event')
            return zero  # Includes request, polling, refill and IPC truncation.
        scores = step.scores
        if (type(scores) is not tuple or len(scores) != 2
                or any(type(x) is not int or not 0 <= x <= 2 for x in scores)
                or step.reason not in ('ko', 'double_ko', 'timeout', 'damage_goal',
                                       'spirit_cap_recovered')):
            raise ValueError('Validated native score, round winner and reason required')
        terminal_double_ko = (step.round_winner is None and step.reason == 'double_ko'
                              and match_end and scores.count(2) == 1)
        if not terminal_double_ko and (type(step.round_winner) is not int or step.round_winner not in (0, 1)):
            raise ValueError('Validated native score, round winner and reason required')
        signature = (step.round_winner, step.reason, match_end, step.match_winner,
                     step.terminated, step.truncated)
        if scores in self.seen:
            if scores != self.scores or self.seen[scores] != signature:
                raise ValueError('Out-of-order or conflicting repeated result')
            return zero
        delta = tuple(n-o for n, o in zip(scores, self.scores))
        expected = (1, 1) if terminal_double_ko else tuple(int(seat == step.round_winner) for seat in (0, 1))
        if max(self.scores) == self.wins_required or delta != expected:
            raise ValueError('Exactly one chronological native score increment required')
        winner = scores.index(2) if terminal_double_ko else step.round_winner
        final = scores[winner] == self.wins_required
        if (match_end != final or step.terminated != final
                or (final and (step.truncated or step.match_winner != winner))
                or (not final and step.match_winner is not None)):
            raise ValueError('Match terminal requires native first-to-two result')
        if step.reason in ('timeout', 'spirit_cap_recovered') and step.round_winner == self.student_seat:
            raise ValueError('Curriculum forfeit must lose the student round')
        if step.reason == 'damage_goal' and step.round_winner != self.student_seat:
            raise ValueError('Damage goal forfeits the opponent round')
        cfg = self.config
        penalty = cfg.round_forfeit_hp if step.reason in ('timeout', 'spirit_cap_recovered') else 0.
        terminal = (cfg.match_win_hp if step.match_winner == self.student_seat
                    else cfg.match_loss_hp) if final else 0.
        result = BO3ResultRewardParts(penalty, terminal, (penalty+terminal)/cfg.scale_hp)
        if not isfinite(result.reward):
            raise ValueError('Normalized result reward must remain finite')
        self.scores = scores
        self.seen[scores] = signature
        return result
