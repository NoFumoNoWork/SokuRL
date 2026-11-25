"""Pure RL accounting over existing MatchState facts; never controls the engine.

Call observe at frame zero of a fresh match, then at every relevant native
frame/score/round transition. A deadline emits a forfeit REQUEST, not a synthetic
score. The caller must execute the authorized native forfeit, mark its HP-zero
snapshot synthetic, and keep observing until the native score confirms it.
KO observed at or before the deadline has priority. Skipping over the deadline
without a previously observed result is an integration fault, never a loss.
Damage outputs are positive real HP decreases, not total reward or hit labels;
weather remains part of native HP. They exclude forced HP zero and round refill.
"""
from copy import copy
from dataclasses import dataclass

from sokurl_platform.match_state import MatchState


class ContinuityError(ValueError):
    """Missing/inconsistent native evidence; caller must truncate, not score loss."""


@dataclass(frozen=True)
class BO3Config:
    round_limit_frames: int | None = 7200
    wins_required: int = 2
    allow_terminal_double_ko: bool = False
    damage_goal_hp: int | None = None
    spirit_cap_recovery_loss: bool = False

    def __post_init__(self):
        limit = self.round_limit_frames
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError('Round limit must be a positive integer or None')
        if type(self.wins_required) is not int or self.wins_required not in (1, 2):
            raise ValueError('Round episode requires one or two native wins')
        if type(self.allow_terminal_double_ko) is not bool:
            raise ValueError('Terminal double KO requires explicit opt-in')
        if self.damage_goal_hp is not None and (type(self.damage_goal_hp) is not int
                                                 or not 1 <= self.damage_goal_hp <= 10000):
            raise ValueError('Damage goal must be 1..10000 HP or None')
        if type(self.spirit_cap_recovery_loss) is not bool:
            raise ValueError('Spirit-cap recovery loss requires an explicit boolean')


@dataclass(frozen=True)
class BO3Step:
    phase: str
    scores: tuple[int, int]
    events: tuple[str, ...] = ()
    request_forfeit: bool = False
    round_winner: int | None = None
    match_winner: int | None = None
    reason: str | None = None
    damage_dealt: int = 0
    damage_taken: int = 0
    terminated: bool = False
    truncated: bool = False


def passive_opponent_contract():
    """Descriptor of the existing opponent; construction does not import Lua."""
    return dict(factory='soku_rl.rl.passive_opponents.PassiveOpponent',
        profile='evasive_keepaway', character=1, attack_keys=False,
        role='opponent only; no teacher labels', student_seats=[0, 1],
        round_limit_frames=7200, timeout='student loses regardless of HP lead',
        damage='real HP decreases only; forced forfeit HP zero excluded',
        match='native first-to-two; same native match across rounds')


class BO3Accounting:
    """One native match per instance, with transactional validation.

    Native round ID can advance with score while the loser still has zero HP.
    `round_started` waits for that confirmed score AND living fighters in the
    advanced native round. The caller may clear history on that event, but must not
    reset the native game. IPC failure is a truncated match via interrupt().
    No HP-lead winner, inferred score, implicit match restart or synthetic damage.
    """
    def __init__(self, student_seat, config=None):
        if type(student_seat) is not int or student_seat not in (0, 1):
            raise ValueError('Explicit student seat0 or1 required')
        self.student_seat = student_seat
        self.config = BO3Config() if config is None else config
        if not isinstance(self.config, BO3Config):
            raise TypeError('BO3Config required')
        self.last = None
        self.round_start = None
        self.round_start_hp = None
        self.scores = (0, 0)
        self.phase = 'waiting'
        self.pending = None
        self.round_confirmed = False
        self.rounds = []
        self.round_damage_dealt = 0
        self.round_damage_taken = 0
        self.match_winner = None

    def interrupt(self, reason):
        if not isinstance(reason, str) or not reason:
            raise ValueError('Explicit interruption reason required')
        if self.phase == 'finished':
            return BO3Step('finished', self.scores, match_winner=self.match_winner, terminated=True)
        self.phase = 'interrupted'
        return BO3Step(self.phase, self.scores, ('match_interrupted',), reason=reason, truncated=True)

    def observe(self, snapshot, *, synthetic_hp_zero=False, require_terminal=False,
                spirit_cap_recovered=False):
        if not isinstance(snapshot, MatchState):
            raise TypeError('Existing native MatchState required')
        if type(synthetic_hp_zero) is not bool:
            raise TypeError('Explicit boolean synthetic HP provenance required')
        if type(spirit_cap_recovered) is not bool or (spirit_cap_recovered and
                                                      not self.config.spirit_cap_recovery_loss):
            raise ValueError('Unconfigured spirit-cap recovery signal')
        # Rejected observations cannot partially commit a score or damage.
        # Published receipts and the pending settlement are read-only during
        # observation. Only a newly completed round replaces the receipt list.
        proposed = copy(self)
        result = proposed._observe(snapshot, synthetic_hp_zero, spirit_cap_recovered)
        if require_terminal and not result.terminated:
            raise ContinuityError('Native postmatch did not confirm the observed match result')
        self.__dict__.update(proposed.__dict__)
        return result

    def _observe(self, state, synthetic, spirit_cap_recovered):
        if self.phase == 'interrupted':
            raise ContinuityError('Interrupted match cannot be implicitly resumed')
        if any(n < 0 or n > 2 for n in state.scores):
            raise ContinuityError('Native score outside first-to-two bounds')
        if self.last is None:
            if (state.phase != 'battle' or state.frame != 0 or state.scores != (0, 0)
                    or min(state.hp) <= 0 or synthetic):
                raise ContinuityError('Fresh living frame-zero native match required')
            self.last, self.round_start, self.round_start_hp, self.phase = (
                state, state.frame, state.hp, 'battle')
            return BO3Step(self.phase, self.scores, ('match_started', 'round_started'))
        old = self.last
        if state.match != old.match:
            raise ContinuityError('Native match identity changed; no invented reset')
        if state.frame < old.frame or state.round < old.round:
            raise ContinuityError('Native frame/round moved backwards')
        if state == old:
            return BO3Step(self.phase, self.scores, match_winner=self.match_winner,
                           terminated=self.phase == 'finished')
        if self.phase == 'finished':
            if state.scores != self.scores:
                raise ContinuityError('Score changed after match finished')
            self.last = state
            return BO3Step('finished', self.scores, match_winner=self.match_winner, terminated=True)
        new_round = state.round != old.round
        if new_round and state.round != old.round+1:
            raise ContinuityError('Skipped native round transition')
        deltas = tuple(n-o for n,o in zip(state.scores, self.scores))
        terminal_double_ko = (
            self.config.allow_terminal_double_ko and not synthetic and self.phase == 'battle'
            and self.pending is None and new_round and state.phase == 'battle'
            and state.frame == old.frame + 1 and min(old.hp) > 0 and max(state.hp) <= 0
            and deltas == (1, 1) and state.scores.count(self.config.wins_required) == 1
        )
        if deltas not in ((0,0), (1,0), (0,1)) and not terminal_double_ko:
            raise ContinuityError('Non-single native score change; no fabricated tie resolution')
        if synthetic:
            if self.pending is None or self.pending['reason'] not in (
                    'timeout', 'damage_goal', 'spirit_cap_recovered'):
                raise ContinuityError('Forced HP zero requires a pending curriculum forfeit')
            loser = (self.student_seat if self.pending['reason'] in
                     ('timeout', 'spirit_cap_recovered') else 1-self.student_seat)
            if state.hp[loser] > 0:
                raise ContinuityError('Forced HP zero must affect the expected losing seat')
        events, request = [], False
        dealt = taken = 0
        if (not self.round_confirmed and self.pending is None
                and (not new_round or min(state.hp) <= 0)):
            elapsed = state.frame-self.round_start
            limit = self.config.round_limit_frames
            if limit is not None and elapsed > limit:
                raise ContinuityError('Skipped deadline; unknown KO timing cannot be scored')
            if state.phase == 'battle':
                if not synthetic:
                    dealt = max(0, old.hp[1-self.student_seat]-max(0,state.hp[1-self.student_seat]))
                    taken = max(0, old.hp[self.student_seat]-max(0,state.hp[self.student_seat]))
                    self.round_damage_dealt += dealt
                    self.round_damage_taken += taken
                if min(state.hp) <= 0:
                    winner = None if max(state.hp) <= 0 else (0 if state.hp[0] > 0 else 1)
                    self.pending = self._settlement(state, old.round, winner,
                                                    'double_ko' if winner is None else 'ko')
                    events.append('awaiting_native_score')
                elif (self.config.damage_goal_hp is not None
                      and self.round_start_hp[1-self.student_seat] - state.hp[1-self.student_seat]
                      >= self.config.damage_goal_hp):
                    self.pending = self._settlement(state, old.round, self.student_seat, 'damage_goal')
                    request = True
                    events.append('damage_goal_forfeit_requested')
                elif spirit_cap_recovered:
                    self.pending = self._settlement(state, old.round, 1-self.student_seat,
                                                    'spirit_cap_recovered')
                    request = True
                    events.append('spirit_cap_recovery_forfeit_requested')
                elif limit is not None and elapsed == limit:
                    self.pending = self._settlement(state, old.round, 1-self.student_seat, 'timeout')
                    request = True
                    events.append('forfeit_requested')
        winner = None
        reason = self.pending['reason'] if self.pending else None
        if deltas != (0,0):
            if not terminal_double_ko:
                winner = 0 if deltas[0] else 1
            if self.pending is None or self.round_confirmed:
                raise ContinuityError('Native score changed without an observed round result')
            if self.pending['winner'] is not None and winner != self.pending['winner']:
                raise ContinuityError('Native winner contradicts KO/timeout contract')
            self.scores = state.scores
            self.round_confirmed = True
            self.rounds = [*self.rounds, dict(self.pending, winner=winner, scores=self.scores)]
            events.append('round_finished')
            if self.config.wins_required in self.scores:
                self.phase = 'finished'
                self.match_winner = self.scores.index(self.config.wins_required)
                events.append('match_finished')
        if self.phase != 'finished':
            if new_round:
                if not self.round_confirmed:
                    raise ContinuityError('Native round advanced without confirmed score')
            # Native score/round bookkeeping precedes HP refill (r4: frame321,
            # round1, score0:1, HP0:10000). Do not start the next timer at score.
            ready = (self.round_confirmed and self.pending is not None
                     and state.round == self.pending['round']+1
                     and min(state.hp) > 0 and state.phase == 'battle' and not synthetic)
            if ready:
                self.round_start = state.frame
                self.round_start_hp = state.hp
                self.round_damage_dealt = self.round_damage_taken = 0
                self.round_confirmed, self.pending, self.phase = False, None, 'battle'
                events.append('round_started')
            elif self.pending is not None:
                self.phase = 'between_rounds' if self.round_confirmed else 'awaiting_native_score'
            if state.phase != 'battle':
                self.phase = 'interrupted'
                events.append('match_interrupted')
        self.last = state
        return BO3Step(self.phase, self.scores, tuple(events), request, winner, self.match_winner,
            reason, dealt, taken, self.phase == 'finished', self.phase == 'interrupted')

    def _settlement(self, state, round_index, winner, reason):
        # Freeze the actual deadline/KO observation before any forced zero or refill.
        return dict(winner=winner, reason=reason, frame=state.frame, round=round_index,
                    start_frame=self.round_start, duration_frames=state.frame-self.round_start,
                    hp_at_settlement=tuple(max(0, hp) for hp in state.hp),
                    damage_dealt=self.round_damage_dealt, damage_taken=self.round_damage_taken)
