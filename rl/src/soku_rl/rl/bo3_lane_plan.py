"""Pure fixed-seat BO3 configuration; no native launch or learning side effects.

validate_config returns immutable lane bindings for an eventual runner. Budgets
count complete matches, not rounds. It does not enforce a live process cap or
certify the native round/forfeit adapter. No opponent outputs become LfO labels.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Lane:
    lane_id: str
    opponent: str
    student_seat: int
    matches: int | None

    @property
    def opponent_seat(self):
        return 1 - self.student_seat

    @property
    def characters(self):
        return (1, 1)  # Marisa student and opponent, native seat order.

    @property
    def opponent_binding(self):
        """Existing factory and explicit argument; caller supplies God package."""
        if self.opponent == 'MarisaGod':
            return ('soku_rl.rl.cross_teaching.OriginalGodPolicy', '01_marisa_main.ai')
        if self.opponent == 'MarisaPassive':
            return ('soku_rl.rl.passive_opponents.PassiveOpponent', 'evasive_keepaway')
        raise ValueError('Unknown opponent')


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f'{name}: exact keys required: {expected}')


def _integer(value, minimum, maximum, name):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{name}: integer in [{minimum}, {maximum}] required')


def validate_config(config, *, require_ready=False):
    """Validate a JSON mapping and return four Lane objects in declared order.

    Preparation permits null initialization and null per-lane quotas. Readiness
    requires an explicit candidate and four positive quotas; it is not permission
    to launch. Seats and role identities remain fixed for the entire run.
    """
    if type(require_ready) is not bool:
        raise TypeError('require_ready must be boolean')
    _keys(config, ('schema', 'initialization', 'max_native', 'rules', 'lanes'), 'config')
    if config['schema'] != 'bo3_fixed_lane_plan_v1':
        raise ValueError('Unsupported schema')
    selected = config['initialization']
    if selected is not None and selected not in ('BC4200', 'PPO1600'):
        raise ValueError('Initialization must be explicit BC4200/PPO1600 candidate or null')
    if require_ready and selected is None:
        raise ValueError('Initialization evidence selection pending')
    _integer(config['max_native'], 1, 4, 'max_native')
    rules = config['rules']
    _keys(rules, ('wins_required', 'round_limit_frames', 'timeout',
                  'hp_lead_timeout_win', 'score_confirmation', 'budget_unit'), 'rules')
    _integer(rules['wins_required'], 2, 2, 'wins_required')
    _integer(rules['round_limit_frames'], 1, 2**31-1, 'round_limit_frames')
    if (rules['timeout'] != 'student_round_forfeit'
            or rules['hp_lead_timeout_win'] is not False
            or rules['score_confirmation'] != 'native_engine_only'
            or rules['budget_unit'] != 'completed_bo3_matches'):
        raise ValueError('Native BO3 round-forfeit and match-budget rules required')
    rows = config['lanes']
    if not isinstance(rows, list) or len(rows) != 4:
        raise ValueError('Exactly four fixed role/seat lanes required')
    lanes = []
    for row in rows:
        _keys(row, ('lane_id', 'opponent', 'student_seat', 'matches'), 'lane')
        _integer(row['student_seat'], 0, 1, 'student_seat')
        role, seat, quota = row['opponent'], row['student_seat'], row['matches']
        if role not in ('MarisaGod', 'MarisaPassive'):
            raise ValueError('Only MarisaGod and zero-attack MarisaPassive supported')
        if row['lane_id'] != f'{role}-P{seat+1}':
            raise ValueError('Lane identity must bind opponent and student seat')
        if quota is not None:
            _integer(quota, 1, 2**31-1, 'matches')
        elif require_ready:
            raise ValueError('Explicit match budget required for every lane')
        lanes.append(Lane(row['lane_id'], role, seat, quota))
    if len({(lane.opponent, lane.student_seat) for lane in lanes}) != 4:
        raise ValueError('Each opponent requires both fixed seats exactly once')
    if any(lane.matches is None for lane in lanes) and any(lane.matches is not None for lane in lanes):
        raise ValueError('Partial match budgets are not allowed')
    return tuple(lanes)
