"""Existing native snapshots -> BO3Accounting; no IPC or engine control.

Pass native currentRound unchanged. It advances at score settlement before HP
refill, as recorded in native-seat0-r4/report.json (frame321, round1, score0:1,
HP0:10000). BO3Accounting waits for both living fighters before round_started.
No animation IDs, inferred round counters, or caller-invented start events.

HumanMatch postmatch is an explicit finish signal: SokuRLBridge publishes phase3
on native score>=2 and latches g_humanFinished. MatchState has no postmatch enum;
only this signal PLUS a valid final score may be converted to battle for final
settlement, and accounting must actually terminate. No Platform changes.
"""
from copy import deepcopy

from sokurl_platform.bridge_shared import RawFrameState
from sokurl_platform.human_session import HumanMatchSnapshot
from sokurl_platform.match_state import MatchState
from .bo3_contract import BO3Accounting, ContinuityError


class NativeBO3Adapter:
    """observe(status, raw, synthetic_hp_zero=False) -> BO3Step.

    Inputs must describe one frame/segment/scene/round. A mixed snapshot is an
    error with no state mutation. Synthetic HP zero is only the student's
    previously requested timeout forfeit; opponent fixture forfeits are not
    combat wins and need separate explicit test accounting, never false damage.
    """
    def __init__(self, student_seat, config=None):
        self.accounting = BO3Accounting(student_seat, config)
        self.last_diagnostic = None

    def observe(self, status, raw, *, synthetic_hp_zero=False):
        if not isinstance(status, HumanMatchSnapshot) or not isinstance(raw, RawFrameState):
            raise TypeError('Existing HumanMatchSnapshot and RawFrameState required')
        if type(synthetic_hp_zero) is not bool:
            raise TypeError('Explicit synthetic HP provenance required')
        if (status.match != int(raw.segmentId) or status.frame != int(raw.frameId)
                or status.scene != int(raw.sceneId) or status.round != int(raw.roundId)):
            raise ContinuityError('HumanMatch and raw snapshots are not aligned; reacquire, do not score')
        if status.phase not in ('battle', 'postmatch', 'menu', 'loading'):
            raise ContinuityError('Unknown native lifecycle phase')
        if status.phase in ('battle', 'postmatch') and (status.scene != 5 or int(raw.battleMode) != 3):
            raise ContinuityError('Native BO3 adapter requires VSPLAYER battle scene')
        postmatch = status.phase == 'postmatch'
        if postmatch and status.scores not in ((2, 0), (2, 1), (0, 2), (1, 2)):
            raise ContinuityError('Postmatch without native first-to-two score')
        state = MatchState(status.match, status.round, status.frame, status.scores,
                           (int(raw.p1.hp), int(raw.p2.hp)),
                           'battle' if postmatch else status.phase)
        if self.accounting.last is None and status.round != 0:
            raise ContinuityError('Fresh native round zero required')
        book = deepcopy(self.accounting)
        step = book.observe(state, synthetic_hp_zero=synthetic_hp_zero)
        if postmatch and not step.terminated:
            raise ContinuityError('Native postmatch did not confirm the observed match result')
        self.accounting = book
        self.last_diagnostic = dict(match=status.match, frame=status.frame,
            native_round=status.round, lifecycle_phase=status.phase)
        return step

    def interrupt(self, reason):
        """Transport failure truncates; it never invents a score or match loss."""
        return self.accounting.interrupt(reason)
