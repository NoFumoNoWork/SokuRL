"""Local two-process sampler probe for the Marisa God-to-passive curriculum."""
class OpponentPair:
    """One instance per match in the reader process, including frame zero."""

    def __init__(self, actor_seed, opponent_seat, policies):
        from soku_rl.env.observation.shared_native import sanitize_native

        if opponent_seat not in (0, 1):
            raise ValueError("Invalid opponent seat")
        self.seat = opponent_seat
        self.sanitize = sanitize_native
        from soku_rl.policy.god.runtime import GodActor
        from soku_rl.policy.god.shared_native import SharedNativeAPI
        god, passive = policies
        # Each GodActor has its own Lua coroutine, SharedNativeAPI and RNG.
        # The parent retains phase accounting. Standalone style reports are
        # unused in this curriculum, so only the actual Lua runners are needed.
        self.god = GodActor(god,actor_seed,api_type=SharedNativeAPI)
        self.passive = GodActor(passive,actor_seed,api_type=SharedNativeAPI)

    def commands(self, native):
        current = self.sanitize(native[self.seat])
        return self.god.act_observation(current), self.passive.act_observation(current)


class _Candidate:
    """Supply one precomputed command to the original local phase selector."""

    def __init__(self, pair, index):
        self.pair = pair
        self.index = index

    def act(self, observation):
        return self.pair.take(self.index, observation)


class _Inbox:
    def __init__(self, actor, receive, verify):
        from soku_rl.env.observation.shared_native import SCHEMA, decode_shared
        from soku_rl.rl.cross_teaching import NativeTeacherInput

        self.receive = receive
        self.reference = (actor.god, actor.passive) if verify else None
        self.decode, self.schema = decode_shared, SCHEMA
        self.wrap = NativeTeacherInput
        self.frames = 0
        self.pending = None

    def take(self, index, observation):
        if index == 0:
            frame = int(self.decode(observation, schema=self.schema).world["frame"])
            if self.pending is not None or frame != self.frames:
                raise RuntimeError(f"Nonconsecutive opponent input {frame}, expected {self.frames}")
            god, passive = self.receive(frame)
            result, self.pending = self.wrap(god), self.wrap(passive)
        else:
            if self.pending is None:
                raise RuntimeError("Passive command requested before God command")
            result, self.pending = self.pending, None
        if self.reference is not None:
            expected = self.reference[index].act(observation)
            if result != expected:
                raise RuntimeError(f"Opponent mismatch at frame {self.frames}, AI {index}: "
                                   f"{result.command} != {expected.command}")
        self.frames += index
        return result


def bind(actor, receive, verify=False):
    """Bind one newly reset actor. receive(frame) returns two encoded integers."""
    if actor.rounds or isinstance(actor.god, _Candidate):
        raise RuntimeError("Bind the opponent exactly once before its first frame")
    inbox = _Inbox(actor, receive, verify)
    actor.god, actor.passive = _Candidate(inbox, 0), _Candidate(inbox, 1)
    return inbox
