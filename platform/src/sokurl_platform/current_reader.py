"""Existing native reader with explicit exclusion of private future deck order.

Matches SharedCurrentReader used by RL and CompactClient's deck redaction.
The twenty zeros are schema padding, never a measured card deck. Current hand,
card cost and all other declared fields retain NativeReader's real readouts.
"""
from .native_reader import PrivilegedReader


class CurrentReader(PrivilegedReader):
    def deck(self, seat):
        return (0,) * 20
