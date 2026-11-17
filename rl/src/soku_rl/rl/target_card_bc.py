"""Causal input windows for a target-card BC pilot."""

import numpy as np

from .card_hand_residual import HAND_SLOTS, HAND_START
from .danger_contract import FIGHTER_WIDTH, NUMERIC


def target_card_labels(sequence, *, lookback_frames):
    """Use verified casts and visible earlier slots, ignoring teacher E timing."""
    if lookback_frames < 4 or lookback_frames % 4:
        raise ValueError("Lookback must be a positive multiple of the 4F decision period")
    hands = sequence.observations[:, HAND_START:HAND_START + 2 * HAND_SLOTS:2]
    wins = 8 + NUMERIC.index("win_count")
    scores = sequence.observations[:, [wins, wins + FIGHTER_WIDTH]]
    labels = np.full((len(hands), 2), -1, dtype=np.int64)
    labels[sequence.teacher == 0] = 0
    labels[sequence.teacher == 1, 1] = 0
    casts = np.flatnonzero(sequence.teacher == 2)
    assigned = {}
    for index in casts:
        labels[index, 1] = 1  # Native confirmation identifies the selected first slot.
        first = max(0, index - lookback_frames // 4)
        labels[first:index + 1, 0] = -1
        card = hands[index, 0]
        if card < 0 or sequence.unavailable[index]:
            raise ValueError("Verified cast lacks an eligible selected card")
        for earlier in range(first, index):
            if not np.array_equal(scores[earlier], scores[index]):
                continue
            slots = np.flatnonzero(hands[earlier] == card)
            if not len(slots):
                continue
            slot = int(slots[0])
            if slot == 0:
                break
            # On a clear path the first E can occupy the first non-grid frame,
            # then alternate press/release. Combat may delay it.
            if sequence.frames[index] - sequence.frames[earlier] < 2 * slot:
                continue
            if earlier in assigned and assigned[earlier] != slot + 1:
                assigned[earlier] = -1
            else:
                assigned[earlier] = slot + 1
            break
    for index, slot_class in assigned.items():
        labels[index, 0] = slot_class
    return labels
