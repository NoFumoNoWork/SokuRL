"""Causal input windows for a target-card BC pilot."""

from bisect import bisect_right

import numpy as np

from .card_hand_residual import HAND_SLOTS, HAND_START
from .danger_contract import FIGHTER_WIDTH, NUMERIC


def target_card_labels(sequence, *, details=None):
    """Label only the last observed rotation that prepared a verified cast."""
    hands = sequence.observations[:, HAND_START:HAND_START + 2 * HAND_SLOTS].reshape(-1, HAND_SLOTS, 2)
    wins = 8 + NUMERIC.index("win_count")
    scores = sequence.observations[:, [wins, wins + FIGHTER_WIDTH]]
    labels = np.full((len(hands), 2), -1, dtype=np.int64)
    labels[sequence.teacher == 0] = 0
    labels[sequence.teacher == 1, 1] = 0
    casts = np.flatnonzero(sequence.teacher == 2)
    rotations = {event["frame"]: event["anchor"] for event in sequence.card_events
                 if event["kind"] == "confirmed_rotation"}
    rotation_frames = sorted(rotations)
    cast_frames = sorted({int(sequence.frames[i]) for i in casts} |
                         {event["frame"] for event in sequence.card_events if event["kind"] == "confirmed_cast"})
    for anchor in rotations.values():
        labels[anchor // 4, 0] = -1
    previous_cast = -1
    evidence = []
    for index in casts:
        labels[index, 1] = 1  # Native confirmation identifies the selected first slot.
        labels[index, 0] = -1
        card = int(hands[index, 0, 0])
        if card < 0 or sequence.unavailable[index]:
            raise ValueError("Verified cast lacks an eligible selected card")
        frame = int(sequence.frames[index])
        position = bisect_right(rotation_frames, frame) - 1
        prior_cast_index = bisect_right(cast_frames, frame - 1) - 1
        if prior_cast_index >= 0:
            previous_cast = cast_frames[prior_cast_index]
        if position < 0 or rotation_frames[position] <= previous_cast:
            if details is not None:
                details.append(dict(cast=frame, card=card, reason="no_new_rotation"))
            continue
        rotation_frame = rotation_frames[position]
        anchor = rotations[rotation_frame]
        left, right = anchor // 4, (rotation_frame + 3) // 4
        size = int((hands[left, :, 0] >= 0).sum())
        turns = position - bisect_right(rotation_frames, anchor) + 1
        slot = turns % max(1, size)
        info = dict(cast=frame, card=card, rotation=rotation_frame, anchor=anchor)
        if anchor < previous_cast or not np.array_equal(scores[left], scores[index]):
            info["reason"] = "intervening_cast_or_round"
        elif not slot or hands[left, 0, 0] == card or hands[left, slot, 0] != card:
            info["reason"] = "target_slot_not_proven"
        elif (not np.array_equal(np.roll(hands[left, :size], -turns, axis=0), hands[right, :size])
              or not np.array_equal(hands[left, size:], hands[right, size:])
              or not np.all(hands[right:index + 1, 0, 0] == card)):
            info["reason"] = "hand_evidence_changed"
        elif labels[left, 0] > 0:
            info["reason"] = "anchor_already_used"
        else:
            labels[left, 0] = slot + 1
            info.update(reason="matched", slot=slot)
        if details is not None:
            details.append(info)
    return labels
