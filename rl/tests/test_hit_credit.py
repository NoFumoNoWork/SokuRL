import numpy as np

from soku_rl.rl.hit_credit import relocate_hit_credit
from soku_rl.rl.frame_decisions import duration_advantages


def test_counter_credit_requires_same_active_matched_native_attack():
    entry = dict(kind="ACTION_TRANSITION", attacker_seat=0, accepted=True,
                 native_input_scope=10, lineage="DIRECT", action_after=300,
                 attack_instance=8, frame=3)
    hit = dict(kind="HIT_RESOLUTION", hit_or_block="HIT", attacker_seat=1, defender_seat=0,
               defender_action_before=300, attack_instance=19, counter_hit_first=True,
               frame=6, order=1, hp_before=10000, hp_after=9400)
    rows = [[dict(segment=7, seat=0, frame_start=0, forced=False, events=[entry])],
            [dict(segment=7, seat=0, frame_start=4, forced=False, events=[hit])]]
    rewards = np.array([[0.], [-.06]], np.float32)
    bindings = {(0, 7, 8): {(0, 3)}}
    moved, mask, stats = relocate_hit_credit(rewards, rows, bindings, 10000, include_counters=True)
    np.testing.assert_allclose(moved[:, 0], [-.06, 0], atol=1e-7)
    assert moved[1, 0] == 0
    np.testing.assert_array_equal(mask[:, 0], [True, False])
    assert stats["relocated_counters"] == 1 and stats["relocated_counter_hp"] == 600
    hit["defender_action_before"] = 301
    moved, mask, _ = relocate_hit_credit(rewards, rows, bindings, 10000, include_counters=True)
    np.testing.assert_array_equal(moved, rewards)
    assert not mask.any()


def test_contact_cuts_actor_trace_but_keeps_bootstrap():
    rewards = np.array([[0.], [-.2], [.7]], dtype=np.float32)
    values = np.array([[.1], [.3], [.5]], dtype=np.float32)
    starts = np.array([[1], [0], [0]])
    durations = np.full((3, 1), 4)
    cut = np.array([[False], [True], [False]])
    advantage, _ = duration_advantages(
        rewards, values, starts, durations, np.array([.4]), np.array([False]),
        1., 1., trace_cut=cut)
    # The middle step still uses V(next), but does not absorb the next TD error.
    np.testing.assert_allclose(advantage[:, 0], [.2, 0., .6], atol=1e-7)
