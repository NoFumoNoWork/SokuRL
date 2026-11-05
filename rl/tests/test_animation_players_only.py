"""Object-free public adapter keeps full renderer visibility and strict defaults."""
from dataclasses import replace

import numpy as np
import pytest

from test_animation_v2 import example
from soku_rl.env.observation.animation import observe_animation, frame_width


def test_player_projection_is_identical_and_object_padding_is_explicit():
    raw, render, visibility = example()
    baseline = observe_animation(raw, render, visibility)
    actual = observe_animation(raw, render, visibility, include_objects=False)
    for before, after in zip(baseline, actual):
        assert len(after.values) == frame_width(16)
        assert after.values[:20] == before.values[:20]
        assert after.values[-5:] == before.values[-5:]
        assert after.world_positions[:4] == before.world_positions[:4]
        assert not any(after.values[20:-5])
        assert not any(after.world_positions[4:])
        # Current-only1481 consumes only the two player stage triples here.
        np.testing.assert_array_equal(
            np.asarray(before.values)[[7, 8, 9, 17, 18, 19]],
            np.asarray(after.values)[[7, 8, 9, 17, 18, 19]])


def test_current1481_is_bit_identical_with_complete_native_danger_objects():
    from test_danger_tokens import native, obj
    from soku_rl.rl.danger_tokens import DangerBuilder, DangerLayout
    raw, render, visibility = example()
    full = native(objects=tuple(dict(obj(), address=i+1) for i in range(65)))
    for i, player in enumerate(full.players):
        source = (raw.p1, raw.p2)[i]
        player.update(x=render.players[i].x, y=render.players[i].y,
                      dir=render.players[i].facing, act=source.actionId,
                      act_block=source.sequenceId, frame=source.elapsedInSubsequence)
    def encode(include_objects):
        observation = observe_animation(raw, render, visibility, include_objects=include_objects)[0]
        public = np.asarray((*observation.values, *observation.world_positions)*8 + (0.,)*64, np.float32)
        return DangerBuilder(DangerLayout(special_slots=0, combat_state=True, current_only=True)).build(
            public, full, segment=1, control=(0.,)*4)
    before, after = encode(True), encode(False)
    assert before.shape == (1481,)
    np.testing.assert_array_equal(before, after)
    assert np.any(after[-1152:])  # The complete native danger path still sees the objects.


@pytest.mark.parametrize('count', [65, 128, 1024])
def test_raw_overflow_does_not_require_unused_object_association(count):
    raw, render, visibility = example()
    render = replace(render, objects=(render.objects[0] * count, ()))
    raw.p1ObjectOverflow = 1
    raw.p1ObjectCount = 64
    actual = observe_animation(raw, render, visibility, include_objects=False)
    assert len(actual) == 2
    with pytest.raises(RuntimeError, match='Bridge overflow'):
        observe_animation(raw, render, visibility)


def test_player_only_keeps_renderer_completeness_guard():
    raw, render, visibility = example()
    with pytest.raises(RuntimeError, match='renderer object metadata overflow'):
        observe_animation(raw, replace(render, overflow=True), visibility, include_objects=False)


def test_player_only_never_suppresses_legacy_identity_errors():
    raw, render, visibility = example()
    raw.p1Objects[0].x += 1
    with pytest.raises(RuntimeError, match='identity mismatch'):
        observe_animation(raw, render, visibility)
    observe_animation(raw, render, visibility, include_objects=False)


def test_player_only_requires_explicit_complete_transport(monkeypatch):
    from game_runtime.observation import ObservationReader
    monkeypatch.setenv('SOKURL_ANIMATION_PLAYERS_ONLY', '1')
    monkeypatch.setenv('SOKURL_COMPACT_OBSERVATION', '1')
    with pytest.raises(ValueError, match='shared context'):
        ObservationReader(0, 'animation', example()[2])
