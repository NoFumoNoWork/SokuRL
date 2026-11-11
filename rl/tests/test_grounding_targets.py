import numpy as np
import pytest
import torch

from soku_rl.rl.grounding_targets import build_targets, physical_loss, target_statistics


def rollout(t=5, n=2):
    obs = np.zeros((t, n, 1547), np.float32)
    obs[..., [12, 154]] = 10000
    obs[..., [13, 155]] = 1000
    actions = (np.arange(t * n).reshape(t, n, 1) % 63).astype(np.float32)
    starts = np.zeros((t, n), np.float32)
    if t:
        starts[0] = 1
    durations = np.full((t, n), 4, np.float32)
    return obs, actions, starts, durations


def test_exact_targets_indices_normalization_and_prefix_alignment():
    obs, actions, starts, durations = rollout(4, 1)
    obs[:, 0, 8] = [128, 256, 384, 512]
    obs[:, 0, 9] = [0, 128, 64, 256]
    obs[:, 0, 150] = [640, 512, 768, 1024]
    obs[:, 0, 151] = [128, 256, 128, 0]
    obs[:, 0, 12] = [9000, 8500, 9000, 9200]  # healing/weather is positive HP delta
    obs[:, 0, 154] = [8000, 6000, 7000, 5000]
    obs[:, 0, 13] = [1000, 800, 900, 500]
    obs[:, 0, 155] = [500, 700, 300, 200]
    actions[:, 0, 0] = [5, 62, 17, 9]
    durations[:, 0] = [4, 1, 2, 3]
    obs[1, 0, 329:1481] = .25
    obs[3, 0, 329:1481] = .75
    original = [x.copy() for x in (obs, actions, starts, durations)]
    batch = build_targets(obs, actions, starts, durations)
    assert set(batch) == {"ground_targets", "ground_valid", "ground_actions",
                          "ground_durations", "ground_prefix"}
    assert batch["ground_targets"].shape == (4, 1, 2, 82)
    assert batch["ground_valid"].dtype == batch["ground_prefix"].dtype == np.float32
    assert batch["ground_targets"].dtype == np.float32
    np.testing.assert_allclose(batch["ground_targets"][0, 0, 0, :10],
                               [.1, .1, -.1, .1, .2, .1, -.05, -.2, -.2, .2], atol=1e-7)
    np.testing.assert_allclose(batch["ground_targets"][0, 0, 1, :10],
                               [.3, .2, .3, -.1, .4, -.2, .02, -.3, -.5, -.3], atol=1e-7)
    np.testing.assert_allclose(batch["ground_targets"][0, 0, 0, 10:], .25)
    np.testing.assert_allclose(batch["ground_targets"][0, 0, 1, 10:], .75)
    np.testing.assert_array_equal(batch["ground_actions"][0, 0], [[5, 0, 0], [5, 62, 17]])
    np.testing.assert_array_equal(batch["ground_durations"][0, 0], [[4, 0, 0], [4, 1, 2]])
    np.testing.assert_array_equal(batch["ground_prefix"][0, 0], [[1, 0, 0], [1, 1, 1]])
    np.testing.assert_array_equal(batch["ground_durations"].sum(-1)[0, 0], [4, 7])
    for before, after in zip(original, (obs, actions, starts, durations)):
        np.testing.assert_array_equal(before, after)


def test_pool_is_fixed_cell_mean_channel_major_not_max_or_token_interleaving():
    args = rollout(2, 1)
    maps = np.zeros((3, 16, 24), np.float32)
    maps[0, 0, 0] = 1
    maps[1, 4:8, 8:12] = .5
    maps[2, 12:16, 20:24] = 1
    args[0][1, 0, 329:1481] = maps.ravel()
    expected = np.zeros(72)
    expected[[0, 24 + 1 * 6 + 2, 71]] = [1 / 16, .5, 1]
    np.testing.assert_array_equal(build_targets(*args)["ground_targets"][0, 0, 0, 10:], expected)


def test_resets_are_lane_local_include_endpoint_but_not_current_start():
    args = rollout(6, 2)
    args[2][2, 0] = 1
    args[2][4, 1] = 1
    batch = build_targets(*args)
    for t in range(6):
        for lane in range(2):
            for hi, h in enumerate((1, 3)):
                complete = t + h < 6 and not args[2][t + 1:t + h + 1, lane].any()
                np.testing.assert_array_equal(batch["ground_valid"][t, lane, hi], float(complete))
                if not complete:
                    for array in batch.values():
                        assert not array[t, lane, hi].any()
    assert batch["ground_valid"][2, 0, 1].all()  # starts at reset, future stays in episode
    assert not batch["ground_valid"][1, 0, 0].any()  # reset successor is not terminal obs
    assert batch["ground_valid"][1, 1, 0].all()


@pytest.mark.parametrize("t", [0, 1, 2, 3])
def test_short_buffer_tail_never_uses_bootstrap_or_partial_prefix(t):
    batch = build_targets(*rollout(t, 2))
    assert batch["ground_targets"].shape == (t, 2, 2, 82)
    assert not batch["ground_valid"][..., 1, :].any()
    assert not batch["ground_prefix"][..., 1, :].any()
    if t:
        assert all(not v[-1].any() for v in batch.values())


def test_actual_four_frame_horizons_and_id_independence():
    args = rollout(5, 1)
    args[0][:, 0, 8] = np.arange(5) * 4
    args[0][:, 0, 9] = np.arange(5) * 8
    original = build_targets(*args)
    np.testing.assert_array_equal(original["ground_durations"].sum(-1)[0, 0], [4, 12])
    np.testing.assert_allclose(original["ground_targets"][0, 0, :, 0], [4 / 1280, 12 / 1280])
    args[0][..., [29, 171]] = 999
    args[0][..., 1481:] = 321  # no labels from any factual-history field
    changed = build_targets(*args)
    for key in original:
        np.testing.assert_array_equal(original[key], changed[key])


@pytest.mark.parametrize("bad", [-40, 1001, 65496])
def test_invalid_unsigned_spirit_masks_only_affected_endpoint_component(bad):
    args = rollout(5, 1)
    args[0][1, 0, 13] = bad
    batch = build_targets(*args)
    for t, hi in ((0, 0), (1, 0), (1, 1)):
        assert batch["ground_valid"][t, 0, hi].sum() == 81
        assert batch["ground_valid"][t, 0, hi, 8] == 0
        assert batch["ground_targets"][t, 0, hi, 8] == 0
        assert batch["ground_valid"][t, 0, hi, 9] == 1
    assert batch["ground_valid"][0, 0, 1].all()  # invalid intermediate is not an endpoint
    assert args[0][1, 0, 13] == bad


@pytest.mark.parametrize("index,value", [(0, np.nan), (1546, np.inf), (13, np.nan)])
def test_nonfinite_observation_rejected(index, value):
    args = rollout()
    args[0][0, 0, index] = value
    with pytest.raises(ValueError, match="finite"):
        build_targets(*args)


@pytest.mark.parametrize("field,value", [(1, -1), (1, 63), (1, 2.5), (1, np.nan),
                                        (2, 2), (2, .5), (3, 0), (3, -1),
                                        (3, 1.5), (3, np.inf)])
def test_bad_commands_starts_durations_rejected(field, value):
    args = list(rollout())
    args[field].flat[0] = value
    with pytest.raises(ValueError):
        build_targets(*args)


@pytest.mark.parametrize("field", [0, 1, 2, 3])
def test_bad_shape_rejected(field):
    args = list(rollout())
    args[field] = args[field][..., None]
    with pytest.raises(ValueError, match="shape"):
        build_targets(*args)


def test_map_range_bool_starts_and_large_duration_checks():
    args = list(rollout())
    args[2] = args[2].astype(bool)
    build_targets(*args)
    args[0][0, 0, 329] = 1.1
    with pytest.raises(ValueError, match="occupancy"):
        build_targets(*args)
    args = list(rollout())
    args[3] = np.full((5, 2), np.iinfo(np.int64).max, np.int64)
    with pytest.raises(ValueError, match="durations"):
        build_targets(*args)


def test_loss_equal_group_weight_not_72_map_components():
    pred = torch.zeros((3, 2, 82), requires_grad=True)
    target = torch.ones_like(pred, requires_grad=True)
    loss, metrics = physical_loss(pred, target, np.ones((3, 2, 82), np.float32))
    assert set(metrics) == {"geometry", "hp", "spirit", "danger"}
    assert loss.item() == pytest.approx(.5)
    assert all(v.ndim == 0 and v.item() == pytest.approx(.5) for v in metrics.values())
    loss.backward()
    for start, end in ((0, 6), (6, 8), (8, 10), (10, 82)):
        assert pred.grad[..., start:end].abs().sum().item() == pytest.approx(.25)
    assert target.grad is None
    pred = torch.zeros((1, 2, 82), requires_grad=True)
    target = torch.zeros_like(pred)
    target[..., 10:] = 2
    loss, metrics = physical_loss(pred, target, torch.ones_like(pred))
    assert metrics["danger"].item() == pytest.approx(1.5)
    assert loss.item() == pytest.approx(1.5 / 4)


def test_loss_masks_padding_and_spirit_and_zero_valid_gradients():
    pred = torch.ones((4, 2, 82), requires_grad=True)
    target = torch.zeros_like(pred)
    valid = torch.zeros_like(pred)
    valid[0, 0, :8] = 1
    with torch.no_grad():
        pred[3] = float("nan")
        target[3] = float("nan")
    loss, metrics = physical_loss(pred, target, valid)
    assert loss.item() == pytest.approx(.25)
    assert metrics["spirit"].item() == metrics["danger"].item() == 0
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert not pred.grad[1:].any()
    assert not pred.grad[..., 8:].any()
    empty_pred = torch.ones((2, 2, 82), requires_grad=True)
    zero_loss, _ = physical_loss(empty_pred, torch.zeros_like(empty_pred), torch.zeros_like(empty_pred))
    zero_loss.backward()
    assert zero_loss.item() == 0 and not empty_pred.grad.any()


def test_loss_validates_shape_flags_and_finite_values():
    pred = torch.zeros((2, 2, 82))
    valid = torch.ones_like(pred)
    with pytest.raises(ValueError, match="shape"):
        physical_loss(pred, pred[..., :81], valid)
    valid[0, 0, 0] = .5
    with pytest.raises(ValueError, match="binary"):
        physical_loss(pred, pred, valid)
    valid[0, 0, 0] = 1
    pred[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        physical_loss(pred, torch.zeros_like(pred), valid)


def test_heldout_statistics_zero_static_and_separate_train_mean_baselines():
    args = rollout(4, 1)
    args[0][:, 0, 150] = 128
    args[0][..., 329:1481] = .5
    batch = build_targets(*args)
    report = target_statistics(args[0], batch, reference_mean=np.zeros((2, 82)))
    np.testing.assert_array_equal(report["count"][:, 0], [3, 1])
    np.testing.assert_allclose(report["mean"][:, 4], .1)
    np.testing.assert_allclose(report["mean"][:, 10:], .5)
    np.testing.assert_allclose(report["variance"], 0, atol=1e-20)
    for group in report["groups"].values():
        # Targets are stored as float32, while the diagnostic baseline uses
        # float64 arithmetic; a static decimal position can differ by rounding.
        np.testing.assert_allclose(group["static_mse"], 0, atol=1e-16)
        np.testing.assert_allclose(group["train_mean_mse"], group["zero_mse"])
    np.testing.assert_allclose(report["groups"]["danger"]["zero_mse"], .25)
    np.testing.assert_allclose(report["groups"]["geometry"]["zero_mse"], .01 / 6, rtol=1e-6)
    args[0][:, 0, 12] = [10000, 9000, 9500, 8000]
    batch = build_targets(*args)
    report = target_statistics(args[0], batch)
    expected = np.array([-.1, .05, -.15])
    assert report["mean"][0, 6] == pytest.approx(expected.mean())
    assert report["variance"][0, 6] == pytest.approx(expected.var())
    assert "train_mean_mse" not in report["groups"]["hp"]
    empty = rollout(1, 1)
    report = target_statistics(empty[0], build_targets(*empty))
    assert not report["count"].any() and not report["mean"].any()
    assert not report["variance"].any()


def test_random_multilane_alignment_against_scalar_reference():
    rng = np.random.default_rng(74)
    obs, actions, starts, durations = rollout(17, 3)
    obs[..., [8, 9, 150, 151]] = rng.uniform(-100, 1280, (17, 3, 4))
    obs[..., [12, 154]] = rng.integers(0, 10001, (17, 3, 2))
    obs[..., [13, 155]] = rng.integers(0, 1001, (17, 3, 2))
    obs[4, 1, 155] = 65496
    obs[..., 329:1481] = rng.uniform(0, 1, (17, 3, 1152))
    actions[:] = rng.integers(0, 63, (17, 3, 1))
    durations[:] = rng.integers(1, 5, (17, 3))
    starts[:] = rng.integers(0, 5, (17, 3)) == 0
    batch = build_targets(obs, actions, starts, durations)
    for t in range(17):
        for lane in range(3):
            for hi, h in enumerate((1, 3)):
                complete = t + h < 17 and not any(starts[t + j, lane] for j in range(1, h + 1))
                if not complete:
                    assert all(not v[t, lane, hi].any() for v in batch.values())
                    continue
                before, after = obs[t, lane].astype(float), obs[t + h, lane].astype(float)
                expected = [(after[j] - before[j]) / 1280 for j in (8, 9, 150, 151)]
                expected += [(after[150] - after[8]) / 1280, (after[151] - after[9]) / 1280]
                expected += [(after[j] - before[j]) / 10000 for j in (12, 154)]
                expected += [(after[j] - before[j]) / 1000 for j in (13, 155)]
                mask = np.ones(82)
                for component, j in ((8, 13), (9, 155)):
                    if not (0 <= before[j] <= 1000 and 0 <= after[j] <= 1000):
                        mask[component] = 0
                        expected[component] = 0
                maps = after[329:1481].reshape(3, 16, 24)
                expected += [maps[c, r:r + 4, col:col + 4].mean()
                             for c in range(3) for r in range(0, 16, 4) for col in range(0, 24, 4)]
                np.testing.assert_allclose(batch["ground_targets"][t, lane, hi], expected, atol=1e-7)
                np.testing.assert_array_equal(batch["ground_valid"][t, lane, hi], mask)
                np.testing.assert_array_equal(batch["ground_actions"][t, lane, hi, :h], actions[t:t + h, lane, 0])
                np.testing.assert_array_equal(batch["ground_durations"][t, lane, hi, :h], durations[t:t + h, lane])
                assert batch["ground_durations"][t, lane, hi].sum() == sum(durations[t:t + h, lane])
                np.testing.assert_array_equal(batch["ground_prefix"][t, lane, hi], [float(i < h) for i in range(3)])


def test_auxiliary_embedding_inputs_are_safe_and_backward_reaches_latent():
    batch = build_targets(*rollout(5, 2))
    commands = torch.from_numpy(batch["ground_actions"].reshape(10, 2, 3))
    durations = torch.from_numpy(batch["ground_durations"].reshape(10, 2, 3))
    prefix = torch.from_numpy(batch["ground_prefix"].reshape(10, 2, 3))
    latent = torch.ones((10, 192), requires_grad=True)
    embedding = torch.nn.Embedding(63, 16)
    features = torch.cat((latent[:, None].expand(-1, 2, -1),
                          (embedding(commands) * prefix[..., None]).flatten(-2),
                          durations / 12., prefix), dim=-1)
    head = torch.nn.Linear(246, 82)
    with torch.no_grad():
        head.weight.fill_(.01)
        head.bias.fill_(.1)
    loss, _ = physical_loss(head(features), batch["ground_targets"].reshape(10, 2, 82),
                            batch["ground_valid"].reshape(10, 2, 82))
    loss.backward()
    assert torch.isfinite(latent.grad).all() and latent.grad[:8].abs().sum() > 0
    assert not latent.grad[8:].any()  # final timestep has no future successor
