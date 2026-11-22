"""The six-lane Marisa course keeps quotas and the protected four-lane path distinct."""
from dataclasses import replace

from omegaconf import OmegaConf
import pytest

from soku_rl.env.hisouten_env import EpisodeConfig
from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
from soku_rl.rl.bo3_training_env import BO3World, bo3_seeds
from train_bo3_cards import DEFAULT_ENV
from train_target_card_bo3 import phase_quotas, validate_curriculum, world_seed_overrides


def test_six_lane_quota_and_seed_boundaries():
    phases = (("MarisaPassive", 300), ("MarisaGod", 150),
              ("MarisaPassive", 300), ("MarisaGod", 150))
    assert [phase_quotas({}, None, budget, 6) for _, budget in phases] == [
        [50] * 6, [25] * 6, [50] * 6, [25] * 6]
    assert phase_quotas({}, 6, 300, 6) == [1] * 6
    assert phase_quotas({0: 49, 1: 50, 2: 49, 3: 50, 4: 50, 5: 49},
                        None, 300, 6) == [50] * 6
    assert world_seed_overrides([], (3, 5, 24, 123), phases, [], 6) == [(3, 5, 24, 123)]
    with pytest.raises(ValueError, match="valid phase"):
        world_seed_overrides([], (3, 5, 25, 123), phases, [], 6)
    validate_curriculum([dict(phase=3, lane_id=5, role="MarisaGod")], phases, 6)
    with pytest.raises(ValueError, match="unknown phase"):
        validate_curriculum([dict(phase=3, lane_id=6, role="MarisaGod")], phases, 6)


def test_world_constructs_six_independent_lane_books():
    cfg = OmegaConf.to_container(OmegaConf.load(DEFAULT_ENV), resolve=True)
    episode = replace(EpisodeConfig.from_dict(cfg["episode"]), combat_reward=None)
    interface = LearningInterface(episode, replace(LearningConfig(**cfg["wrappers"]),
                                                  health_potential_scale=0.))
    lanes = tuple(("MarisaPassive", seat) for seat in (0, 1, 0, 1, 0, 1))
    world = BO3World(None, episode, interface, {}, 7, [1] * 6, lanes=lanes)
    assert len(world.episodes) == len(world.transforms) == len(world.counts) == 6
    assert world.lanes == lanes


def test_six_lanes_pair_both_world_and_opponent_rng_by_ordinal():
    for ordinal in range(5):
        for phase in (0, 2):
            paired = [bo3_seeds(2026112310, lane, ordinal, phase, paired=True)
                      for lane in range(6)]
            assert paired[0] == paired[1]
            assert paired[2] == paired[3]
            assert paired[4] == paired[5]
            assert len({paired[0], paired[2], paired[4]}) == 3
    assert bo3_seeds(7, 0, 0) != bo3_seeds(7, 1, 0)


def test_pairing_requires_adjacent_opposite_seats():
    cfg = OmegaConf.to_container(OmegaConf.load(DEFAULT_ENV), resolve=True)
    episode = replace(EpisodeConfig.from_dict(cfg['episode']), combat_reward=None)
    interface = LearningInterface(episode, replace(LearningConfig(**cfg['wrappers']),
                                                  health_potential_scale=0.))
    lanes = (('MarisaGod', 0),) * 6
    with pytest.raises(ValueError, match='adjacent two-seat'):
        BO3World(None, episode, interface, {}, 7, [1] * 6,
                 lanes=lanes, paired_seeds=True)
