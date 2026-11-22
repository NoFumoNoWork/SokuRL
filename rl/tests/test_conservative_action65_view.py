"""The conservative executor has an explicit two-frame observation contract."""
from dataclasses import replace

from omegaconf import OmegaConf

from soku_rl.env.hisouten_env import EpisodeConfig
from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
from soku_rl.rl.bo3_training_env import BO3Vec, BO3World
from soku_rl.rl.conservative_action65 import ConservativeAction65View
from event_bc import package
from train_bo3_cards import DEFAULT_ENV


def test_two_frame_view_is_separate_from_ordinary_action65():
    cfg = OmegaConf.to_container(OmegaConf.load(DEFAULT_ENV), resolve=True)
    episode = replace(EpisodeConfig.from_dict(cfg['episode']), combat_reward=None)
    interface = LearningInterface(episode, replace(LearningConfig(**cfg['wrappers']),
                                                  health_potential_scale=0.))
    lanes = (('MarisaPassive', 0), ('MarisaPassive', 1),
             ('MarisaPassive', 0), ('MarisaPassive', 1))
    world = BO3World(None, episode, interface, {}, 1, [1]*4, lanes=lanes)
    raw = BO3Vec(world)
    view = ConservativeAction65View(raw, interface, package(DEFAULT_ENV))
    assert view.frames == 2 and view.action_space.n == 65
    contract = view.observation_contract()
    assert contract['decision_frames'] == 2
    assert not contract['checkpoint_compatible_with_4f']
    assert len(contract['actions']['actions']) == 65
