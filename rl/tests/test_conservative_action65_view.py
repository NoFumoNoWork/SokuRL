"""The conservative executor has an explicit two-frame observation contract."""
from dataclasses import replace
import hashlib

import numpy as np
import torch

from omegaconf import OmegaConf

from soku_rl.env.hisouten_env import EpisodeConfig
from soku_rl.env.wrappers.learning import LearningConfig, LearningInterface
from soku_rl.rl.bo3_training_env import BO3Vec, BO3World
from soku_rl.rl.conservative_action65 import (ConservativeAction65View,
                                              ConservativeProbeActor,
                                              ConservativeProbeInference)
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


def test_probe_inference_is_movement_only_and_neutralizes_teacher_executor(tmp_path):
    torch.manual_seed(5)
    actor = ConservativeProbeActor(2)
    payload = dict(state=actor.state_dict(), mean=np.zeros(1547, np.float32),
                   std=np.ones(1547, np.float32), choices=[44, 46])
    path = tmp_path / 'probe.pt'
    torch.save(payload, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    model = ConservativeProbeInference(path, digest)
    clean = np.zeros((2, 1547), np.float32)
    noisy = clean.copy()
    noisy[:, 299:303] = 1e5
    np.testing.assert_array_equal(model.predict(clean), model.predict(noisy))
    assert set(model.predict(clean)) <= {44, 46}
    with np.testing.assert_raises_regex(ValueError, 'SHA'):
        ConservativeProbeInference(path, '0' * 64)
