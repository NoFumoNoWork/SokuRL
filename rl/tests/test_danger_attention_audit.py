import numpy as np
import torch

from audit_danger_attention import (MAP_START, MAP_END, ENEMY_ID, HISTORY_ENEMY_IDS,
                                   intervene, attention_forward)
from audit_attention_content import occupied_patches


def test_feature_interventions_leave_controls_own_state_and_validity_unchanged():
    obs = np.arange(1547*8, dtype=np.float32).reshape(8, 1547)
    changed = intervene(obs, 'both_zero')
    indices = np.r_[np.arange(MAP_START, MAP_END), ENEMY_ID, HISTORY_ENEMY_IDS]
    keep = np.ones(1547, bool); keep[indices] = False
    assert np.array_equal(changed[:, keep], obs[:, keep])
    assert not changed[:, indices].any()
    assert np.array_equal(intervene(intervene(obs, 'danger_mirror'), 'danger_mirror'), obs)


def test_attention_reconstruction_matches_frozen_encoder_with_separate_heads():
    torch.manual_seed(12)
    layer = torch.nn.TransformerEncoderLayer(64, 4, 128, dropout=0., activation='gelu',
                                            batch_first=True, norm_first=True)
    encoder = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False).eval()
    x = torch.randn(3, 27, 64)
    mask = torch.zeros(3, 27, dtype=torch.bool)
    with torch.no_grad():
        original = encoder(x, src_key_padding_mask=mask)
        reconstructed, weights = attention_forward(encoder, x, mask)
    assert weights.shape == (3, 2, 4, 27, 27)
    assert torch.allclose(original, reconstructed, atol=2e-6, rtol=0)
    assert torch.allclose(weights.sum(-1), torch.ones(3, 2, 4, 27), atol=2e-6)


def test_map_lag_uses_only_past_actual_frames_and_retains_other_features():
    obs=np.zeros((10,1547),np.float32)
    obs[:,292]=np.arange(10)*4
    obs[:,MAP_START:MAP_END]=np.arange(10)[:,None]
    lag=intervene(obs,'danger_lag24')
    assert np.array_equal(lag[:,MAP_START],np.array([0,0,0,0,0,0,0,1,2,3]))
    assert np.array_equal(lag[:,:MAP_START],obs[:,:MAP_START])


def test_attention_patch_occupancy_matches_encoder_row_major_order():
    maps=np.zeros((2,3,16,24),np.float32)
    maps[0,2,7,13]=1  # Patch row1, column3: index9.
    maps[1,0,15,23]=1  # Last patch.
    active=occupied_patches(maps)
    assert np.array_equal(np.flatnonzero(active[0]),[9])
    assert np.array_equal(np.flatnonzero(active[1]),[23])
