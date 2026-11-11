import hashlib
import json

import numpy as np
import pytest

from soku_rl.rl.bo3_lfo_dataset import SCHEMA, load_lfo_dataset


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_binds_data_and_prefixes_end_at_each_decision(tmp_path):
    data = tmp_path / 'data.npz'
    obs = np.zeros((6, 1547), np.float32)
    obs[:, 8] = np.arange(6)
    np.savez(data, observations=obs, episode_starts=np.array([1, 0, 0, 1, 0, 0], dtype=bool),
             rows=np.array([1, 4]), actions=np.array([63, 64]), legal_masks=np.ones((2, 65), bool))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(schema=SCHEMA, data_file=data.name,
        data_sha256=sha(data), teacher_actions_used_for_labels=False, accepted_for='pilot')))
    batch, _ = load_lfo_dataset(manifest, sha(manifest), formal=False)
    assert batch['labels'] == [63, 64]
    assert [prefix[:, 8].tolist() for prefix in batch['prefixes']] == [[0., 1.], [3., 4.]]
    with pytest.raises(ValueError, match='formal acceptance'):
        load_lfo_dataset(manifest, sha(manifest), formal=True)
    data.write_bytes(b'changed')
    with pytest.raises(ValueError, match='data SHA256 mismatch'):
        load_lfo_dataset(manifest, sha(manifest), formal=False)
