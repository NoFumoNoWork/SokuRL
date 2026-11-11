"""Load the observation-only targets produced by the BO3 calibration tool."""

import hashlib
import json

import numpy as np


SCHEMA = 'bo3_lfo_dataset_v1'
FIELDS = {'observations', 'episode_starts', 'rows', 'actions', 'legal_masks'}


def load_lfo_dataset(path, expected_sha256, *, formal):
    """The manifest binds a validated dataset and records independent evidence."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('LfO manifest SHA256 mismatch')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('schema') != SCHEMA or manifest.get('teacher_actions_used_for_labels') is not False:
        raise ValueError('Observation-only LfO dataset required')
    stage = 'formal' if formal else 'pilot'
    if manifest.get('accepted_for') != stage:
        raise ValueError(f'LfO dataset has not passed {stage} acceptance')
    data_name = manifest['data_file']
    if not isinstance(data_name, str) or path.parent.joinpath(data_name).resolve().parent != path.parent.resolve():
        raise ValueError('LfO data must be adjacent to its manifest')
    data = path.parent / data_name
    if hashlib.sha256(data.read_bytes()).hexdigest() != manifest['data_sha256']:
        raise ValueError('LfO data SHA256 mismatch')
    with np.load(data, allow_pickle=False) as raw:
        if set(raw.files) != FIELDS:
            raise ValueError('Observation-only data allowlist required')
        obs, starts, rows, actions, masks = (raw[name] for name in (
            'observations', 'episode_starts', 'rows', 'actions', 'legal_masks'))
    if (obs.ndim != 2 or obs.shape[1] != 1547 or not len(obs) or obs.dtype != np.float32
            or not np.isfinite(obs).all() or obs[:, 299:303].any() or obs[:, 327:329].any()):
        raise ValueError('Finite 1547 policy history with teacher executor fields removed required')
    if starts.shape != (len(obs),) or starts.dtype != np.bool_ or not starts[0]:
        raise ValueError('Each causal prefix needs its actual match start')
    n = len(rows)
    if (rows.shape != (n,) or not 1 <= n <= 256 or rows.dtype.kind not in 'iu'
            or np.any(rows < 0) or np.any(rows >= len(obs)) or len(np.unique(rows)) != n
            or actions.shape != (n,) or actions.dtype.kind not in 'iu'
            or not np.isin(actions, [63, 64]).all()
            or masks.shape != (n, 65) or masks.dtype != np.bool_
            or not masks[np.arange(n), actions].all()):
        raise ValueError('Unique, executable, aligned E/F targets required')
    boundaries = np.flatnonzero(starts)
    prefix_starts = boundaries[np.searchsorted(boundaries, rows, side='right')-1]
    batch = dict(prefixes=[obs[begin:end+1] for begin, end in zip(prefix_starts, rows, strict=True)],
                 labels=actions.tolist(), accepted=np.ones(n, dtype=bool), legal_masks=masks,
                 receipt=dict(schema='bo3_lfo_calibration_receipt_v1', provenance=expected_sha256,
                              supported_labels=sorted(set(actions.tolist())), audited_negative_labels=[]))
    return batch, manifest
