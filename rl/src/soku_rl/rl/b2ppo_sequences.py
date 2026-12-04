"""Run a padded recurrent PPO minibatch in one LSTM call when resets allow it."""
from contextlib import contextmanager
from unittest.mock import patch

import torch


@contextmanager
def fused_sequences(policy):
    """Apply the fast path only to the learner instance during its update."""
    original = policy._process_sequence

    def process(features, lstm_states, episode_starts, lstm):
        n_seq = lstm_states[0].shape[1]
        starts = episode_starts.reshape(n_seq, -1)
        # SB3 splits at episode boundaries, environment changes and minibatch
        # cuts. The latter two can leave a nonzero initial memory to preserve.
        if (lstm.batch_first or lstm.bidirectional or (lstm.training and lstm.dropout)
                or torch.any(starts[:, 1:] != 0)):
            return original(features, lstm_states, episode_starts, lstm)

        keep = (1.0 - starts[:, 0]).reshape(1, n_seq, 1)
        initial = tuple(keep * state for state in lstm_states)
        sequence = features.reshape(n_seq, -1, lstm.input_size).transpose(0, 1)
        output, following = lstm(sequence, initial)
        return output.transpose(0, 1).flatten(0, 1), following

    with patch.object(policy, '_process_sequence', process):
        yield
