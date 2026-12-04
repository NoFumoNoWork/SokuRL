from unittest.mock import patch

import pytest
import torch

from soku_rl.rl.learner_threads import learner_threads


def test_nested_learner_phases_restore_the_callers_thread_count():
    original = torch.get_num_threads()
    with learner_threads(1):
        assert torch.get_num_threads() == 1
        with learner_threads(2):
            assert torch.get_num_threads() == 2
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == original


def test_failed_update_restores_threads_and_propagates_error():
    with learner_threads(1):
        with pytest.raises(RuntimeError, match="update failed"):
            with learner_threads(2):
                assert torch.get_num_threads() == 2
                raise RuntimeError("update failed")
        assert torch.get_num_threads() == 1


def test_single_thread_default_skips_both_switches():
    with learner_threads(1):
        with patch.object(torch, "set_num_threads") as switch:
            with learner_threads(1):
                assert torch.get_num_threads() == 1
            switch.assert_not_called()


@pytest.mark.parametrize("count", [0, -1, True, 1.5, "2"])
def test_invalid_learner_threads_fail_before_switching(count):
    with patch.object(torch, "set_num_threads") as switch:
        with pytest.raises(ValueError, match="positive integer"):
            with learner_threads(count):
                pytest.fail("Entered a learner phase with an invalid thread count")
        switch.assert_not_called()
