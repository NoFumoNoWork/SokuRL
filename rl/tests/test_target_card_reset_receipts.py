import pytest

from train_target_card_bo3 import validate_reset_receipts


@pytest.mark.parametrize('before,after,same', [(None, 12, None), (12, 12, True), (12, 13, False)])
def test_successful_cold_same_process_and_recovered_reset(before, after, same):
    validate_reset_receipts([dict(pid_before=before, pid_after=after,
                                 same_pid=same, inventory_matches_cold=True)])


@pytest.mark.parametrize('changes', [dict(same_pid=True), dict(pid_after=0),
                                    dict(pid_before=-1), dict(inventory_matches_cold=False),
                                    dict(inventory_matches_cold=None)])
def test_reset_receipt_requires_valid_identity_and_inventory(changes):
    row = dict(pid_before=12, pid_after=13, same_pid=False, inventory_matches_cold=True)
    row.update(changes)
    with pytest.raises(RuntimeError, match='Invalid completed reset receipt'):
        validate_reset_receipts([row])
