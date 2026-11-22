"""A finished BO3 child may precede its independent archive-cleanup receipt."""
import json
import threading
import time

import pytest

from run_marisa_damage_curriculum import await_cleanup_receipt


def test_waits_for_delayed_cleanup_receipt(tmp_path):
    game = tmp_path / 'child' / 'game'
    game.mkdir(parents=True)

    def finish():
        time.sleep(.05)
        (game / 'private-archive-cleanup.json').write_text(
            json.dumps({'status': 'REMOVED_PRIVATE_ARCHIVES'}), encoding='utf8')

    worker = threading.Thread(target=finish)
    worker.start()
    try:
        assert await_cleanup_receipt(game.parent, timeout_seconds=1)['status'] == 'REMOVED_PRIVATE_ARCHIVES'
    finally:
        worker.join()


def test_missing_cleanup_receipt_fails_with_child_identity(tmp_path):
    child = tmp_path / 'child'
    child.mkdir()
    with pytest.raises(RuntimeError, match='child: private archive cleanup receipt'):
        await_cleanup_receipt(child, timeout_seconds=0)
