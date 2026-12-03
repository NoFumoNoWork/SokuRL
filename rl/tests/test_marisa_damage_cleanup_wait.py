"""A finished BO3 child may precede its independent archive-cleanup receipt."""
import json
import hashlib
import threading
import time

import pytest
import psutil

import bo3_native_smoke
import runtime_storage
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


def test_reopen_archives_prior_receipt_before_new_owner(tmp_path, monkeypatch):
    game = tmp_path/'game'
    evidence = tmp_path/'evidence'
    (game/'modules/SokuRLBridge').mkdir(parents=True)
    evidence.mkdir()
    bridge = game/'modules/SokuRLBridge/SokuRLBridge.dll'
    archive = game/'th123a.dat'
    bridge.write_bytes(b'bridge')
    archive.write_bytes(b'archive')
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    marker = game/'private-runtime-owner.json'
    marker.write_text(json.dumps(dict(game=str(game), bridge_sha256=digest(bridge),
                                      owner={'pid': 1, 'created': 1},
                                      archives={'th123a.dat': digest(archive)})))
    receipt = game/'private-archive-cleanup.json'
    receipt.write_text(json.dumps(dict(status='REMOVED_PRIVATE_ARCHIVES',
                                       source_game_modified=False)))
    monkeypatch.setattr(runtime_storage, 'owner_alive', lambda _: False)
    monkeypatch.setattr(runtime_storage, 'ARCHIVES', ('th123a.dat',))
    monkeypatch.setattr(runtime_storage, 'bind_private_th105', lambda _: None)
    monkeypatch.setattr(runtime_storage, 'STORAGE_ROOT', tmp_path)
    monkeypatch.setattr(runtime_storage.subprocess, 'Popen', lambda *args, **kwargs: None)
    monkeypatch.setattr(psutil, 'process_iter', lambda _: [])

    bo3_native_smoke.reopen_private_game(game, evidence)

    assert not receipt.exists()
    registered = json.loads(marker.read_bytes())
    assert registered['owner']['pid'] == psutil.Process().pid
    assert registered['archives'] == {'th123a.dat': digest(archive)}
    assert len(list(evidence.glob('previous-private-archive-cleanup-*.json'))) == 1
