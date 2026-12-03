"""Archive deduplication uses installed bytes and recoverable prior receipts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from threading import Barrier
from pathlib import Path

import pytest

import bo3_native_smoke
import runtime_storage as storage


def setup_store(tmp_path, monkeypatch):
    root = tmp_path/'store'
    game = root/'runs'/'trial'/'game'
    (game/'modules/SokuRLBridge').mkdir(parents=True)
    (game/'modules/SokuRLBridge/SokuRLBridge.dll').write_bytes(b'bridge')
    monkeypatch.setattr(storage, 'STORAGE_ROOT', root)
    monkeypatch.setattr(storage, 'ARCHIVES', ('th123a.dat',))
    monkeypatch.setattr(storage.psutil, 'process_iter', lambda attrs: [])
    monkeypatch.setattr(storage, 'owner_alive', lambda _:False)
    monkeypatch.setattr(storage.subprocess, 'Popen', lambda *a, **kw: None)
    return root, game


def test_warm_template_reads_final_hardlink_once_and_cleanup_rehashes(tmp_path, monkeypatch):
    root, game = setup_store(tmp_path, monkeypatch)
    data = b'actual archive'
    digest = hashlib.sha256(data).hexdigest()
    name = 'th123a.dat'
    cache = storage.archive_cache_path(name, digest)
    cache.parent.mkdir(parents=True)
    cache.write_bytes(data)
    template = root/'template'/name
    template.parent.mkdir()
    os.link(cache, template)
    reads = []
    original = storage.file_hash
    def count(path):
        if path.suffix == '.dat':
            reads.append(path)
        return original(path)
    monkeypatch.setattr(storage, 'file_hash', count)
    expected = storage.link_template_archive(template, game/name, name)
    storage.register_cleanup(game, expected_archives={name:expected})
    assert reads == [game/name]
    assert os.path.samefile(cache, game/name)
    marker = game/'private-runtime-owner.json'
    assert json.loads(marker.read_bytes())['archives'] == {name:digest}
    (game/name).write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='identity changed'):
        storage.cleanup_archives(marker)
    assert reads == [game/name, game/name]
    assert (game/name).exists()


def test_reopen_recovers_sha_and_watchdog_failures_without_changing_old_owner(tmp_path, monkeypatch):
    _, game = setup_store(tmp_path, monkeypatch)
    monkeypatch.setattr(storage, 'bind_private_th105', lambda *_:None)
    data = b'old archive'
    digest = hashlib.sha256(data).hexdigest()
    name = 'th123a.dat'
    cache = storage.archive_cache_path(name, digest)
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b'corrupt')
    marker = game/'private-runtime-owner.json'
    receipt = game/'private-archive-cleanup.json'
    old_marker = json.dumps(dict(game=str(game), owner=dict(pid=102,created=100),
                                 bridge_sha256=hashlib.sha256(b'bridge').hexdigest(),
                                 archives={name:digest})).encode()
    old_receipt = b'{"status":"REMOVED_PRIVATE_ARCHIVES","source_game_modified":false}'
    marker.write_bytes(old_marker)
    receipt.write_bytes(old_receipt)
    with pytest.raises(RuntimeError, match='SHA-256 differs'):
        bo3_native_smoke.reopen_private_game(game, game.parent)
    assert (marker.read_bytes(), receipt.read_bytes()) == (old_marker, old_receipt)
    assert not (game/name).exists()
    cache.write_bytes(data)

    def broken_watchdog(*args, **kwargs):
        raise OSError('not available')
    with monkeypatch.context() as patch:
        patch.setattr(storage.subprocess, 'Popen', broken_watchdog)
        with pytest.raises(OSError, match='not available'):
            bo3_native_smoke.reopen_private_game(game, game.parent)
    assert (marker.read_bytes(), receipt.read_bytes()) == (old_marker, old_receipt)
    assert not (game/name).exists()
    bo3_native_smoke.reopen_private_game(game, game.parent)
    assert not receipt.exists()
    assert json.loads(marker.read_bytes())['archives'] == {name:digest}
    assert (game/name).samefile(cache)


def test_concurrent_cold_cache_publication_keeps_both_private_hardlinks(tmp_path, monkeypatch):
    root, _ = setup_store(tmp_path, monkeypatch)
    name = 'th123a.dat'
    source = root/name
    source.write_bytes(b'unshared template bytes')
    digest = storage.file_hash(source)
    cache = storage.archive_cache_path(name, digest)
    barrier = Barrier(2, timeout=5)
    original_link = os.link
    def synchronize(src, dst):
        if Path(dst) == cache:
            barrier.wait()
        return original_link(src, dst)
    monkeypatch.setattr(os, 'link', synchronize)
    outputs = [root/'copy1.dat', root/'copy2.dat']
    with ThreadPoolExecutor(2) as executor:
        jobs = [executor.submit(storage.link_template_archive, source, target, name) for target in outputs]
        assert [job.result() for job in jobs] == [digest, digest]
    assert all(os.path.samefile(target, cache) and storage.file_hash(target) == digest for target in outputs)
    assert not os.path.samefile(source, cache)
    assert list(cache.parent.iterdir()) == [cache]
