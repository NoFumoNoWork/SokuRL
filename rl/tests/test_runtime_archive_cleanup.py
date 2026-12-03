import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import runtime_storage as storage


def fixture_game(tmp_path,monkeypatch):
    root=tmp_path/'external';game=root/'runtime-games/job/game'
    game.mkdir(parents=True)
    monkeypatch.setattr(storage,'STORAGE_ROOT',root)
    monkeypatch.setattr(storage,'owner_alive',lambda _:False)
    monkeypatch.setattr(storage.psutil,'process_iter',lambda _:[])
    bridge=game/'modules/SokuRLBridge/SokuRLBridge.dll'
    bridge.parent.mkdir(parents=True);bridge.write_bytes(b'restored')
    (game/'th123a.dat').write_bytes(b'archive')
    (game/'config123.dat').write_bytes(b'private config')
    marker=game/'private-runtime-owner.json'
    spec=dict(schema='private_game_archives_v1',game=str(game),owner={},
        bridge_sha256=storage.file_hash(bridge),archives={'th123a.dat':storage.file_hash(game/'th123a.dat')})
    marker.write_text(json.dumps(spec))
    return game,marker,spec


def test_cleanup_removes_only_finished_private_archives(tmp_path,monkeypatch):
    game,marker,_=fixture_game(tmp_path,monkeypatch)
    assert storage.cleanup_archives(marker)=='REMOVED_PRIVATE_ARCHIVES'
    assert not (game/'th123a.dat').exists()
    assert (game/'config123.dat').read_bytes()==b'private config'


def test_owner_still_running_preserves_archives(tmp_path,monkeypatch):
    game,marker,_=fixture_game(tmp_path,monkeypatch)
    monkeypatch.setattr(storage,'owner_alive',lambda _:True)
    assert storage.cleanup_archives(marker)=='OWNER_RUNNING'
    assert (game/'th123a.dat').exists()


def test_active_game_preserves_archives(tmp_path,monkeypatch):
    game,marker,_=fixture_game(tmp_path,monkeypatch)
    monkeypatch.setattr(storage.psutil,'process_iter',lambda _:[
        SimpleNamespace(info=dict(name='th123.exe'),exe=lambda:str(game/'th123.exe'))])
    assert storage.cleanup_archives(marker)=='GAME_RUNNING'
    assert (game/'th123a.dat').exists()


def test_unrestored_dll_blocks_cleanup(tmp_path,monkeypatch):
    game,marker,_=fixture_game(tmp_path,monkeypatch)
    (game/'modules/SokuRLBridge/SokuRLBridge.dll').write_bytes(b'not restored')
    with pytest.raises(RuntimeError,match='restoration'):storage.cleanup_archives(marker)
    assert (game/'th123a.dat').exists()


def test_private_game_scan_only_opens_matching_processes_and_keeps_unreadable_games(tmp_path, monkeypatch):
    def denied():
        raise storage.psutil.AccessDenied(17)
    def processes(attrs):
        assert attrs == ['name']
        return [SimpleNamespace(info={'name':'system.exe'}), SimpleNamespace(info={'name':'TH123.EXE'},exe=denied)]
    monkeypatch.setattr(storage.psutil, 'process_iter', processes)
    assert storage.private_game_running(tmp_path)


def test_cannot_delete_arbitrary_dat(tmp_path,monkeypatch):
    game,marker,spec=fixture_game(tmp_path,monkeypatch)
    spec['archives']={'config123.dat':storage.file_hash(game/'config123.dat')}
    marker.write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='immutable'):storage.cleanup_archives(marker)
    assert (game/'config123.dat').exists()


def test_original_game_cannot_be_registered(tmp_path,monkeypatch):
    monkeypatch.setattr(storage,'STORAGE_ROOT',tmp_path/'external')
    game=tmp_path/'th123_jp';game.mkdir()
    with pytest.raises(ValueError,match='configured storage root'):storage.register_cleanup(game)
    assert not (game/'private-runtime-owner.json').exists()


def test_shared_asset_store_cannot_be_registered(tmp_path,monkeypatch):
    root=tmp_path/'external';game=root/'runtime-assets/cache';game.mkdir(parents=True)
    monkeypatch.setattr(storage,'STORAGE_ROOT',root)
    with pytest.raises(ValueError,match='shared assets'):storage.register_cleanup(game)
