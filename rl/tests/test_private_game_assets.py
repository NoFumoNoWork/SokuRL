"""Private game assets share only immutable original archives, never settings."""
from pathlib import Path
import os
import event_bc
import runtime_storage


def test_private_game_keeps_bytes_external_and_shares_only_immutable_archives(tmp_path,monkeypatch):
    monkeypatch.setattr(event_bc,'ROOT',tmp_path)
    external=tmp_path/'external'
    monkeypatch.setattr(runtime_storage,'STORAGE_ROOT',external)
    monkeypatch.setattr(runtime_storage.subprocess,'Popen',lambda *a, **kw: None)
    build=tmp_path/'platform/build/bridge/Release/SokuRLBridge.dll';build.parent.mkdir(parents=True);build.write_bytes(b'current bridge')
    source=tmp_path/'template';source.mkdir();(source/'th123.exe').write_bytes(b'fixture, never executed')
    files={'th123a.dat':b'a','th123b.dat':b'b','th123c.dat':b'c','config123.dat':b'configuration','score123.dat':b'score','custom.dat':b'other','nested/th123a.dat':b'nested archive','configex123.ini':b'config'}
    for name,data in files.items():
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    dll=source/'modules/SokuRLBridge/SokuRLBridge.dll';dll.parent.mkdir(parents=True);dll.write_bytes(b'old bridge')
    files['th105/th105a.dat']=b'th105 immutable archive'
    p=source/'th105/th105a.dat';p.parent.mkdir();p.write_bytes(files['th105/th105a.dat'])
    files['configex123.ini']=b'[th105path]\r\npath="old/game/th105"\r\n[other]\r\nvalue=1\r\n'
    (source/'configex123.ini').write_bytes(files['configex123.ini'])
    for name in ('th105b.dat','th105c.dat'):
        files['th105/'+name]=b'legacy archive'
        (source/'th105'/name).write_bytes(b'legacy archive')
    target=external/'runtime-games/private';event_bc.private_game(source,target)
    other=external/'runtime-games/other';event_bc.private_game(source,other)
    for name,data in files.items():
        left,right=source/name,target/name
        if name == 'configex123.ini':
            assert str(target/'th105').encode('mbcs') in right.read_bytes()
            assert b'old/game' not in right.read_bytes()
            assert b'[other]\r\nvalue=1\r\n' in right.read_bytes()
            assert left.read_bytes()==data
            continue
        assert right.read_bytes()==data
        if name in {'th123a.dat','th123b.dat','th123c.dat','th105/th105a.dat','th105/th105b.dat','th105/th105c.dat'}:
            assert os.path.samefile(right,other/name)
            assert not os.path.samefile(left,right)
        else:
            assert not os.path.samefile(left,right)
            right.write_bytes(b'changed private file')
            assert left.read_bytes()==data
    assert (target/'modules/SokuRLBridge/SokuRLBridge.dll').read_bytes()==b'current bridge'
    assert dll.read_bytes()==b'old bridge'


def test_local_game_routes_to_external_storage(tmp_path,monkeypatch):
    external=tmp_path/'external'
    monkeypatch.setattr(runtime_storage,'STORAGE_ROOT',external)
    local=tmp_path/'rl/runs/example/game'
    actual,alias=runtime_storage.game_destination(local,tmp_path)
    assert actual==external/'runtime-games/example/game'
    assert alias==local


def test_export_output_rejects_storage_roots_and_unrelated_paths(tmp_path,monkeypatch):
    external=tmp_path/'external'
    monkeypatch.setattr(runtime_storage,'STORAGE_ROOT',external)
    assert runtime_storage.output_allowed(external/'runs/export',tmp_path)
    assert not runtime_storage.output_allowed(external/'runs',tmp_path)
    assert not runtime_storage.output_allowed(tmp_path/'unrelated',tmp_path)
    assert runtime_storage.native_output_allowed(external/'runs/export')
    assert not runtime_storage.native_output_allowed(tmp_path/'rl/runs/export')
