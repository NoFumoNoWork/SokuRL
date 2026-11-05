"""Private game assets share only immutable original archives, never settings."""
from pathlib import Path
import os
import event_bc


def test_private_game_copies_mutable_dat_and_only_links_three_root_archives(tmp_path,monkeypatch):
    monkeypatch.setattr(event_bc,'ROOT',tmp_path)
    build=tmp_path/'platform/build/bridge/Release/SokuRLBridge.dll';build.parent.mkdir(parents=True);build.write_bytes(b'current bridge')
    source=tmp_path/'template';source.mkdir();(source/'th123.exe').write_bytes(b'fixture, never executed')
    files={'th123a.dat':b'a','th123b.dat':b'b','th123c.dat':b'c','config123.dat':b'configuration','score123.dat':b'score','custom.dat':b'other','nested/th123a.dat':b'nested archive','configex123.ini':b'config'}
    for name,data in files.items():
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    dll=source/'modules/SokuRLBridge/SokuRLBridge.dll';dll.parent.mkdir(parents=True);dll.write_bytes(b'old bridge')
    target=tmp_path/'private';event_bc.private_game(source,target)
    for name,data in files.items():
        left,right=source/name,target/name
        assert right.read_bytes()==data
        if name in {'th123a.dat','th123b.dat','th123c.dat'}:assert os.path.samefile(left,right)
        else:
            assert not os.path.samefile(left,right)
            right.write_bytes(b'changed private file')
            assert left.read_bytes()==data
    assert (target/'modules/SokuRLBridge/SokuRLBridge.dll').read_bytes()==b'current bridge'
    assert dll.read_bytes()==b'old bridge'
