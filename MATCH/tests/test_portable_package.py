"""Offline packaging contracts; never stage the real runtime or launch a game."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import package_portable as pack


def put(root, name, data=b'fixture'):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def wheel(root, extra=None):
    path = root / 'cpu.whl'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('torch-2.9.1+cpu.dist-info/METADATA',
                        'Name: torch\nVersion: 2.9.1+cpu\nRequires-Dist: filelock\n')
        archive.writestr('torch-2.9.1+cpu.dist-info/WHEEL', 'Tag: cp311-cp311-win_amd64\n')
        archive.writestr('torch/__init__.py', '# CPU fixture')
        archive.writestr('torch-2.9.1+cpu.dist-info/licenses/LICENSE', 'license')
        for name, data in (extra or {}).items():
            archive.writestr(name, data)
    return path


def test_closure_uses_cpu_wheel_and_markers_extras():
    records = {
        'app': SimpleNamespace(metadata={'Name':'app'}, version='1',
            requires=['torch==2.9.1', 'addon; extra == "ui"', 'linuxonly; sys_platform == "linux"']),
        'addon': SimpleNamespace(metadata={'Name':'addon'}, version='1', requires=[]),
    }
    result = pack.dependency_closure(['app[ui]'], pack.Package('torch','2.9.1+cpu',()),
        lookup=records.__getitem__, environment={'sys_platform':'win32'})
    assert set(result) == {'app','addon','torch'}
    assert result['torch'].distribution is None


def test_closure_checks_conflicting_versions():
    with pytest.raises(ValueError, match='does not satisfy'):
        pack.dependency_closure(['torch>=3'], pack.Package('torch','2.9.1+cpu',()))


def test_distribution_keeps_libs_and_excludes_external_records(tmp_path):
    source = tmp_path/'site'
    names = ['example/__init__.py','example.libs/runtime.dll','example-1.dist-info/LICENSE',
             'injected.pth','example-1.dist-info/direct_url.json','../../Scripts/example.exe']
    for name in names[:5]:
        put(source, name)
    dist = SimpleNamespace(files=names, locate_file=lambda name:source/name)
    target = tmp_path/'out'
    pack.copy_distribution(pack.Package('example','1',(),dist), target)
    assert {p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()} == set(names[:3])


def test_cpu_wheel_preserves_licenses_and_strips_pth(tmp_path):
    path = wheel(tmp_path, {'bad.pth':'external', 'torch.data/purelib/extra.py':'pass'})
    pack.extract_cpu_wheel(path, tmp_path/'out')
    assert (tmp_path/'out/extra.py').is_file()
    assert (tmp_path/'out/torch-2.9.1+cpu.dist-info/licenses/LICENSE').is_file()
    assert not (tmp_path/'out/bad.pth').exists()


@pytest.mark.parametrize('member', ['../escape.py','/absolute.py','torch/lib/cudart64.dll'])
def test_cpu_wheel_rejects_unsafe_payload(tmp_path, member):
    with pytest.raises(ValueError):
        pack.extract_cpu_wheel(wheel(tmp_path, {member:'bad'}), tmp_path/'out')


def test_core_isolated_paths_tk_and_retained_dll_handles(tmp_path, monkeypatch):
    prefix, target = tmp_path/'prefix', tmp_path/'portable'
    for name in ['python.exe','pythonw.exe','python311.dll','python3.dll','ucrtbase.dll',
                 'LICENSE_PYTHON.txt','Lib/os.py','Lib/site-packages/leak.py',
                 'Lib/test/test_fake.py','DLLs/_tkinter.pyd','Library/bin/tcl86t.dll',
                 'Library/lib/tcl8.6/init.tcl','Library/lib/tk8.6/tk.tcl']:
        put(prefix, name)
    pack.copy_python_core(prefix, target)
    assert (target/'python311._pth').read_text().splitlines() == ['.','DLLs','Lib','Lib/site-packages','import site']
    assert not (target/'Lib/site-packages/leak.py').exists()
    assert not (target/'Lib/test').exists()
    handles = []
    def add_directory(path):
        handle = object()
        handles.append(handle)
        return handle
    monkeypatch.setattr(pack.os, 'add_dll_directory', add_directory, raising=False)
    monkeypatch.delenv('TCL_LIBRARY', raising=False)
    monkeypatch.delenv('TK_LIBRARY', raising=False)
    # Keep environment changes made by sitecustomize inside this test.
    monkeypatch.setattr(pack.os, 'environ', dict(pack.os.environ))
    custom = target/'Lib/site-packages/sitecustomize.py'
    scope = {'__file__':str(custom)}
    exec(compile(custom.read_text(), str(custom), 'exec'), scope)
    assert len(handles) == 2 and scope['_DLL_HANDLES'] == handles
    assert Path(pack.os.environ['TCL_LIBRARY']) == target/'Library/lib/tcl8.6'
    assert Path(pack.os.environ['TK_LIBRARY']) == target/'Library/lib/tk8.6'


def test_app_keeps_god_json_game_runtime_and_empty_models(tmp_path, monkeypatch):
    root, target = tmp_path/'repo', tmp_path/'MATCH'
    required = [*pack.APP_JSON,'rl/config/game_control.yaml','rl/run.py',
        'rl/tools/game_runtime/__init__.py','rl/tools/game_runtime/identity.py',
        'rl/tools/human_passive_worker.py','rl/config/opponents/passive/responsive_keepaway.ai',
        'rl/config/opponents/passive/responsive_common.lua',
        'platform/src/example.py','platform/tools/example.py','MATCH/launch.py',
        'MATCH/model_catalog.json',
        'MATCH/start_match.cmd','MATCH/patch/d3d9.dll','MATCH/patch/SokuRLBridge.dll',
        'th123_jp/modules/MemoryPatch/MemoryPatch.dll',
        'th123_jp/modules/WindowResizer/WindowResizer.dll',
        'third_party/th123_ai/package/th123ai/script/Marisa/main.ai',
        'third_party/th123_ai/source/th123_ai/api.ai',
        'third_party/th123_ai/package/th123ai/Readme.txt']
    for name in required:
        put(root, name)
    monkeypatch.setattr(pack, 'WINDOW_RESIZER_SHA256', hashlib.sha256(b'fixture').hexdigest())
    put(root, 'rl/tools/private.json')
    put(root, 'rl/src/private.json')
    put(root, 'MATCH/config.toml', b'secret local paths')
    pack.copy_app(root, target)
    for name in pack.APP_JSON:
        assert (target/'runtime/app'/name).read_bytes() == b'fixture'
    assert (target/'runtime/app/rl/tools/game_runtime/identity.py').is_file()
    assert (target/'runtime/app/rl/tools/human_passive_worker.py').is_file()
    assert (target/'runtime/app/rl/config/opponents/passive/responsive_common.lua').is_file()
    assert (target/'model_catalog.json').read_bytes() == b'fixture'
    assert not (target/'runtime/app/rl/tools/private.json').exists()
    assert not (target/'runtime/app/rl/src/private.json').exists()
    assert not (target/'config.toml').exists()
    assert list((target/'models').iterdir()) == []
    assert (target/'patch/WindowResizer.dll').read_bytes() == b'fixture'
    assert (target/'licenses/th123_ai/package/th123ai/Readme.txt').is_file()


def pe(machine=0x14c):
    data = bytearray(70)
    data[:2] = b'MZ'
    data[60:64] = (64).to_bytes(4, 'little')
    data[64:70] = b'PE\0\0' + machine.to_bytes(2, 'little')
    return bytes(data)


def test_crt_copies_all_dlls_and_records_hashes(tmp_path):
    source = tmp_path/'crt'
    for name in ['msvcp140.dll','vcruntime140.dll','concrt140.dll']:
        put(source, name, pe())
    receipt = pack.copy_x86_crt(source, tmp_path/'MATCH')
    assert receipt['architecture'] == 'x86'
    for name, digest in receipt['files'].items():
        assert pack.sha256(tmp_path/'MATCH/patch/x86'/name) == digest


@pytest.mark.parametrize('machine', [0x8664, 0xaa64])
def test_crt_rejects_wrong_architecture(tmp_path, machine):
    for name in ['msvcp140.dll','vcruntime140.dll']:
        put(tmp_path/'crt', name, pe(machine))
    with pytest.raises(ValueError, match='x86'):
        pack.copy_x86_crt(tmp_path/'crt', tmp_path/'MATCH')


def handoff(root):
    checkpoint = b'original checkpoint bytes'
    digest = hashlib.sha256(checkpoint).hexdigest()
    put(root, 'final.zip', checkpoint)
    put(root, 'environment.yaml', b'original: environment\r\n')
    pack.json_file(root/'report.json', dict(status='VERIFIED_CHECKPOINT_HANDOFF',
                   cumulative_completed=2900, final_sha256=digest))
    return digest


def test_model_archive_original_bytes_only(tmp_path):
    source = tmp_path/'handoff'
    digest = handoff(source)
    put(source, 'editor_state.json', b'excluded')
    output = tmp_path/'PPO2900.zip'
    pack.package_model(source, output, expected_sha=digest)
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {'PPO2900/model.zip','PPO2900/environment.yaml','PPO2900/metadata.json'}
        assert archive.read('PPO2900/model.zip') == (source/'final.zip').read_bytes()
        assert archive.read('PPO2900/environment.yaml') == (source/'environment.yaml').read_bytes()
        assert json.loads(archive.read('PPO2900/metadata.json'))['checkpoint_sha256'] == digest


def test_model_rejects_modified_checkpoint(tmp_path):
    digest = handoff(tmp_path/'source')
    put(tmp_path/'source', 'final.zip', b'modified')
    with pytest.raises(ValueError, match='hash mismatch'):
        pack.package_model(tmp_path/'source', tmp_path/'model.zip', expected_sha=digest)
    assert not (tmp_path/'model.zip').exists()


def test_archive_keeps_empty_models_and_refuses_overwrite(tmp_path):
    package = tmp_path/'MATCH'
    (package/'models').mkdir(parents=True)
    put(package, 'launch.py')
    output = tmp_path/'MATCH.zip'
    pack.archive_tree(package, output)
    with zipfile.ZipFile(output) as archive:
        assert 'MATCH/models/' in archive.namelist()
    with pytest.raises(FileExistsError):
        pack.archive_tree(package, output)
