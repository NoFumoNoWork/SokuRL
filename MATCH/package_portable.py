"""Stage an offline Windows/CPU MATCH runtime and a separately verified PPO2900.

Run with the prepared Python3.11 Conda interpreter. No installer, network access,
game launch or model execution occurs. --no-archive leaves MATCH for relocation
tests; archive_tree() can create its ZIP after those tests are accepted.
"""
import argparse
from dataclasses import dataclass
from email import message_from_bytes
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tomllib
import zipfile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version
from match_patch_runtime import WINDOW_RESIZER_SHA256
from match_panel_config import model_catalog


ROOT = Path(__file__).resolve().parents[1]
RELEASES = Path('P:/SokuRL/releases')
MODEL_SHA = '7c56b70e8331b0287b96083e0e154c57e057b4160225cb641fd4ea644bb57131'
X86_CRT = Path('T:/VisualStudio/VC/Redist/MSVC/14.51.36231/x86/Microsoft.VC145.CRT')
APP_JSON = ('rl/src/soku_rl/policy/god/card_only_gates.json',
            'rl/src/soku_rl/policy/god/pure_guard_order.json')
ROOT_REQUIREMENTS = ('torch==2.9.1+cpu', 'stable-baselines3==2.9.0', 'sb3-contrib==2.9.0',
                     'omegaconf', 'lupa==2.6', 'psutil==7.2.2', 'packaging')
SKIP_DIRS = {'.git', '__pycache__', '.pytest_cache', 'test', 'tests', 'logs', 'runs'}
SKIP_NAMES = {'agents.md', 'sitecustomize.py', 'usercustomize.py', 'direct_url.json', '.env'}
GPU_DLL = re.compile(r'(cuda|cublas|cudnn|cufft|curand|cusolver|cusparse|nvrtc|nvjitlink)', re.I)
NOTICE_NAME = re.compile(r'^(licen[sc]e|copying|notice|copyright|readme)([._-].*)?$', re.I)

SITECUSTOMIZE = '''"""Relocatable DLL and Tcl discovery; no external Python search paths."""
import os
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]
_DLL_HANDLES = []
if hasattr(os, "add_dll_directory"):
    for _relative in ("Library/bin", "DLLs"):
        _directory = _ROOT / _relative
        if _directory.is_dir():
            _DLL_HANDLES.append(os.add_dll_directory(str(_directory)))
for _key, _relative in (("TCL_LIBRARY", "Library/lib/tcl8.6"), ("TK_LIBRARY", "Library/lib/tk8.6")):
    if (_ROOT / _relative).is_dir():
        os.environ.setdefault(_key, str(_ROOT / _relative))
'''


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_file(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def included(relative):
    p = PurePosixPath(str(relative).replace('\\','/'))
    return (not any(part.lower() in SKIP_DIRS for part in p.parts)
            and p.name.lower() not in SKIP_NAMES
            and p.suffix.lower() not in {'.pyc','.pyo','.pth','.pdb','.dat','.key'}
            and not p.name.lower().startswith('.env.'))


def copy_file(source, destination):
    source, destination = Path(source), Path(destination)
    if source.is_symlink():
        raise ValueError(f'Refusing source symlink: {source}')
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise ValueError(f'Conflicting payload files: {destination}')
        return
    shutil.copyfile(source, destination)


def copy_tree(source, destination, *, python_only=False, extra_skip=()):
    source, destination = Path(source), Path(destination)
    if not source.is_dir() or source.is_symlink():
        raise ValueError(f'Expected real source directory: {source}')
    for root, dirs, files in os.walk(source):
        directory = Path(root)
        dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP_DIRS | set(extra_skip))
        if any((directory/d).is_symlink() for d in dirs):
            raise ValueError(f'Refusing directory symlink under {directory}')
        for name in sorted(files):
            path = directory/name
            relative = path.relative_to(source)
            if included(relative) and (not python_only or path.suffix == '.py'):
                if path.suffix.lower() == '.exe':
                    raise ValueError(f'Unexpected executable in application/source tree: {path}')
                copy_file(path, destination/relative)


@dataclass
class Package:
    name: str
    version: str
    requirements: tuple
    distribution: object = None


def wheel_package(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metas = [n for n in names if n.endswith('.dist-info/METADATA')]
        if len(metas) != 1:
            raise ValueError('One Torch wheel metadata record required')
        info = message_from_bytes(archive.read(metas[0]))
        tags = message_from_bytes(archive.read(metas[0].rsplit('/',1)[0]+'/WHEEL'))
        if (canonicalize_name(info['Name']) != 'torch' or info['Version'] != '2.9.1+cpu'
                or 'cp311-cp311-win_amd64' not in tags.get_all('Tag', [])):
            raise ValueError('Exact Torch2.9.1+cpu CPython3.11 WindowsAMD64 wheel required')
        if any(n.lower().endswith(('.dll','.pyd')) and GPU_DLL.search(PurePosixPath(n).name) for n in names):
            raise ValueError('CUDA native binary found inside CPU wheel')
        return Package('torch', info['Version'], tuple(info.get_all('Requires-Dist', [])))


def dependency_closure(requirements, torch_package, *, lookup=metadata.distribution, environment=None):
    """Respect markers, requested extras and every incoming version constraint."""
    environment = dict(default_environment() if environment is None else environment)
    selected, expanded = {}, {}
    queue = [Requirement(text) for text in requirements]
    while queue:
        requirement = queue.pop(0)
        if requirement.marker and not requirement.marker.evaluate(dict(environment, extra='')):
            continue
        if requirement.url:
            raise ValueError('Direct-URL dependencies require an explicit vendoring decision')
        key = canonicalize_name(requirement.name)
        if key.startswith(('nvidia-', 'cuda-')) or key == 'triton':
            raise ValueError('GPU dependency in CPU closure: '+key)
        if key not in selected:
            if key == 'torch':
                selected[key] = torch_package
            else:
                dist = lookup(requirement.name)
                selected[key] = Package(dist.metadata['Name'], dist.version, tuple(dist.requires or ()), dist)
        package = selected[key]
        if requirement.specifier and not requirement.specifier.contains(Version(package.version), prereleases=True):
            raise ValueError(f'Installed {package.name}=={package.version} does not satisfy {requirement}')
        extras = set(requirement.extras) | {''} | expanded.get(key, set())
        if expanded.get(key) == extras:
            continue
        expanded[key] = extras
        for text in package.requirements:
            child = Requirement(text)
            if child.marker and not any(child.marker.evaluate(dict(environment, extra=extra)) for extra in extras):
                continue
            # Its marker has been evaluated in the declaring package's extra context.
            child.marker = None
            queue.append(child)
    return selected


def project_requirements(root):
    requirements = list(ROOT_REQUIREMENTS)
    for name in ('rl','platform'):
        data = tomllib.loads((Path(root)/name/'pyproject.toml').read_text(encoding='utf-8'))
        for text in data['project'].get('dependencies', []):
            if canonicalize_name(Requirement(text).name) not in {'sokurl-platform','sokurl-learning'}:
                requirements.append(text)
    return requirements


def copy_distribution(package, destination):
    dist = package.distribution
    if dist is None or dist.files is None:
        raise ValueError('Installed file inventory missing: '+package.name)
    source = Path(dist.locate_file('')).resolve()
    copied = 0
    for entry in dist.files:
        relative = PurePosixPath(str(entry).replace('\\','/'))
        # Pip RECORD often lists ../../Scripts. Only site-packages-relative data
        # is vendored, including sibling numpy.libs and package metadata/licenses.
        if relative.is_absolute() or '..' in relative.parts or ':' in str(relative) or not included(relative):
            continue
        path = Path(dist.locate_file(entry))
        if not path.resolve().is_relative_to(source):
            raise ValueError('Distribution file escaped its site-packages root')
        if path.suffix.lower() == '.exe':
            # Dependency helper executables are not used by the inference worker.
            continue
        if path.suffix.lower() in ('.dll','.pyd') and GPU_DLL.search(path.name):
            raise ValueError('GPU native binary in dependency closure: '+str(path))
        copy_file(path, Path(destination)/Path(*relative.parts))
        copied += 1
    if not copied:
        raise ValueError('Empty installed distribution: '+package.name)


def extract_cpu_wheel(wheel, destination):
    wheel_package(wheel)
    seen = set()
    with zipfile.ZipFile(wheel) as archive:
        for item in archive.infolist():
            p = PurePosixPath(item.filename)
            if ('\\' in item.filename or p.is_absolute() or '..' in p.parts or ':' in item.filename
                    or stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError('Unsafe wheel member: '+item.filename)
            if item.is_dir() or not included(p):
                continue
            if p.parts[0].endswith('.data'):
                if len(p.parts) < 3 or p.parts[1] not in ('purelib','platlib'):
                    continue
                p = PurePosixPath(*p.parts[2:])
            key = str(p).casefold()
            if key in seen:
                raise ValueError('Duplicate wheel destination: '+str(p))
            seen.add(key)
            target = Path(destination).joinpath(*p.parts)
            if target.exists():
                raise ValueError('Wheel extraction would overwrite: '+str(target))
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open('xb') as output:
                shutil.copyfileobj(source, output)


def copy_python_core(prefix, destination, *, keep_tk=True):
    prefix, destination = Path(prefix), Path(destination)
    for name in ('python.exe','pythonw.exe','python311.dll','python3.dll'):
        copy_file(prefix/name, destination/name)
    for path in sorted(prefix.iterdir()):
        if path.is_file() and (path.suffix.lower() == '.dll' or NOTICE_NAME.match(path.stem)):
            if GPU_DLL.search(path.name):
                raise ValueError('Unexpected GPU DLL in Python core')
            copy_file(path, destination/path.name)
    copy_tree(prefix/'Lib', destination/'Lib', extra_skip=('site-packages','venv','ensurepip'))
    for relative in ('DLLs','Library/bin'):
        source = prefix/relative
        if not source.is_dir():
            raise ValueError('Conda runtime directory missing: '+str(source))
        for path in sorted(source.iterdir()):
            if path.is_file() and path.suffix.lower() in ('.dll','.pyd') and not GPU_DLL.search(path.name):
                copy_file(path, destination/relative/path.name)
    if keep_tk:
        for relative in ('Library/lib/tcl8.6','Library/lib/tk8.6'):
            copy_tree(prefix/relative, destination/relative)
        if (prefix/'Library/lib/tcl8').is_dir():
            copy_tree(prefix/'Library/lib/tcl8', destination/'Library/lib/tcl8')
    for folder in ('Library/share/doc','Library/share/licenses'):
        source = prefix/folder
        if source.is_dir():
            for path in sorted(source.rglob('*')):
                if path.is_file() and NOTICE_NAME.match(path.name):
                    copy_file(path, destination/'licenses'/path.relative_to(prefix))
    (destination/'python311._pth').write_text('.\nDLLs\nLib\nLib/site-packages\nimport site\n', encoding='ascii')
    custom = destination/'Lib/site-packages/sitecustomize.py'
    custom.parent.mkdir(parents=True, exist_ok=True)
    custom.write_text(SITECUSTOMIZE, encoding='utf-8')


def copy_app(root, package):
    root, package = Path(root), Path(package)
    app = package/'runtime/app'
    copy_tree(root/'rl/config', app/'rl/config')
    for relative in ('rl/src','platform/src','rl/tools','platform/tools'):
        copy_tree(root/relative, app/relative, python_only=True)
    # God reads these adjacent resources at import/runtime. game_runtime is a
    # Python package under tools and is copied recursively above, not flattened.
    for relative in APP_JSON:
        copy_file(root/relative, app/relative)
    copy_file(root/'rl/run.py', app/'rl/run.py')
    for path in sorted((root/'MATCH').glob('*.py')):
        if path.name != 'package_portable.py':
            copy_file(path, package/path.name)
    copy_file(root/'MATCH/model_catalog.json', package/'model_catalog.json')
    copy_file(root/'MATCH/start_match.cmd', package/'start_match.cmd')
    for name in ('d3d9.dll','SokuRLBridge.dll'):
        copy_file(root/'MATCH/patch'/name, package/'patch'/name)
    resizer = root/'th123_jp/modules/WindowResizer/WindowResizer.dll'
    if sha256(resizer) != WINDOW_RESIZER_SHA256:
        raise ValueError('WindowResizer build failed SHA-256 validation')
    copy_file(resizer, package/'patch/WindowResizer.dll')
    copy_file(root/'th123_jp/modules/MemoryPatch/MemoryPatch.dll', package/'patch/MemoryPatch.dll')
    third = root/'third_party/th123_ai'
    copy_tree(third/'package/th123ai/script', app/'third_party/th123_ai/package/th123ai/script')
    copy_file(third/'source/th123_ai/api.ai', app/'third_party/th123_ai/source/th123_ai/api.ai')
    # Public companion data/technical notices, never the historical EXE/DLL.
    for path in sorted((third/'source').glob('*.txt')):
        copy_file(path, app/'third_party/th123_ai/source'/path.name)
    for path in sorted(third.rglob('*')):
        if path.is_file() and NOTICE_NAME.match(path.name) and '.git' not in path.parts:
            copy_file(path, package/'licenses/th123_ai'/path.relative_to(third))
    for relative in ('third_party/SokuMods/LICENSE','third_party/SokuMods/SokuLib/LICENSE'):
        if (root/relative).is_file():
            copy_file(root/relative, package/'licenses'/relative)
    own = []
    for path in sorted(root.iterdir()):
        if path.is_file() and re.match(r'^(licen[sc]e|copying|notice)([._-].*)?$', path.name, re.I):
            copy_file(path, package/'licenses/project'/path.name)
            own.append(path.name)
    (package/'models').mkdir(parents=True)
    return own


def copy_x86_crt(source, package):
    source = Path(source)
    files = sorted(source.glob('*.dll'))
    if not {'msvcp140.dll', 'vcruntime140.dll'} <= {p.name.lower() for p in files}:
        raise ValueError('x86 CRT requires msvcp140.dll and vcruntime140.dll')
    for path in files:
        # Reject accidental x64 Redist selection before publishing any receipt.
        with path.open('rb') as stream:
            if stream.read(2) != b'MZ':
                raise ValueError('CRT is not a PE DLL: '+str(path))
            stream.seek(0x3c)
            offset = int.from_bytes(stream.read(4), 'little')
            stream.seek(offset)
            if stream.read(6) != b'PE\x00\x00\x4c\x01':
                raise ValueError('CRT must be x86: '+str(path))
        copy_file(path, Path(package)/'patch/x86'/path.name)
    return dict(source=str(source.resolve()), architecture='x86',
                files={p.name:sha256(p) for p in files})


def package_model(source, output, name='PPO2900', *, expected_sha=MODEL_SHA):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', name):
        raise ValueError('Model name must be a single safe directory name')
    source, output = Path(source), Path(output)
    receipt = json.loads((source/'report.json').read_text(encoding='utf-8-sig'))
    if (receipt.get('status') not in ('VERIFIED_CHECKPOINT_HANDOFF','PASS_TRAINING')
            or receipt.get('cumulative_completed') != 2900 or receipt.get('final_sha256') != expected_sha):
        raise ValueError('Source must bind the verified exact2900 handoff checkpoint')
    model, environment = source/'final.zip', source/'environment.yaml'
    if sha256(model) != expected_sha:
        raise ValueError('PPO2900 original checkpoint hash mismatch')
    description = dict(name=name, checkpoint_games=2900, checkpoint_sha256=expected_sha,
        environment_sha256=sha256(environment), source_handoff=str(source),
        source_report_sha256=sha256(source/'report.json'), source_status=receipt['status'],
        original_bytes=True, observation_width=1547, actions=63, decision_frames=4,
        architecture='factual history; separate actor/critic LSTM256',
        installation=f'Extract this ZIP into MATCH/models; expect MATCH/models/{name}/model.zip')
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(model, f'{name}/model.zip')
        archive.write(environment, f'{name}/environment.yaml')
        archive.writestr(f'{name}/metadata.json', json.dumps(description, indent=2)+'\n')
    # Verify the archive payload bytes, rather than trusting names or the source receipt alone.
    with zipfile.ZipFile(output) as archive:
        for member, expected in ((f'{name}/model.zip',expected_sha),
                                 (f'{name}/environment.yaml',description['environment_sha256'])):
            with archive.open(member) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
                    raise RuntimeError('Archived model/environment identity mismatch')
    return description


def archive_tree(package, output):
    package, output = Path(package), Path(output)
    if output.resolve().is_relative_to(package.resolve()):
        raise ValueError('Archive must be outside its payload tree')
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(package.rglob('*')):
            relative = path.relative_to(package)
            if relative.parts[0] == 'models' and len(relative.parts) > 1:
                continue  # Model ZIPs are distributed and verified separately.
            if path.is_symlink():
                raise ValueError('Payload symlink cannot be archived')
            archive.write(path, str(Path(package.name)/path.relative_to(package)))


def build(args):
    if sys.platform != 'win32' or sys.version_info[:2] != (3,11):
        raise ValueError('Build with the prepared Windows Python3.11 interpreter')
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(RELEASES.resolve()):
        raise ValueError('Fresh P:/SokuRL/releases output directory required')
    torch_package = wheel_package(args.torch_wheel)
    dependencies = dependency_closure(project_requirements(ROOT), torch_package)
    output.mkdir(parents=True)
    package = output/'MATCH'
    runtime = package/'runtime/python'
    copy_python_core(Path(sys.prefix), runtime, keep_tk=args.keep_tk)
    site = runtime/'Lib/site-packages'
    for key, dependency in sorted(dependencies.items()):
        if key != 'torch':
            copy_distribution(dependency, site)
    extract_cpu_wheel(args.torch_wheel, site)
    own_licenses = copy_app(ROOT, package)
    crt = copy_x86_crt(args.x86_crt, package)
    catalog = model_catalog(ROOT/'MATCH/model_catalog.json')
    if args.model_name not in catalog or catalog[args.model_name]['worker'] in ('god', 'passive'):
        raise ValueError('Portable model must be listed in model_catalog.json')
    disabled = catalog[args.model_name]['card_modes'] == [0]
    config = ('[game]\nexecutable = ""\nsession_directory = "%LOCALAPPDATA%/SokuRL/MATCH/sessions"\n'
              f'disable_cards = {str(disabled).lower()}\n\n[model]\n'+f'name = {json.dumps(args.model_name)}\n'
              'seat = "P2"\nsample = false\n')
    for name in ('config.toml','config.example.toml'):
        (package/name).write_text(config,encoding='utf-8')
    model = package_model(args.model_source, output/f'{args.model_name}.zip', args.model_name)
    (package/'README.txt').write_text(
        'SokuRL MATCH - offline Windows 10/11 x64 / CPU runtime\n'
        'Requires the Windows Universal C Runtime (UCRT) included with Windows 10/11.\n'
        'App-local x86 Visual C++ runtime DLLs are bundled under patch/x86.\n\n'
        '1. Extract MATCH.zip to a writable folder. Keep its runtime and patch folders together.\n'
        f'2. Extract {args.model_name}.zip into MATCH/models. The resulting path must be\n'
        f'   MATCH/models/{args.model_name}/model.zip (with environment.yaml beside it).\n'
        '3. Run start_match.cmd. Choose your own original TH123 1.10a th123.exe.\n'
        '   Required game EXE/DAT assets are not included. No Python or network installation is needed.\n'
        '4. Select the model and AI seat. The AI-controlled character must be Marisa.\n'
        '   The private game window can be resized by dragging its border in windowed mode.\n'
        '   Sessions/logs/replays use %LOCALAPPDATA%/SokuRL/MATCH/sessions by default.\n\n'
        'Do not move only the launcher; move the entire MATCH directory. Models ship separately.\n'
        'Python application sources are under runtime/app. Dependency licenses remain in\n'
        'runtime/python/Lib/site-packages/*.dist-info; other notices are under licenses.\n'
        'manifest.json records file hashes and build provenance; packaging alone is not\n'
        'a relocated UI/native-runtime acceptance test.\n', encoding='utf-8')
    def git(*command):
        result = subprocess.run(['git', *command],cwd=ROOT,capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError('Cannot record source provenance: '+result.stderr)
        return result.stdout.strip()
    files = {p.relative_to(package).as_posix():dict(sha256=sha256(p),bytes=p.stat().st_size)
             for p in sorted(package.rglob('*')) if p.is_file()}
    manifest = dict(schema='sokurl_match_portable_v1', validation='NOT_RUN', python=sys.version,
        cpu_only=True, keep_tk=args.keep_tk, x86_crt=crt, source_commit=git('rev-parse','HEAD'),
        source_dirty=git('--no-optional-locks','status','--short'),
        builder_sha256=sha256(__file__), torch_wheel=args.torch_wheel.name,
        torch_wheel_sha256=sha256(args.torch_wheel), project_license_files=own_licenses,
        dependencies={k:dict(name=v.name,version=v.version,requirements=v.requirements,
                            origin='CPU wheel' if k=='torch' else 'installed distribution inventory')
                      for k,v in sorted(dependencies.items())}, model=model, files=files)
    json_file(package/'manifest.json',manifest)
    if not args.no_archive:
        archive_tree(package,output/'MATCH.zip')
    result = dict(package=str(package), model_zip=str(output/f'{args.model_name}.zip'),
                  match_zip=None if args.no_archive else str(output/'MATCH.zip'), validation='NOT_RUN')
    json_file(output/'build-result.json',result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--torch-wheel',type=Path,required=True)
    parser.add_argument('--model-source',type=Path,required=True)
    parser.add_argument('--model-name',default='PPO2900')
    parser.add_argument('--x86-crt',type=Path,default=X86_CRT)
    parser.add_argument('--keep-tk',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--no-archive',action='store_true',help='Stage MATCH for relocation tests before archiving')
    print(json.dumps(build(parser.parse_args()),indent=2))


if __name__ == '__main__':
    main()
