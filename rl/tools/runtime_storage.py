"""Explicit external storage for private games and native export workspaces."""
from pathlib import Path
import subprocess
import hashlib
import json
import os
import sys
import time
import psutil
from soku_rl.rl.storage_paths import storage_root

STORAGE_ROOT = storage_root()
ARCHIVES = ('th123a.dat','th123b.dat','th123c.dat',
            'th105/th105a.dat','th105/th105b.dat','th105/th105c.dat')


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def owner_alive(owner):
    try:
        return psutil.Process(owner['pid']).create_time()==owner['created']
    except psutil.NoSuchProcess:
        return False


def cleanup_archives(manifest):
    manifest=Path(manifest).resolve()
    spec=json.loads(manifest.read_text())
    game=manifest.parent
    root=STORAGE_ROOT.resolve()
    protected=('runtime-templates','runtime-assets','datasets','run-data','model-support')
    if not game.is_relative_to(root) or game==root or any(game.is_relative_to(root/name) for name in protected):
        raise ValueError('Only owned disposable games under the configured storage root may be cleaned')
    if spec['schema']!='private_game_archives_v1' or Path(spec['game']).resolve()!=game:
        raise ValueError('Private game ownership manifest mismatch')
    if owner_alive(spec['owner']) and not spec.get('owner_completed',False):return 'OWNER_RUNNING'
    for process in psutil.process_iter(['name','exe']):
        if (process.info['name'] or '').lower()=='th123.exe' and (
            not process.info['exe'] or Path(process.info['exe']).resolve()==game/'th123.exe'):
            return 'GAME_RUNNING'
    bridge=game/'modules/SokuRLBridge/SokuRLBridge.dll'
    if file_hash(bridge)!=spec['bridge_sha256']:
        raise RuntimeError('DLL restoration unverified; private archives retained')
    paths=[]
    for relative,digest in spec['archives'].items():
        if relative not in ARCHIVES:raise ValueError('Not an immutable private archive')
        path=game/relative
        if not path.resolve().is_relative_to(game):raise ValueError('Archive escaped private game')
        if path.exists():
            if file_hash(path)!=digest:raise RuntimeError('Private archive identity changed')
            paths.append(path)
    for path in paths:path.unlink()
    (game/'private-archive-cleanup.json').write_text(json.dumps(dict(
        status='REMOVED_PRIVATE_ARCHIVES',removed=[str(p.relative_to(game)) for p in paths],
        finished=time.time(),source_game_modified=False),indent=2))
    return 'REMOVED_PRIVATE_ARCHIVES'


def register_cleanup(game,owner_pid=None):
    game=Path(game).resolve()
    root=STORAGE_ROOT.resolve()
    if not game.is_relative_to(root) or game==root:
        raise ValueError('Private cleanup registration requires the configured storage root')
    if game.is_relative_to((STORAGE_ROOT/'runtime-templates').resolve()):return
    if any(game.is_relative_to(root/name) for name in ('runtime-assets','datasets','run-data','model-support')):
        raise ValueError('Cannot register data or shared assets as a disposable game')
    marker=game/'private-runtime-owner.json'
    if marker.exists():raise ValueError('Private runtime already has an owner')
    owner=psutil.Process(os.getpid() if owner_pid is None else owner_pid)
    spec=dict(schema='private_game_archives_v1',game=str(game),owner_completed=False,
        owner=dict(pid=owner.pid,created=owner.create_time()),
        bridge_sha256=file_hash(game/'modules/SokuRLBridge/SokuRLBridge.dll'),
        archives={name:file_hash(game/name) for name in ARCHIVES if (game/name).is_file()})
    marker.write_text(json.dumps(spec,indent=2))
    with (game/'private-archive-cleanup.log').open('ab') as log:
        subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'cleanup',str(marker)],
            stdin=subprocess.DEVNULL,stdout=log,stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)


def bind_private_th105(game):
    """Bind the game's legacy resources to its own verified archive directory."""
    import re
    game = Path(game).resolve()
    config = game / "configex123.ini"
    data = config.read_bytes()
    section = re.search(rb"(?im)^\[th105path\][^\r\n]*\r?\n(?:(?!\[)[^\r\n]*(?:\r?\n|$))*", data)
    if section is None:
        raise ValueError("Private runtime requires a th105path configuration section")
    path = str(game / "th105").encode("mbcs")
    updated, count = re.subn(rb'(?im)^path=[^\r\n]*', lambda _: b'path="' + path + b'"',
                             section.group(), count=1)
    if count != 1:
        raise ValueError("Private runtime requires a th105 resource path")
    for name in ("th105a.dat", "th105b.dat", "th105c.dat"):
        if not (game / "th105" / name).is_file():
            raise FileNotFoundError(game / "th105" / name)
    config.write_bytes(data[:section.start()] + updated + data[section.end():])


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='register':
        owner=int(sys.argv[3])
        if psutil.Process().ppid()!=owner:raise SystemExit('Registration requires the calling launcher PID')
        register_cleanup(sys.argv[2],owner)
    elif len(sys.argv)==3 and sys.argv[1]=='finish':
        marker=Path(sys.argv[2]).resolve()
        spec=json.loads(marker.read_text())
        caller=psutil.Process(psutil.Process().ppid())
        if caller.pid!=spec['owner']['pid'] or caller.create_time()!=spec['owner']['created']:
            raise SystemExit('Only the owning launcher may mark its work complete')
        spec['owner_completed']=True
        temporary=marker.with_suffix('.pending')
        temporary.write_text(json.dumps(spec,indent=2));temporary.replace(marker)
        deadline=time.monotonic()+30
        while not (marker.parent/'private-archive-cleanup.json').exists():
            if time.monotonic()>deadline:raise SystemExit('Private archive cleanup not confirmed; inspect its log')
            time.sleep(.25)
    elif len(sys.argv)==3 and sys.argv[1]=='cleanup':
        previous=None
        while True:
            status=cleanup_archives(sys.argv[2])
            if status!=previous:print(status,flush=True);previous=status
            if status=='REMOVED_PRIVATE_ARCHIVES':break
            time.sleep(5)
    else:raise SystemExit('cleanup <manifest>, finish <manifest> or register <game> <launcher-pid> required')


def output_allowed(path, project):
    path = Path(path).resolve()
    return any(path != root and path.is_relative_to(root) for root in
               ((Path(project) / 'rl/runs').resolve(), (STORAGE_ROOT / 'runs').resolve()))


def native_output_allowed(path):
    path=Path(path).resolve();root=(STORAGE_ROOT/'runs').resolve()
    return path!=root and path.is_relative_to(root)


def game_destination(target, project):
    # Do not resolve an existing compatibility junction before validating it.
    target = Path(os.path.abspath(target))
    local = (Path(project) / 'rl/runs').absolute()
    external = STORAGE_ROOT.absolute()
    if target.is_relative_to(external):
        return target, None
    if not target.is_relative_to(local) or target == local:
        raise ValueError('Private games require rl/runs or the configured storage root')
    return external / 'runtime-games' / target.relative_to(local), target


def link_directory(alias, actual):
    alias.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', str(alias), str(actual)],
                   check=True, capture_output=True, text=True)
    if alias.resolve() != actual.resolve():
        raise RuntimeError('Private game storage junction verification failed')
