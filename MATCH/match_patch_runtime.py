"""Prepare a private original TH123 copy with only the MATCH module enabled."""
from pathlib import Path
import hashlib
import os
import re
import shutil
import tempfile

from match_panel_config import PACKAGE, PATCH


TH123_SHA256 = 'f0db93660ceb8635a1921e0ba4686fcfbd5c492311dee6ef7061b7bada16731e'
LOADER_SHA256 = '841c30caac21fe464b2648a6a72f65893352f5e210727e3e60f8ef5f03b9966a'
WINDOW_RESIZER_SHA256 = 'd39f131deb6be70671efba4e31d98325da33021d9614f5c1df19efeed21efc4f'
ARCHIVES = ('th123a.dat', 'th123b.dat', 'th123c.dat')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def resolve_path(value, config_directory):
    path = Path(os.path.expandvars(value)).expanduser()
    return (config_directory / path).resolve()


def check_game(value, config_directory):
    if not value:
        raise ValueError('Choose the original th123.exe first.')
    path = resolve_path(value, config_directory)
    if not path.is_file() or path.name.lower() != 'th123.exe':
        raise ValueError('Select the original th123.exe file.')
    digest = sha256(path)
    if digest != TH123_SHA256:
        raise ValueError(f'Unsupported TH123 executable.\nExpected SHA-256: {TH123_SHA256}\nFound SHA-256:    {digest}')
    missing = [name for name in ARCHIVES if not (path.parent/name).is_file()]
    if missing:
        raise ValueError('Original game archives missing beside th123.exe: ' + ', '.join(missing))
    return path


def check_patch():
    loader = PATCH/'d3d9.dll'
    bridge = PATCH/'SokuRLBridge.dll'
    if not loader.is_file() or not bridge.is_file():
        raise ValueError('MATCH patch is missing. Run MATCH/build_patch.cmd first.')
    if sha256(loader) != LOADER_SHA256:
        raise ValueError('MATCH patch loader failed SHA-256 validation.')
    return loader, bridge


def install_patch(bridge, loader):
    if not bridge.is_file() or sha256(loader) != LOADER_SHA256:
        raise ValueError('A built Win32 Bridge and the supported SWRSToys loader are required.')
    PATCH.mkdir(exist_ok=True)
    shutil.copyfile(loader, PATCH/'d3d9.dll')
    shutil.copyfile(bridge, PATCH/'SokuRLBridge.dll')


def window_resizer_binary(source):
    bundled = PATCH/'WindowResizer.dll'
    candidate = bundled if bundled.is_file() else source/'modules/WindowResizer/WindowResizer.dll'
    if not candidate.is_file():
        raise ValueError('WindowResizer is missing from MATCH/patch and the selected game installation.')
    if sha256(candidate) != WINDOW_RESIZER_SHA256:
        raise ValueError(f'WindowResizer failed SHA-256 validation: {candidate}')
    return candidate


def make_session(settings, config_directory, executable):
    loader, bridge = check_patch()
    if not settings.session_directory:
        raise ValueError('Choose a directory for private game sessions.')
    destination = resolve_path(settings.session_directory, config_directory)
    source = executable.parent
    protected = PACKAGE if (PACKAGE/'runtime').exists() else PACKAGE.parent
    if destination.is_relative_to(source) or destination.is_relative_to(protected):
        raise ValueError('Use a session directory outside the original game and SokuRL checkout.')
    destination.mkdir(parents=True, exist_ok=True)
    required = sum((source/name).stat().st_size for name in ARCHIVES)
    if shutil.disk_usage(destination).free < required + 128*1024**2:
        raise ValueError('Insufficient free space for an isolated game copy.')
    resizer = window_resizer_binary(source)
    session = Path(tempfile.mkdtemp(prefix='match-', dir=destination))
    game = session/'game'
    game.mkdir()
    try:
        shutil.copyfile(executable, game/'th123.exe')
        if sha256(game/'th123.exe') != TH123_SHA256:
            raise ValueError('The private executable failed SHA-256 validation.')
        for name in (*ARCHIVES, 'config123.dat', 'score123.dat'):
            if (source/name).is_file():
                shutil.copyfile(source/name, game/name)
        if (source/'configex123.ini').is_file():
            data = (source/'configex123.ini').read_bytes()
            # A relative TH105 reference remains relative to the user's installation.
            def relocate(match):
                original = match[1].decode('mbcs')
                if not original:
                    return match[0]
                target = (source / Path(original)).resolve()
                return b'path="' + str(target).encode('mbcs') + b'"' if target.is_dir() else match[0]
            data = re.sub(rb'(?m)^path="([^"\r\n]*)"', relocate, data, count=1)
            (game/'configex123.ini').write_bytes(data)
        profiles = game/'profile'
        profiles.mkdir()
        for profile in (source/'profile').glob('*.pf'):
            if profile.is_file():
                shutil.copyfile(profile, profiles/profile.name)
        (game/'replay').mkdir()
        modules = game/'modules/SokuRLBridge'
        modules.mkdir(parents=True)
        shutil.copyfile(bridge, modules/'SokuRLBridge.dll')
        window_module = game/'modules/WindowResizer'
        window_module.mkdir(parents=True)
        shutil.copyfile(resizer, window_module/'WindowResizer.dll')
        (window_module/'WindowResizer.ini').write_text(
            '[Size]\nEnabled=1\nWidth=960\nHeight=720\n\n'
            '[Position]\nEnabled=0\n\n[Bars]\nEnabled=1\n', encoding='ascii')
        shutil.copyfile(loader, game/'d3d9.dll')
        # These are x86 redistributables for the game process, not Python's x64 DLLs.
        for runtime in (PATCH/'x86').glob('*.dll'):
            shutil.copyfile(runtime, game/runtime.name)
        module_list = ('[Module]\n'
                       'WindowResizer=modules/WindowResizer/WindowResizer.dll\n'
                       'SokuRLBridge=modules/SokuRLBridge/SokuRLBridge.dll\n')
        if (PATCH/'MemoryPatch.dll').is_file():
            multi = game/'modules/MemoryPatch'
            multi.mkdir()
            shutil.copyfile(PATCH/'MemoryPatch.dll', multi/'MemoryPatch.dll')
            (multi/'MemoryPatch.ini').write_text(
                '[General]\nHash=df35d1fbc7b583317adabe8cd9f53b2e\n\n'
                '[AllowMultiInstance]\nEnabled=1\n007FB5C8=B8\n', encoding='ascii')
            module_list += 'MemoryPatch=modules/MemoryPatch/MemoryPatch.dll\n'
        (game/'SWRSToys.ini').write_text(module_list, encoding='ascii')
    except BaseException:
        release_archives(game)
        raise
    return session, bridge


def release_archives(game):
    # These files were copied, never hard-linked to the user's installation.
    for name in ARCHIVES:
        (game/name).unlink(missing_ok=True)
