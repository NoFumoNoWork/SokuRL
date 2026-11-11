"""English launcher settings and local model discovery for MATCH."""
from dataclasses import dataclass
from pathlib import Path
import json
import os
import tomllib


PACKAGE = Path(__file__).resolve().parent
CONFIG = PACKAGE / 'config.toml'
MODELS = PACKAGE / 'models'
PATCH = PACKAGE / 'patch'
GOD_AI = 'God AI (Marisa)'


def application_root(package=PACKAGE):
    """A portable runtime never borrows files from a neighbouring checkout."""
    return package/'runtime/app' if (package/'runtime').exists() else package.parent


@dataclass(frozen=True)
class Settings:
    executable: str = ''
    session_directory: str = '%LOCALAPPDATA%/SokuRL/MATCH/sessions'
    model: str = ''
    seat: str = 'P2'
    sample: bool = False
    disable_cards: bool = False


def read_config(path):
    path = Path(path)
    if not path.exists():
        return Settings()
    with path.open('rb') as stream:
        data = tomllib.load(stream)
    if set(data) != {'game', 'model'}:
        raise ValueError('Configuration requires [game] and [model].')
    game, model = data['game'], data['model']
    if not isinstance(game, dict) or not isinstance(model, dict):
        raise ValueError('Configuration requires [game] and [model] tables.')
    if set(game) - {'executable', 'session_directory', 'disable_cards'} or set(model) - {'name', 'seat', 'sample'}:
        raise ValueError('Unknown setting. See config.example.toml.')
    settings = Settings(game.get('executable', ''), game.get('session_directory', Settings.session_directory),
                        model.get('name', ''), model.get('seat', 'P2'), model.get('sample', False),
                        game.get('disable_cards', False))
    if (not all(isinstance(value, str) for value in
                (settings.executable, settings.session_directory, settings.model)) or
            settings.seat not in ('P1', 'P2') or type(settings.sample) is not bool or
            type(settings.disable_cards) is not bool):
        raise ValueError('Paths and model names must be strings, seat P1 or P2, and switches true or false.')
    return settings


def write_config(path, settings):
    path = Path(path)
    text = (
        '# SokuRL MATCH Launcher configuration\n'
        '# Windows paths may use forward slashes. The executable must be TH123 1.10a.\n'
        '[game]\n'
        f'executable = {json.dumps(settings.executable, ensure_ascii=False)}\n'
        f'session_directory = {json.dumps(settings.session_directory, ensure_ascii=False)}\n'
        f'disable_cards = {str(settings.disable_cards).lower()}\n\n'
        '# Place each model ZIP and its environment.yaml under MATCH/models/<name>/.\n'
        f'# Use name = "{GOD_AI}" for the built-in Lua opponent.\n'
        '# The AI seat must select Marisa in VS PLAYER.\n'
        '[model]\n'
        f'name = {json.dumps(settings.model, ensure_ascii=False)}\n'
        f'seat = {json.dumps(settings.seat)}\n'
        f'sample = {str(settings.sample).lower()}\n'
    )
    pending = path.with_name(path.name + f'.{os.getpid()}.tmp')
    pending.write_text(text, encoding='utf-8')
    pending.replace(path)


@dataclass(frozen=True)
class Model:
    name: str
    checkpoint: Path
    environment: Path


def policy_choices(root=MODELS):
    models, issues = discover_models(root)
    if GOD_AI in models:
        del models[GOD_AI]
        issues.append(f'{GOD_AI}: this name is reserved. Rename the model bundle.')
    return {**models, GOD_AI: None}, issues


def discover_models(root=MODELS):
    root = root.resolve()
    models, issues = {}, []
    if not root.is_dir():
        return models, issues
    for directory in [root, *sorted((path for path in root.iterdir() if path.is_dir()), key=lambda p: p.name.casefold())]:
        if not directory.resolve().is_relative_to(root):
            continue
        archives = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == '.zip')
        canonical = [path for path in archives if path.name.lower() == 'model.zip']
        if directory != root and len(archives) > 1 and not canonical:
            issues.append(f'{directory.name}: multiple checkpoints. Name the intended checkpoint model.zip.')
            continue
        candidates = archives if directory == root else (canonical or archives)
        for checkpoint in candidates:
            env = directory / 'environment.yaml'
            if directory == root or not env.is_file():
                per_checkpoint = checkpoint.with_suffix('.yaml')
                if per_checkpoint.is_file():
                    env = per_checkpoint
            label = checkpoint.stem if directory == root else directory.name
            if not env.is_file():
                issues.append(f'{label}: missing environment.yaml or {checkpoint.stem}.yaml.')
                continue
            if not all(path.resolve().is_relative_to(root) for path in (checkpoint, env)):
                issues.append(f'{label}: files must be inside MATCH/models.')
                continue
            if label in models:
                issues.append(f'{label}: duplicate model name. Rename the flat checkpoint or model folder.')
                continue
            models[label] = Model(label, checkpoint, env)
    return models, issues
