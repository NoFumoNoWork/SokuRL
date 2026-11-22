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
CATALOG = PACKAGE / 'model_catalog.json'
GOD_AI = 'God AI (Marisa)'
RESPONSIVE_PASSIVE = 'Responsive Passive (Marisa)'
RULE_AI = (GOD_AI, RESPONSIVE_PASSIVE)


def model_catalog(path=CATALOG):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if set(data) != {'schema', 'models'} or data['schema'] != 'sokurl_match_models_v1' or not isinstance(data['models'], dict):
        raise ValueError('Invalid MATCH model catalog')
    for name, entry in data['models'].items():
        if (not isinstance(name, str) or not name or not isinstance(entry, dict)
                or set(entry) != {'description', 'card_modes', 'worker'}
                or not isinstance(entry['description'], str) or not entry['description'].strip()
                or not isinstance(entry['card_modes'], list) or not entry['card_modes']
                or any(type(mode) is not int or mode not in (0, 1) for mode in entry['card_modes'])
                or len(set(entry['card_modes'])) != len(entry['card_modes'])
                or entry['worker'] not in ('god', 'passive', 'factual63', 'target_card')):
            raise ValueError(f'Invalid MATCH model catalog entry: {name}')
    if data['models'].get(GOD_AI, {}).get('worker') != 'god':
        raise ValueError('God AI must use the built-in worker')
    if data['models'].get(RESPONSIVE_PASSIVE, {}).get('worker') != 'passive':
        raise ValueError('Responsive passive AI must use its rule worker')
    return data['models']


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
        f'# Use name = "{GOD_AI}" or "{RESPONSIVE_PASSIVE}" for a Lua opponent.\n'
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
    catalog = model_catalog()
    for name in RULE_AI:
        if name in models:
            del models[name]
            issues.append(f'{name}: this name is reserved. Rename the model bundle.')
    for name in tuple(models):
        if name not in catalog or catalog[name]['worker'] in ('god', 'passive'):
            del models[name]
            issues.append(f'{name}: no usable entry in model_catalog.json.')
    return {**models, **dict.fromkeys(RULE_AI)}, issues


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
