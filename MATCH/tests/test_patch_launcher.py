from pathlib import Path
import hashlib
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from match_panel_config import GOD_AI, Settings, discover_models, policy_choices, read_config, write_config
from match_patch_runtime import ARCHIVES, check_game


def test_portable_root_never_falls_back_to_sibling_checkout(tmp_path):
    from match_panel_config import application_root
    package=tmp_path/'MATCH';package.mkdir()
    assert application_root(package)==tmp_path
    (package/'runtime').mkdir()
    assert application_root(package)==package/'runtime/app'


def test_session_environment_variable_is_expanded(tmp_path, monkeypatch):
    from match_patch_runtime import resolve_path
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'Local AppData'))
    assert resolve_path('%LOCALAPPDATA%/SokuRL/MATCH/sessions',tmp_path)==tmp_path/'Local AppData/SokuRL/MATCH/sessions'


def test_config_round_trips_windows_paths(tmp_path):
    config = tmp_path/'config.toml'
    settings = Settings(r'C:\Games\TH123 日本語\th123.exe', 'P:/Private sessions', 'PPO5000', 'P1', True, True)
    write_config(config, settings)
    assert read_config(config) == settings


def test_discovers_complete_bundles_and_reports_incomplete_pairs(tmp_path):
    folder = tmp_path/'PPO5000'
    folder.mkdir()
    (folder/'model.zip').touch()
    (folder/'environment.yaml').touch()
    (tmp_path/'incomplete.zip').touch()
    models, issues = discover_models(tmp_path)
    assert list(models) == ['PPO5000']
    assert models['PPO5000'].checkpoint == folder/'model.zip'
    assert models['PPO5000'].environment == folder/'environment.yaml'
    assert len(issues) == 1 and 'incomplete' in issues[0]


def test_rejects_wrong_hash_and_missing_game_data(tmp_path, monkeypatch):
    exe = tmp_path/'th123.exe'
    exe.write_bytes(b'test executable')
    with pytest.raises(ValueError, match='Unsupported TH123 executable'):
        check_game(exe.name, tmp_path)
    monkeypatch.setattr('match_patch_runtime.TH123_SHA256', hashlib.sha256(exe.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='game archives missing'):
        check_game(exe.name, tmp_path)
    for name in ARCHIVES:
        (tmp_path/name).touch()
    assert check_game(exe.name, tmp_path) == exe


def test_god_ai_is_selectable_without_a_checkpoint(tmp_path):
    assert policy_choices(tmp_path / 'missing') == ({GOD_AI: None}, [])
    (tmp_path / f'{GOD_AI}.zip').touch()
    (tmp_path / f'{GOD_AI}.yaml').touch()
    choices, issues = policy_choices(tmp_path)
    assert choices == {GOD_AI: None}
    assert len(issues) == 1 and 'reserved' in issues[0]
