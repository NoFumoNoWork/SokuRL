from soku_rl.rl.storage_paths import storage_root


def test_explicit_storage_root_is_independent_of_p_drive(tmp_path, monkeypatch):
    monkeypatch.setenv("SOKURL_STORAGE_ROOT", str(tmp_path / "external"))
    assert storage_root() == (tmp_path / "external").resolve()
