"""Owned-process dialog errors must fail startup before its long timeout."""
import pytest
from sokurl_platform import sokurl


@pytest.mark.parametrize('title,expected',[
    ('DInput-Error','DirectInput startup'),
    ('DirectX-Error','Direct3D startup'),
    ('th123.exe - 应用程序错误','Windows application error'),
])
def test_owned_error_dialog_fails_startup(monkeypatch,title,expected):
    from sokurl_platform import startup_dialogs
    # This is a title-classification test, not a desktop enumeration test.
    monkeypatch.setattr(startup_dialogs, 'blocking_dialogs', lambda *args, **kwargs: [])
    seen=[]
    def titles(pid):
        seen.append(pid)
        return [title]
    monkeypatch.setattr(sokurl,'_process_window_titles',titles)
    with pytest.raises(RuntimeError,match=expected):
        sokurl.raise_if_startup_error(123)
    assert seen==[123]


def test_unrelated_titles_are_not_treated_as_input_failure(monkeypatch):
    monkeypatch.setattr(sokurl,'_process_window_titles',lambda pid:['th123','Other App'])
    assert sokurl.detect_startup_error(123) is None


def test_startup_failure_preserves_owned_windows_dialog_body(monkeypatch):
    from sokurl_platform import sokurl,startup_dialogs
    monkeypatch.setattr(sokurl,'_process_window_titles',lambda pid:['DInput-Error'])
    seen=[]
    def dialogs(pids,*,include_hidden=False):
        assert include_hidden
        seen.append(pids)
        return [dict(pid=123,title='DInput-Error',messages=['cooperative level setup failed'])]
    monkeypatch.setattr(startup_dialogs,'blocking_dialogs',dialogs)
    with pytest.raises(RuntimeError,match='cooperative level setup failed'):
        sokurl.raise_if_startup_error(123)
    assert seen==[{123}]

