from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from sokurl_platform import sokurl
from sokurl_platform.batch import EngineBatch

def test_owned_shutdown_never_enumerates(monkeypatch):
 p=Mock(pid=123);p.is_running.return_value=True
 scan=Mock(side_effect=AssertionError('must not enumerate'))
 monkeypatch.setattr(sokurl,'_game_processes',scan)
 close=Mock();monkeypatch.setattr(sokurl,'_post_close',close)
 monkeypatch.setattr(sokurl.psutil,'wait_procs',Mock(return_value=([p],[])))
 assert sokurl.shutdown_owned(p,0)==0
 close.assert_called_once_with(123);scan.assert_not_called();p.terminate.assert_not_called()

def test_gone_or_reused_process_not_closed(monkeypatch):
 p=Mock(pid=123);p.is_running.return_value=False
 close=Mock();monkeypatch.setattr(sokurl,'_post_close',close)
 assert sokurl.shutdown_owned(p,0)==0
 close.assert_not_called();p.terminate.assert_not_called();p.kill.assert_not_called()

def test_stubborn_process_fails(monkeypatch):
 p=Mock(pid=123);p.is_running.return_value=True
 monkeypatch.setattr(sokurl,'_post_close',Mock())
 monkeypatch.setattr(sokurl.psutil,'wait_procs',Mock(return_value=([],[p])))
 with pytest.raises(RuntimeError,match='failed to close owned'):sokurl.shutdown_owned(p,0)
 p.terminate.assert_called_once();p.kill.assert_called_once()

def test_batch_repeated_close_is_safe(monkeypatch):
 batch=EngineBatch(1);p=Mock(pid=123);p.is_running.return_value=True
 batch.processes={0:p};batch.active={0};batch.frames={0:10}
 shutdown=Mock();monkeypatch.setattr(sokurl,'shutdown_owned',shutdown)
 batch.close();batch.close()
 shutdown.assert_called_once_with(p,5.0)
 assert not batch.processes and not batch.active

def test_batch_keeps_failed_process_for_explicit_retry(monkeypatch):
 batch=EngineBatch(1);p=Mock(pid=123);p.is_running.return_value=True;batch.processes={0:p}
 shutdown=Mock(side_effect=[RuntimeError('failure'),None]);monkeypatch.setattr(sokurl,'shutdown_owned',shutdown)
 with pytest.raises(RuntimeError,match='failure'):batch.close()
 assert batch.processes[0] is p
 batch.close();assert not batch.processes
