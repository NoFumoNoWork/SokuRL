"""Cross-process telemetry access and strict malformed-file errors."""
import json
import os
import subprocess
import sys

import pytest

from soku_rl.rl.feature_progress import read_progress, write_progress


def test_unpublished_and_malformed_are_distinct(tmp_path):
    path = tmp_path / 'live.json'
    assert read_progress(path) is None
    path.write_text('{broken', encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):
        read_progress(path)
    write_progress(path, {'frame': 1})
    assert read_progress(path) == {'frame': 1}


def test_real_cross_process_atomic_publication_and_read(tmp_path):
    path = tmp_path / 'live.json'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TEMP=str(tmp_path), TMP=str(tmp_path))
    script = ('import sys;from pathlib import Path;'
        'from soku_rl.rl.feature_progress import write_progress;'
        'p=Path(sys.argv[1]);'
        'exec("for i in range(1000):\\n write_progress(p,{\'frame\':i,\'payload\':str(i)*4096})")')
    process = subprocess.Popen([sys.executable, '-B', '-c', script, str(path)], env=env)
    samples, previous = 0, -1
    try:
        while process.poll() is None:
            value = read_progress(path)
            if value is not None:
                assert value['frame'] >= previous
                assert value['payload'] == str(value['frame']) * 4096
                previous, samples = value['frame'], samples + 1
        assert process.wait() == 0
        assert read_progress(path)['frame'] == 999
        assert samples > 0
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait()
