"""Atomic pointer to a complete, hash-verified local phase-boundary bundle."""
import hashlib
import json
import os
from pathlib import Path


def validate_bundle(path,root):
    path=Path(path).resolve();root=Path(root).resolve()
    if not path.is_relative_to(root/'rl/runs'):raise ValueError('Only trusted project-local bundles allowed')
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema')!=1 or set(data.get('files',{}))!={'student.zip','state.pt'}:
        raise ValueError('Incomplete bundle manifest')
    for name,expected in data['files'].items():
        if hashlib.sha256((path.parent/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Checkpoint content hash mismatch')
    return data


def atomic_json(path,data):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temporary.open('w',encoding='utf-8') as stream:
        json.dump(data,stream,indent=2);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def publish_checkpoint(pointer,bundle,root,*,next_cycle,episodes):
    validate_bundle(bundle,root)
    atomic_json(pointer,dict(schema=1,manifest=str(Path(bundle).resolve()),next_cycle=next_cycle,
        completed_student_games=episodes,manifest_sha256=hashlib.sha256(Path(bundle).read_bytes()).hexdigest()))


def read_checkpoint(pointer,root):
    data=json.loads(Path(pointer).read_text(encoding='utf-8'))
    if data.get('schema')!=1:raise ValueError('Unknown resume-pointer version')
    path=Path(data['manifest'])
    validate_bundle(path,root)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=data['manifest_sha256']:
        raise ValueError('Resume manifest hash mismatch')
    return data
