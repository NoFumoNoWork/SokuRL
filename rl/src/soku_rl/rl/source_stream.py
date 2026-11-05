"""Bounded source chunks: replay inputs and diagnostic references, not savestates."""
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import time
import sys
from bisect import bisect_right
from collections import OrderedDict

SCHEMA='god_source_chunks_v2'


def atomic_json(path,value,*,attempts=40,delay=.025):
    """Windows readers can briefly deny replacement; never drop an update."""
    path=Path(path);temp=path.with_suffix('.pending.json')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    for attempt in range(attempts):
        try:
            temp.replace(path)
        except PermissionError:
            if attempt+1==attempts:raise
            time.sleep(delay)
        else:
            if attempt:print(f'JSON_REPLACE_RETRY recovered attempts={attempt+1} path={path}',file=sys.stderr)
            return


class SourceWriter:
    def __init__(self,path,initial,chunk_size=256):
        if type(chunk_size) is not int or chunk_size<1:raise ValueError('Positive chunk size required')
        if initial.get('frame')!=0:raise ValueError('Source starts at native frame zero')
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=False)
        self.size=chunk_size;self.pending=[];self.chunks=[];self.frames=0
        self.initial=initial
        self._manifest('RUNNING')

    def _manifest(self,status,**extra):
        value=dict(schema=SCHEMA,status=status,frames=self.frames,initial=self.initial,chunks=self.chunks,**extra)
        atomic_json(self.path/'stream.json',value)

    def append(self,record,reference):
        if record['frame']!=self.frames or reference['frame']!=self.frames+1:
            raise ValueError('Consecutive input/state alignment required')
        self.pending.append(dict(record=record,reference=reference));self.frames+=1
        if len(self.pending)>=self.size:self.flush()

    def flush(self):
        if not self.pending:return
        name=f'chunk-{len(self.chunks):06d}.pkl.gz';target=self.path/name
        with gzip.open(target,'wb',compresslevel=1) as f:pickle.dump(self.pending,f,protocol=5)
        self.chunks.append(dict(path=name,start=self.pending[0]['record']['frame'],
            frames=len(self.pending),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        self.pending=[];self._manifest('RUNNING')

    def finish(self,status,**metadata):
        self.flush();self._manifest(status,**metadata)


def source_rows(path):
    path=Path(path);manifest=json.loads((path/'stream.json').read_text());expected=0
    if manifest['schema']!=SCHEMA:raise ValueError('Explicit source stream version required')
    for chunk in manifest['chunks']:
        target=(path/chunk['path']).resolve()
        if not target.is_relative_to(path.resolve()):raise ValueError('Invalid chunk path')
        if hashlib.sha256(target.read_bytes()).hexdigest()!=chunk['sha256']:raise RuntimeError('Source chunk changed')
        with gzip.open(target,'rb') as f:rows=pickle.load(f)
        if chunk['start']!=expected or len(rows)!=chunk['frames']:raise RuntimeError('Invalid chunk coverage')
        for row in rows:
            if row['record']['frame']!=expected or row['reference']['frame']!=expected+1:
                raise RuntimeError('Misaligned source row')
            expected+=1;yield row
    if expected!=manifest['frames']:raise RuntimeError('Incomplete source stream coverage')


def load_prefix(path,frame):
    """Materialize only the prefix needed for one cold restore, not the whole pool."""
    if type(frame) is not int or frame<0:raise ValueError('Nonnegative prefix frame required')
    path=Path(path);manifest=json.loads((path/'stream.json').read_text())
    if frame>manifest['frames']:raise ValueError('Prefix beyond recorded source')
    records=[];references=[manifest['initial']]
    if frame:
        for row in source_rows(path):
            records.append(row['record']);references.append(row['reference'])
            if len(records)==frame:break
    return dict(records=records,references=references)


class SourceChunkReader:
    """Read bounded saved-artifact intervals, with the existing chunk contract."""
    def __init__(self, path, *, expected_sha256, cache_chunks=4):
        self.path = Path(path).resolve()
        self.manifest_path = self.path / 'stream.json'
        raw = self.manifest_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError('Source manifest changed')
        self.manifest = json.loads(raw)
        if self.manifest['schema'] != SCHEMA or type(cache_chunks) is not int or cache_chunks < 1:
            raise ValueError('Existing source-chunk contract and positive cache required')
        self.chunks = self.manifest['chunks']
        expected = 0
        for chunk in self.chunks:
            if chunk['start'] != expected or chunk['frames'] < 1:
                raise ValueError('Incomplete source chunk inventory')
            expected += chunk['frames']
        if expected != self.manifest['frames']:
            raise ValueError('Source chunk inventory length mismatch')
        self.starts = [chunk['start'] for chunk in self.chunks]
        self.cache, self.touched = OrderedDict(), {}
        self.capacity, self.expected_sha256, self.bytes_read = cache_chunks, expected_sha256, 0

    def row(self, frame):
        if type(frame) is not int or not 0 <= frame < self.manifest['frames']:
            raise ValueError('Frame outside saved source')
        number = bisect_right(self.starts, frame) - 1
        chunk = self.chunks[number]
        if number not in self.cache:
            target = (self.path / chunk['path']).resolve()
            if not target.is_relative_to(self.path):
                raise ValueError('Source chunk escapes artifact directory')
            raw = target.read_bytes()
            if hashlib.sha256(raw).hexdigest() != chunk['sha256']:
                raise ValueError('Source chunk changed')
            rows = pickle.loads(gzip.decompress(raw))
            if len(rows) != chunk['frames'] or any(
                    row['record']['frame'] != chunk['start'] + n or
                    row['reference']['frame'] != chunk['start'] + n + 1
                    for n, row in enumerate(rows)):
                raise ValueError('Invalid source chunk row alignment')
            self.cache[number] = rows
            self.touched[str(target)] = chunk['sha256']
            self.bytes_read += len(raw)
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        self.cache.move_to_end(number)
        return self.cache[number][frame - chunk['start']]

    def verify_unchanged(self):
        if hashlib.sha256(self.manifest_path.read_bytes()).hexdigest() != self.expected_sha256:
            raise ValueError('Source manifest changed during interval audit')
        for target, expected in self.touched.items():
            if hashlib.sha256(Path(target).read_bytes()).hexdigest() != expected:
                raise ValueError('Source chunk changed during interval audit')
