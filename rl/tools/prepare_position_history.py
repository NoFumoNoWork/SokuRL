"""Position-only sidecars from verified all-frame features, no replay or training."""
from pathlib import Path
import argparse,json,time,os,hashlib,collections
import numpy as np
from train_hit_guard import Data,FEATURES,DATASET
from soku_rl.rl.event_feature_store import observations
from soku_rl.rl.position_history import positions_from_planes,encode_history,SCHEMA,OFFSETS
from soku_rl.rl.danger_contract import FIGHTER_WIDTH
from soku_rl.rl.settlement_labels import check_file,sha256
from soku_rl.rl.source_stream import atomic_json
R=Path(__file__).resolve().parents[2]
def run(a):
 out=a.output.resolve();assert out.is_relative_to(R/'rl/runs') and not out.exists();out.mkdir()
 try:
  import psutil
  psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 except (ImportError,AttributeError):pass
 data=Data();games=data.train+data.validation
 if a.pilot:games=data.train[:3]+data.validation[:1]
 report=dict(status='PREPARING',schema=SCHEMA,pid=os.getpid(),started=time.time(),offsets=list(OFFSETS),position_order=['own_x','own_y','enemy_x','enemy_y'],normalization=1280,model_input_width=1511,original_width=1481,added_width=30,source_feature_report_sha256=sha256(FEATURES/'report.json'),dataset_sha256=sha256(DATASET),splits=dict(train=len(data.train),validation=len(data.validation),sealed_test=77),test_data_used=False,training=False,games=[],counts={},new_native_reads=False)
 counts=collections.Counter();atomic_json(out/'report.json',report)
 try:
  for game in games:
   t=time.perf_counter();entry=data.entries[game];case=data.cases[game];assert entry['split'] in ('train','validation')
   path=(FEATURES/case['shard']).resolve();check_file(path,case['sha256']);shard=data.shard(game);frames=case['frames']
   positions=positions_from_planes(observations(path,frames),frames,FIGHTER_WIDTH)
   labels=shard['labels'];assert len(labels)==case['valid_labels']
   full=0
   for seat in (0,1):
    ls=[v for v in labels if v['seat']==seat];fs=np.asarray([v['frame'] for v in ls],dtype=np.int64);h=encode_history(positions[seat],fs)
    assert h.shape==(len(ls),30);full+=int((h[:,24:].sum(1)==6).sum())
    assert np.array_equal(h[:,:4],positions[seat,fs]/1280)
    for l in ls:counts[entry['split']+':'+l['training_group']]+=1
   target=out/(game+'.npz');assert not target.exists();np.savez_compressed(target,positions=positions)
   receipt=dict(game_id=game,split=entry['split'],frames=frames,source_features=str(path),source_sha256=case['sha256'],source_labels=str(DATASET.parent/entry['labels']),source_labels_sha256=entry['labels_sha256'],sidecar=target.name,sha256=sha256(target),labels=len(labels),labels_full60F=full,seconds=time.perf_counter()-t,seat_symmetry=True,current_frame_exact=True)
   atomic_json(out/(game+'.json'),receipt);report['games'].append(receipt);report.update(completed_games=len(report['games']),total_games=len(games),counts=dict(counts));atomic_json(out/'report.json',report)
  report.update(status='PASS_POSITION_HISTORY_PREPARATION',finished=time.time(),output_bytes=sum((out/g['sidecar']).stat().st_size for g in report['games']))
 except BaseException as error:
  import traceback
  report.update(status='FAIL',error=repr(error),traceback=traceback.format_exc());raise
 finally:atomic_json(out/'report.json',report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--pilot',action='store_true');run(p.parse_args())
