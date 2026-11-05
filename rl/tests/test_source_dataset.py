"""Synthetic rows with a pinned real source callsite; no gameplay claims."""
import copy
import numpy as np
import pytest

from soku_rl.policy.god.command_intents import SourceCommandCompiler
from soku_rl.rl.source_dataset import validate_source_rows
from test_teacher_continuous import teacher


def fixture():
    compiler=SourceCommandCompiler(teacher().package)
    context=dict(lane=0,episode=1,frame=116,seat=0,valid=True,
        teacher_action=120,student_action=559,teacher_command='5A',
        actor_source='student',label_source='STUDENT_STATE_DAGGER',reason='EXACT_FINITE_SOURCE_PROGRAM',
        teacher_source_calls=[dict(helper='key_event',arguments=[4],source='@community/01_marisa_main.ai',
            line=2158,frame=116,plan_id=1,requested=[0]*10,facing=1,is_dir_front=True)])
    return np.zeros((1,3),np.float32),np.array([120],np.int64),[context],compiler


def test_reloaded_label_retains_disagreement_and_copies_observation():
    x,y,contexts,compiler=fixture()
    rows,stats=validate_source_rows(x,y,contexts,compiler,width=3)
    x[:]=1;contexts[0]['student_action']=120
    assert not rows[0]['observation'].any()
    assert rows[0]['context']['student_action']==559 and stats['student_disagreements']==1


@pytest.mark.parametrize('key,value',[
    ('actor_source','teacher'),('label_source','SOURCE_ALIGNMENT_DIAGNOSTIC'),
    ('frame',117),('teacher_action',121),('seat',2),('valid',False)])
def test_invalid_dataset_provenance_not_repaired(key,value):
    x,y,c,compiler=fixture();c[0][key]=value
    with pytest.raises(ValueError):validate_source_rows(x,y,c,compiler,width=3)


@pytest.mark.parametrize('key,value',[('line',2157),('source','@unknown/main'),('frame',120),('arguments',[5])])
def test_wrong_callsite_time_or_recipe_rejected(key,value):
    x,y,c,compiler=fixture();c[0]['teacher_source_calls'][0][key]=value
    with pytest.raises(ValueError):validate_source_rows(x,y,c,compiler,width=3)


def test_duplicate_and_reset_history_order_rejected():
    x,y,c,compiler=fixture();contexts=c+[copy.deepcopy(c[0])]
    with pytest.raises(ValueError,match='duplicate'):
        validate_source_rows(np.repeat(x,2,axis=0),np.repeat(y,2),contexts,compiler,width=3)
    contexts[0]['episode']=2
    with pytest.raises(ValueError,match='Reset'):
        validate_source_rows(np.repeat(x,2,axis=0),np.repeat(y,2),contexts,compiler,width=3)


def test_reset_new_episode_is_allowed_without_compacting_history():
    x,y,c,compiler=fixture();contexts=c+[copy.deepcopy(c[0])]
    contexts[1].update(episode=2)
    rows,stats=validate_source_rows(np.repeat(x,2,axis=0),np.repeat(y,2),contexts,compiler,width=3)
    assert stats['episodes']==[(0,1),(0,2)] and len(rows)==2


def test_nonfinite_observation_and_float_labels_are_rejected():
    x,y,c,compiler=fixture();x[0,0]=np.nan
    with pytest.raises(ValueError):validate_source_rows(x,y,c,compiler,width=3)
    x[0,0]=0
    with pytest.raises(ValueError):validate_source_rows(x,y.astype(np.float32),c,compiler,width=3)
