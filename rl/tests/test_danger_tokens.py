import copy

import numpy as np
import pytest
import torch
from gymnasium import spaces

from sokurl_platform.native_observation import NativeObservation
from soku_rl.env.observation.memory_schema import FIGHTER_NAMES,OBJECT_NAMES,WORLD_NAMES
from soku_rl.env.observation.danger_field import DangerConfig,ObservedMotion,attack_coverage
from soku_rl.rl.danger_tokens import DangerBuilder,DangerLayout,DangerTokenFeatures,FIGHTER_WIDTH


def native(frame=1,objects=()):
    players=[]
    for seat in (0,1):
        p=dict.fromkeys(FIGHTER_NAMES,0)
        p.update(x=400.,y=0.,dir=1,char=seat,cards=(0,)*10,skills=(0,)*16,
                 special=(0,)*28,hitarea=(),attackarea=(),objects=objects if seat else (),
                 obj_n=len(objects) if seat else 0)
        players.append(p)
    return NativeObservation(dict(dict.fromkeys(WORLD_NAMES,0),frame=frame),tuple(players))


def obj(**kw):
    return dict(dict.fromkeys(OBJECT_NAMES,0),address=123,x=450.,y=20.,act=800,
                hitarea=(),attackarea=((440.,10.,460.,30.),),attackarea_n=1,**kw)


def test_empty_fields_small_boxes_and_mirror():
    assert not attack_coverage([],[],origin=(0,0),facing=1).any()
    a=attack_coverage([[2,2,3,3]],[[10,0]],origin=(0,0),facing=1)
    b=attack_coverage([[-3,2,-2,3]],[[-10,0]],origin=(0,0),facing=-1)
    np.testing.assert_array_equal(a,b)
    assert a[0].max()==1 and a.shape==(3,16,24)
    assert np.any(a[2]!=a[0])
    assert not attack_coverage([[10000,10000,10001,10001]],[[0,0]],origin=(0,0),facing=1).any()
    with pytest.raises(ValueError):attack_coverage([[0,0,np.nan,1]],[[0,0]],origin=(0,0),facing=1)


def test_rectangles_overlap_and_swept_fast_motion():
    c=DangerConfig(halo=1.)
    box=[[0,0,300,5]]
    a=attack_coverage(box,[[0,0]],origin=(0,0),facing=1,config=c)
    np.testing.assert_array_equal(a,attack_coverage(box*2,[[0,0]]*2,origin=(0,0),facing=1,config=c))
    fast=attack_coverage([[0,0,1,1]],[[100,0]],origin=(0,0),facing=1,config=c)
    assert np.count_nonzero(fast[1])>np.count_nonzero(fast[0])


def test_past_motion_reset_identity_and_native_speed_not_used():
    motion=ObservedMotion();p=native(objects=(obj(),)).players
    assert motion.update(p,1,1)[1][0][1] is False
    q=copy.deepcopy(p);q[1]['objects'][0]['x']=430.;q[1]['objects'][0]['xspeed']=999.
    velocity,known=motion.update(q,5,1)[1][0]
    assert known;np.testing.assert_array_equal(velocity,[-5.,0.])
    assert not motion.update(q,6,2)[1][0][1]


def test_compact_schema_flags_unknown_motion_and_capacity():
    builder=DangerBuilder();n=native(objects=(obj(),));n.players[0]['fflags']=0xffffffff
    x=builder.build(np.zeros(1832,np.float32),n,segment=1,control=(0.,0.,0.,0.))
    assert x.shape==(2195,) and x.nbytes==8780 and FIGHTER_WIDTH==142
    assert x[builder.layout.context_width-3]==1 # explicit enemy unknown-motion count
    changed=copy.deepcopy(n);changed.players[1]['objects']=tuple(dict(obj(),address=i) for i in range(17));changed.players[1]['obj_n']=17
    with pytest.raises(RuntimeError,match='capacity'):builder.build(np.zeros(1832,np.float32),changed,segment=2,control=(0,0,0,0))


def test_network_has_24_patches_save_restore_and_backward(tmp_path):
    torch.set_num_threads(1);layout=DangerLayout()
    net=DangerTokenFeatures(spaces.Box(-np.inf,np.inf,(layout.width,),np.float32))
    observed=[]
    hook=net.patch.register_forward_hook(lambda m,a,o:observed.append(tuple(o.shape)))
    x=torch.from_numpy(DangerBuilder().build(np.zeros(1832,np.float32),native(),segment=1,control=(0,0,0,0)))[None]
    output=net(x);assert output.shape==(1,128) and observed==[(1,24,64)]
    output.square().mean().backward();assert net.patch.weight.grad is not None
    net.eval();path=tmp_path/'weights.pt';torch.save(net.state_dict(),path)
    restored=DangerTokenFeatures(spaces.Box(-np.inf,np.inf,(layout.width,),np.float32));restored.load_state_dict(torch.load(path,weights_only=True));restored.eval()
    torch.testing.assert_close(net(x),restored(x),rtol=0,atol=0);hook.remove()


def test_configurable_patch_grid_and_yaml_sequences():
    config=dict(rows=8,columns=16,horizons=[0,4],x_extent=[-320,320],y_extent=[-100,500])
    layout=DangerLayout(2,DangerConfig(**config))
    net=DangerTokenFeatures(spaces.Box(-np.inf,np.inf,(layout.width,),np.float32),special_slots=2,danger=config)
    x=DangerBuilder(layout).build(np.zeros(1832,np.float32),native(),segment=1,control=(0,0,0,0))
    assert net.patch_count==8 and net(torch.from_numpy(x)[None]).shape==(1,128)
