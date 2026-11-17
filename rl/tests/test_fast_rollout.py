import numpy as np
import pytest
from test_teacher_shared_native import native_example, public_example
from soku_rl.env.observation import shared_native as shared
from soku_rl.rl.fast_rollout import fast_runtime
from soku_rl.rl.danger_tokens import DangerBuilder,DangerLayout
from soku_rl.env.observation_history import AnimationHistory


def test_parent_only_object_transport_matches_numeric_and_restores(monkeypatch):
    monkeypatch.setenv('SOKURL_COMPACT_OBSERVATION','0')
    original=shared.assemble_shared
    native=native_example();public=public_example(native)
    numeric=original(public,native,public_frame=0)
    decoded=shared.decode_shared(numeric,schema=shared.SCHEMA)
    with fast_runtime(verify_observations=2) as count:
        value=shared.assemble_shared(public,native,public_frame=0)
        assert isinstance(value,shared.SharedFrame)
        actual=shared.decode_shared(value,schema=shared.SCHEMA)
        assert actual.world==decoded.world and actual.players==decoded.players
        assert count['exact_native_parity']==1
        assert __import__('os').environ['SOKURL_COMPACT_OBSERVATION']=='0'
    assert shared.assemble_shared is original


def test_state_encoding_is_identical_and_no_native_switch(monkeypatch):
    monkeypatch.setenv('SOKURL_COMPACT_OBSERVATION','0')
    native=native_example();public=public_example(native)
    original=shared.assemble_shared(public,native,public_frame=0)
    with fast_runtime() as count:
        fast=shared.assemble_shared(public,native,public_frame=0)
        layout=DangerLayout(0,combat_state=True,current_only=True)
        a=DangerBuilder(layout).build(original[:shared.PUBLIC_FEATURES],shared.decode_shared(original,schema=shared.SCHEMA),segment=1,control=(0,0,0,0))
        b=DangerBuilder(layout).build(fast[:shared.PUBLIC_FEATURES],shared.decode_shared(fast,schema=shared.SCHEMA),segment=1,control=(0,0,0,0))
        np.testing.assert_array_equal(a,b)
        with pytest.raises(ValueError):shared.assemble_shared(public,native,public_frame=1)


@pytest.mark.parametrize('bad',['count','nan','box_count'])
def test_validation_not_lost_by_avoiding_numeric_padding(monkeypatch,bad):
    monkeypatch.setenv('SOKURL_COMPACT_OBSERVATION','0')
    native=native_example();public=public_example(native)
    if bad=='count':native.players[0]['obj_n']=2
    if bad=='nan':native.players[0]['xspeed']=np.nan
    if bad=='box_count':native.players[0]['hitarea_n']=0
    with fast_runtime(verify_observations=0):
        with pytest.raises(ValueError):shared.assemble_shared(public,native,public_frame=0)


def test_deferred_frame_validates_and_decodes_without_packing_public():
    native = native_example()
    public = public_example(native)
    history = AnimationHistory(tuple(public[:1768].reshape(8, 221)))
    commands = tuple(map(tuple, public[-64:].reshape(8, 8)))
    deferred = shared.DeferredSharedFrame(history, commands, native, public_frame=0)
    eager = shared.decode_shared(shared.assemble_shared(public, native, public_frame=0), schema=shared.SCHEMA)
    assert shared.decode_shared(deferred, schema=shared.SCHEMA) == eager
    assert "public" not in vars(deferred)
    np.testing.assert_array_equal(deferred[:shared.PUBLIC_FEATURES], public)
    np.testing.assert_array_equal(deferred.copy().public, public)
    assert "public" in vars(deferred)
    with pytest.raises(ValueError):
        shared.DeferredSharedFrame(history, commands, native, public_frame=1)
