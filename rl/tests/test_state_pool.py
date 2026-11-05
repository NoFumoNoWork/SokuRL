from types import SimpleNamespace
from soku_rl.rl.state_pool import projection,digest,candidates,select_nodes,verification_nodes


def test_projection_is_not_a_save_state_and_does_not_mutate():
    value=SimpleNamespace(world=dict(frame=1),players=[dict(address=123,hp=10000,objects=[dict(address=456,x=3)])])
    result=projection(value)
    assert result['players'][0]==dict(hp=10000,objects=[dict(x=3)])
    assert value.players[0]['address']==123
    value.players[0]['address']=999
    assert digest(result)==digest(projection(value))
    value.players[0]['objects'][0]['x']=4
    assert digest(result)!=digest(projection(value))


def test_candidates_preserve_source_and_unknown_legality():
    rows=[dict(frame=f,events=[],source_intents=[[],[]],states=[dict(action=0,hitstop=0)]*2) for f in range(400)]
    rows[219]['events']=[dict(kind='ACTION_TRANSITION',frame=220,attacker_seat=0,accepted=True,action_after=300)]
    nodes=candidates(rows,'game-a','train')
    attack=[n for n in nodes if n['category']=='attack']
    assert {n['frame'] for n in attack}=={208,216,220,224,232}
    assert all(n['legality'].startswith('UNKNOWN') for n in nodes)
    assert all(n['split']=='train' for n in nodes)
    other=candidates(rows,'game-b','validation')
    picked=select_nodes(nodes+other,8)
    assert len({(n['game_id'],n['frame']) for n in picked})==8
    assert {n['split'] for n in picked}=={'train','validation'}
    endpoints=verification_nodes(picked,2)
    assert {n['game_id'] for n in endpoints}=={'game-a','game-b'}
    for endpoint in endpoints:
        assert endpoint['frame']==max(n['frame'] for n in picked if n['game_id']==endpoint['game_id'])
