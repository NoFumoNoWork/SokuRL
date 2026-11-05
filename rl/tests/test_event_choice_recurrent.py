"""The new objective reuses causal Actor BC without continuation target loss."""
import copy

import numpy as np
import torch

from test_event_choice import episode
from test_recurrent_action63 import model
from soku_rl.policy.action63 import INDEX
from soku_rl.rl.action63 import CHARACTER_INDEX
from soku_rl.rl.event_choice import choice_episode
from soku_rl.rl.recurrent_action63 import SequenceActorBC


def test_deferred_target_change_cannot_change_actor_update():
    first=episode();first['obs'][:,CHARACTER_INDEX]=1
    other=copy.deepcopy(first)
    other['contexts'][1]['acceptable_actions']=[INDEX['623B']]
    other['acceptable_actions'][1]=False
    other['acceptable_actions'][1,INDEX['623B']]=True
    other['actions'][1]=INDEX['623B']
    a,b=choice_episode(first),choice_episode(other)
    np.testing.assert_array_equal(a['acceptable_actions'],b['acceptable_actions'])
    m=model();n=model()
    before=copy.deepcopy(m.policy.state_dict())
    for key,value in m.policy.state_dict().items():
        assert torch.equal(value,n.policy.state_dict()[key])
    results=[]
    for current,data in ((m,a),(n,b)):
        bc=SequenceActorBC(current,coefficient=1,learning_rate=.001)
        results.append(bc.step(data['obs'],data['actions'],data['valid'],
            np.array([1,0,0,0,0,0],np.float32),acceptable_actions=data['acceptable_actions']))
    assert results[0]['valid']==results[1]['valid']==3
    assert results[0]['nll']==results[1]['nll']
    assert not torch.equal(before['action_net.bias'],m.policy.state_dict()['action_net.bias'])
    for key,value in m.policy.state_dict().items():
        assert torch.equal(value,n.policy.state_dict()[key])
        if key.startswith(('lstm_critic.','value_net.','mlp_extractor.value_net.')):
            assert torch.equal(value,before[key])
