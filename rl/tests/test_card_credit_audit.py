from types import SimpleNamespace

import numpy as np

from soku_rl.rl.card_credit_audit import record_card_credit
from soku_rl.rl.frame_decisions import duration_advantages


def test_penalty_lowers_credit_without_necessarily_making_it_negative(tmp_path):
    shape=(3,1)
    b=SimpleNamespace(rewards=np.array([[-.005],[.1],[0]],np.float32),values=np.zeros(shape,np.float32),
                      episode_starts=np.array([[1],[0],[0]]),durations=np.full(shape,4),
                      bootstrap_values=np.zeros(1),bootstrap_dones=np.ones(1),gamma=1.,gae_lambda=.99,
                      actor_keep=np.ones(shape))
    b.advantages,_=duration_advantages(b.rewards,b.values,b.episode_starts,b.durations,
                                      b.bootstrap_values,b.bootstrap_dones,b.gamma,b.gae_lambda)
    result=record_card_credit(b,[dict(step=0,lane=0,penalty=.005,rejection='insufficient_cost')],
                              tmp_path/'credit.jsonl',12)
    assert result['penalized']==1
    assert result['penalized_positive_raw_advantage']==1
