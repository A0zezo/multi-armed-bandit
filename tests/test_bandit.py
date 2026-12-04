import numpy as np, pytest
from bandit import BernoulliBandit, EpsilonGreedy, Thompson, UCB1

def play(agent_cls, probs, steps=2000, seed=0, **kw):
    b = BernoulliBandit(probs, seed=seed)
    a = agent_cls(len(probs), seed=seed, **kw)
    for _ in range(steps):
        arm = a.select(); a.update(arm, b.pull(arm))
    return a

def test_bandit_validates():
    with pytest.raises(ValueError):
        BernoulliBandit([1.5])

def test_pull_is_bernoulli():
    b = BernoulliBandit([0.0, 1.0], seed=0)
    assert b.pull(0) == 0.0 and b.pull(1) == 1.0

def test_update_running_mean():
    a = EpsilonGreedy(2, 0.0, seed=0)
    a.update(0, 1.0); a.update(0, 0.0)
    assert a.values[0] == 0.5 and a.counts[0] == 2

def test_greedy_zero_eps_exploits():
    a = play(EpsilonGreedy, [0.1, 0.9], steps=500, eps=0.0)
    # after the forced random start it should lock onto arm 1 eventually
    assert a.values[1] > a.values[0]

def test_ucb_pulls_untried_first():
    a = UCB1(3, seed=0)
    assert a.select() == 0
    a.update(0, 1.0)
    assert a.select() == 1

def test_all_agents_find_best_arm():
    for cls, kw in [(EpsilonGreedy, {"eps": 0.1}), (UCB1, {}), (Thompson, {})]:
        a = play(cls, [0.3, 0.5, 0.8], **kw)
        assert int(np.argmax(a.counts)) == 2

def test_thompson_concentrates():
    a = play(Thompson, [0.3, 0.8], steps=2000)
    assert a.counts[1] / a.counts.sum() > 0.8
