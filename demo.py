import numpy as np
from bandit import BernoulliBandit, EpsilonGreedy, Thompson, UCB1

PROBS = [0.5, 0.55, 0.7]
STEPS, RUNS = 1000, 20
print(f"arms {PROBS}, {STEPS} steps, averaged over {RUNS} runs")
print(f"{'agent':<16}{'avg reward':>12}{'avg regret':>12}{'picked best':>13}")
for name, make in [("eps-greedy 0.05", lambda s: EpsilonGreedy(3, 0.05, s)),
                   ("eps-greedy 0.1", lambda s: EpsilonGreedy(3, 0.1, s)),
                   ("UCB1 c=2", lambda s: UCB1(3, 2.0, s)),
                   ("Thompson", lambda s: Thompson(3, s))]:
    rw, rg, best = [], [], 0
    for r in range(RUNS):
        b = BernoulliBandit(PROBS, seed=r); a = make(r)
        tot, reg = 0.0, 0.0
        for t in range(STEPS):
            arm = a.select(); rew = b.pull(arm)
            a.update(arm, rew); tot += rew; reg += max(PROBS) - PROBS[arm]
        rw.append(tot); rg.append(reg)
        best += int(np.argmax(a.counts) == int(np.argmax(PROBS)))
    print(f"{name:<16}{np.mean(rw):>12.1f}{np.mean(rg):>12.1f}{best:>10}/{RUNS}")
