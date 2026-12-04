# multi-armed-bandit

Three bandit strategies on Bernoulli arms: epsilon-greedy, UCB1, and Thompson sampling (Beta posterior), compared on average reward, regret and how often they settle on the best arm.

## Real output (python demo.py, arms [0.5, 0.55, 0.7], 1000 steps, averaged over 20 seeded runs)

```
arms [0.5, 0.55, 0.7], 1000 steps, averaged over 20 runs
agent             avg reward  avg regret  picked best
eps-greedy 0.05        643.8        56.4        15/20
eps-greedy 0.1         671.5        27.3        19/20
UCB1 c=2               652.9        48.3        20/20
Thompson               680.5        18.3        20/20
```

## What the output shows

- Thompson sampling wins on this setup: highest reward, lowest regret, found the best arm in all 20 runs.
- eps-greedy 0.05 explores too little and locks onto a wrong arm in 5 of 20 runs, the classic failure mode.
- UCB1 always finds the best arm but pays more regret getting there.

## Honest limits

- One fixed, stationary arm configuration. Results flip with different gaps, horizons or non-stationary arms.
- Regret is pseudo-regret (expected loss vs the best arm), the standard definition.
- Bernoulli rewards only; Thompson generalizes, UCB1's bonus term assumes bounded rewards.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 7 tests
```
