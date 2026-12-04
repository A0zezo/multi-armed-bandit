"""Multi-armed bandits: epsilon-greedy, UCB1 and Thompson sampling on Bernoulli arms."""
from __future__ import annotations
import numpy as np


class BernoulliBandit:
    def __init__(self, probs, seed: int = 0):
        self.p = np.asarray(probs, dtype=float)
        if ((self.p < 0) | (self.p > 1)).any():
            raise ValueError("probabilities in [0,1]")
        self.rng = np.random.default_rng(seed)

    def pull(self, arm: int) -> float:
        return float(self.rng.random() < self.p[arm])


class Agent:
    def __init__(self, n_arms: int, seed: int = 0):
        self.n = n_arms
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)   # empirical means
        self.rng = np.random.default_rng(seed)

    def select(self) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


class EpsilonGreedy(Agent):
    def __init__(self, n_arms, eps: float = 0.1, seed: int = 0):
        super().__init__(n_arms, seed); self.eps = eps

    def select(self):
        if self.rng.random() < self.eps or (self.counts == 0).all():
            return int(self.rng.integers(self.n))
        return int(np.argmax(self.values))


class UCB1(Agent):
    def __init__(self, n_arms, c: float = 2.0, seed: int = 0):
        super().__init__(n_arms, seed); self.c = c

    def select(self):
        for a in range(self.n):
            if self.counts[a] == 0:
                return a
        t = self.counts.sum()
        bonus = np.sqrt(self.c * np.log(t) / self.counts)
        return int(np.argmax(self.values + bonus))


class Thompson(Agent):
    def select(self):
        samples = self.rng.beta(1 + self.values * self.counts,
                                1 + (1 - self.values) * self.counts)
        return int(np.argmax(samples))
