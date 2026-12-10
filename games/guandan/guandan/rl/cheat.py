"""An experiment: how much would the search gain from better guesses of the hidden hands?

`CheatBelief` replaces the belief used to deal sampled worlds with  lam * (the true hands) + (1 - lam) * (a guesser's belief).
It needs the true hands, which only the evaluation harness has (`game.EXPOSE_HANDS`), so it is never a real player. lam = 0 is the
ordinary guesser, lam = 1 samples (almost) the true deal. The gain of the search over lam is the headroom for better inference.
"""
from __future__ import annotations

import numpy as np

from ..cards import N_TYPES, ctype
from .belief import belief_from_net


class CheatBelief:
    def __init__(self, guesser, lam: float, slots=(0, 1, 2)):
        self.guesser, self.lam, self.slots = guesser, lam, slots   # slots: 0 next, 1 partner, 2 previous player

    def from_obs(self, obs: dict) -> np.ndarray:
        bel = belief_from_net(self.guesser, obs)                  # (3, N_TYPES): next / partner / previous
        if self.lam <= 0:
            return bel
        truth = np.zeros_like(bel)
        for k in range(3):
            for c in obs["true_hands"][(obs["seat"] + 1 + k) % 4]:
                truth[k, ctype(c)] = 1.0
        lam = np.zeros((3, 1))
        lam[list(self.slots)] = self.lam
        return lam * truth + (1 - lam) * bel
