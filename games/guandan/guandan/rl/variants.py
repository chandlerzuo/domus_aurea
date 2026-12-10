"""Agents built from policies, for testing hypotheses about play (see docs/RESEARCH_BLACKSTAR.md).

HybridAgent   one policy chooses when the player is LEADING a trick, another when following (or passing).
BombSaverAgent  a policy that does not bomb while every opponent still holds more than `t` cards, unless it is the only way
              (leading with nothing else, or the sole non-pass alternative is gone).
"""
from __future__ import annotations

import numpy as np

from ..agents import Agent
from .features import encode_actions, encode_state
from .policy import policy_step


class HybridAgent(Agent):
    name = "hybrid"

    def __init__(self, lead, follow, seed: int | None = None, lead_greedy: bool = True, follow_greedy: bool = True):
        super().__init__(seed)
        self.lead, self.follow = lead, follow
        self.lead_greedy, self.follow_greedy = lead_greedy, follow_greedy

    def act(self, obs: dict) -> int:
        legal = obs["legal"]
        if len(legal) == 1:
            return 0
        net, greedy = (self.lead, self.lead_greedy) if obs["leading"] else (self.follow, self.follow_greedy)
        v = net.version
        i, _, _ = policy_step(net, encode_state(obs, v), encode_actions(obs, v), self.rng, greedy)
        return i


class BombSaverAgent(Agent):
    name = "bombsaver"

    def __init__(self, actor, t: int = 12, seed: int | None = None, keep_on_lead: bool = True):
        super().__init__(seed)
        self.actor, self.t, self.keep_on_lead = actor, t, keep_on_lead

    def act(self, obs: dict) -> int:
        legal = obs["legal"]
        if len(legal) == 1:
            return 0
        v = self.actor.version
        _, _, p = policy_step(self.actor, encode_state(obs, v), encode_actions(obs, v), self.rng, True)
        seat = obs["seat"]
        opp_min = min([obs["counts"][o] for o in range(4) if o % 2 != seat % 2 and obs["counts"][o] > 0] or [0])
        if opp_min > self.t and (not obs["leading"] or self.keep_on_lead):
            p = p.copy()
            for j, m in enumerate(legal):
                if not m.is_pass and m.combo.is_bomb:
                    p[j] = 0.0
            if p.sum() <= 0:                       # nothing but bombs: play the policy's choice
                return int(np.argmax(policy_step(self.actor, encode_state(obs, v), encode_actions(obs, v), self.rng, True)[2]))
        return int(np.argmax(p))
