"""Several policies acting as one: the move scores (logits) of the members are averaged.

`load_actor("a.pt+b.pt")` returns an `EnsembleActor`; a single path returns the plain actor. The ensemble offers what the
agents and the search need from an actor: `version`, `state`, `logits`, `move_logits`, `belief` (see rl/policy.py), so it works
as the policy and as the rollout policy of `SearchAgent`. All members must read the same feature version.
"""
from __future__ import annotations

import torch
from torch import nn

from .policy import load_policy


class EnsembleActor(nn.Module):
    def __init__(self, members: list, weights: list[float] | None = None):
        super().__init__()
        assert len({m.version for m in members}) == 1, "ensemble members must share the feature version"
        self.members = nn.ModuleList(members)
        self.version = members[0].version
        self.sizes = [m.hidden for m in members]
        self.hidden = sum(self.sizes)
        self.peek_dim = 0
        w = weights or [1.0] * len(members)
        self.w = [x / sum(w) for x in w]

    def _split(self, hs: torch.Tensor):
        return torch.split(hs, self.sizes, dim=-1)

    def state(self, s: torch.Tensor) -> torch.Tensor:
        return torch.cat([m.state(s) for m in self.members], -1)

    def logits(self, hs: torch.Tensor, a: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        return sum(w * m.logits(h, a, seg) for w, m, h in zip(self.w, self.members, self._split(hs)))

    def move_logits(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return sum(w * m.move_logits(s, a) for w, m in zip(self.w, self.members))

    def belief(self, hs: torch.Tensor) -> torch.Tensor:
        return sum(w * m.belief(h) for w, m, h in zip(self.w, self.members, self._split(hs)))


def load_actor(path: str):
    """A policy file, or several joined with '+' as an ensemble."""
    paths = [p for p in str(path).split("+") if p]
    if len(paths) == 1:
        return load_policy(paths[0])
    return EnsembleActor([load_policy(p) for p in paths]).eval()
