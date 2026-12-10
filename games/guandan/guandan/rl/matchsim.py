"""Whole matches (deal after deal, until a team wins at level A) between policies, batched on the Rust core.

`play_matches` is used by scripts/evaluate_matches.py (who wins matches?) and scripts/estimate_match_value.py (how likely is each
team to win a match from every level state, which turns a deal's result into a change in match-win chance for training).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from ..agents import HeuristicAgent
from ..cards import ACE
from ..game import Match, team
from . import fast


def play_matches(starts: list, nets: list, rng: np.random.Generator, version: int, width: int = 64, max_deals: int = 80,
                 greedy: bool = True) -> list:
    """`starts[i]` = (team_levels, level_team, last_order or None); `nets[i]` = (policy for team 0, policy for team 1).
    Returns [(winning team or None if cut off, deals played)] for each match, in order."""
    core = fast.core
    out: list = [None] * len(starts)
    pending = list(range(len(starts)))
    live: list[dict] = []

    def deal_for(t: dict) -> None:
        m = t["m"]
        d = m.new_deal()
        for tr in m.pending_returns:
            m.give_return(tr.receiver, HeuristicAgent(0).choose_return(d.hands[tr.receiver], d.level))
        t["rs"] = fast.rs_from_deal(d)

    def start() -> None:
        while pending and len(live) < width:
            i = pending.pop()
            levels, lt, order = starts[i]
            t = {"i": i, "m": Match(seed=int(rng.integers(2**31)), team_levels=list(levels), level_team=lt,
                                   last_order=None if order is None else list(order)), "nets": nets[i]}
            deal_for(t)
            live.append(t)

    start()
    while live:
        groups: dict = defaultdict(list)
        for t in live:
            rs = t["rs"]
            while not rs.done and rs.n_legal() == 1:
                rs.play_index(0)
            if not rs.done:
                groups[id(t["nets"][team(rs.to_act)])].append(t)
        with torch.no_grad():
            for ts in groups.values():
                net = ts[0]["nets"][team(ts[0]["rs"].to_act)]
                deals = [t["rs"] for t in ts]
                S, A, n = core.batch_encode(deals, net.version)
                logits, _ = fast.policy_logits(net, S, A, n)
                idx, _, _ = fast.sample_rows(logits, n, rng, greedy=greedy)
                core.batch_play(deals, [int(k) for k in idx])
        still = []
        for t in live:
            rs = t["rs"]
            if rs.done:
                m = t["m"]
                win, up = rs.result()
                m.deals_played += 1
                if m.level_team == win and m.team_levels[win] == ACE and up >= 2:
                    out[t["i"]] = (win, m.deals_played)
                    continue
                m.team_levels[win] = min(ACE, m.team_levels[win] + up)
                m.level_team = win
                m.last_order = list(rs.finished)
                if m.deals_played >= max_deals:
                    out[t["i"]] = (None, m.deals_played)
                    continue
                deal_for(t)
            still.append(t)
        live = still
        start()
    return out
