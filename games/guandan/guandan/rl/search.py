"""Test-time search on top of a policy network: perfect-information Monte Carlo (PIMC).

At a decision, the searcher sees only what the player sees: their hand, the cards played so
far, how many cards each player holds, the table and the move history. It then
  1. deals the unseen cards to the other three players at random (consistent with those counts),
     many times, giving sampled "worlds";
  2. for the policy's top few candidate moves, plays each one in every world and lets the policy
     play all four seats to the end of the deal (all rollouts advance together, in batches);
  3. picks the candidate with the best average result for the player's team, keeping the policy's
     own choice unless a candidate is clearly better.

Needs the Rust core (`guandan_core`).
"""
from __future__ import annotations

import numpy as np
import torch

from ..agents import Agent
from ..cards import N_CARDS, ctype
from ..combos import Kind
from . import fast
from .features import encode_actions, encode_state
from .policy import policy_step

core = fast.core


def _tuple(move) -> tuple:
    return int(move.combo.kind), move.combo.value, move.combo.size, [int(c) for c in move.cards]


def belief_probs(actor, obs: dict) -> np.ndarray:
    """(3, N_TYPES): the belief head's chance that the next / partner / previous player holds at least one
    copy of each card type."""
    s = torch.from_numpy(encode_state(obs, actor.version)).float()[None]
    with torch.no_grad():
        pr = torch.sigmoid(actor.belief(actor.state(s)))[0].numpy().reshape(3, -1)
    return pr[:, 0::2]


def sample_world(obs: dict, rng: np.random.Generator, version: int, bel: np.ndarray | None = None, power: float = 1.0,
                 hands_only: bool = False):
    """One possible state of the whole table consistent with what this player can see.

    Without `bel` the unseen cards are dealt uniformly at random. With `bel` (see `belief_probs`) each card
    goes to a player with probability proportional to belief ** power, times the places that player still has
    free, so the hand sizes always come out right and `power` = 0 is the uniform deal."""
    seat = obs["seat"]
    hands: list = [None] * 4
    hands[seat] = [int(c) for c in obs["hand"]]
    seen = set(obs["hand"]) | {c for p in obs["played"] for c in p}
    unseen = [c for c in range(N_CARDS) if c not in seen]
    # Public knowledge from the tribute: who was given which card (and who got a card back). A known card that has not been
    # played yet is in that player's hand in every sampled world.
    fixed: dict[int, list[int]] = {}
    for holder, card in obs.get("known") or ():
        if holder != seat and card in unseen:
            fixed.setdefault(holder, []).append(int(card))
            unseen.remove(card)
    rng.shuffle(unseen)
    others = [(seat + 1 + k) % 4 for k in range(3)]
    if bel is None or power <= 0:
        at = 0
        for s in others:
            n = obs["counts"][s] - len(fixed.get(s, ()))
            hands[s] = fixed.get(s, []) + [int(c) for c in unseen[at:at + n]]
            at += n
    else:
        w = (np.asarray(bel) + 1e-3) ** power          # (3, N_TYPES)
        cap = [obs["counts"][s] - len(fixed.get(s, ())) for s in others]
        out: list = [list(fixed.get(s, ())) for s in others]
        u = rng.random(len(unseen))
        for c, r in zip(unseen, u):
            t = ctype(c)
            ws = [w[k, t] * cap[k] for k in range(3)]
            tot = ws[0] + ws[1] + ws[2]
            if tot <= 0:
                break
            r *= tot
            k = 0 if r < ws[0] else 1 if r < ws[0] + ws[1] else 2
            out[k].append(int(c))
            cap[k] -= 1
        for k, s in enumerate(others):
            hands[s] = out[k]
    if hands_only:
        return hands
    return world_from_hands(hands, obs, version)


def world_from_hands(hands: list, obs: dict, version: int):
    """The deal as the observer sees it, but with these hands for everybody."""
    seat = obs["seat"]
    table, history = obs["table"], obs["history"]
    passes = 0
    if table is not None:
        for _, m in reversed(history):
            if m.combo.kind != Kind.PASS:
                break
            passes += 1
    return core.RsDeal.from_state(
        hands, obs["level"], seat, tuple(obs["team_levels"]), obs["level_team"],
        None if table is None else _tuple(table), obs["table_seat"], passes, list(obs["finished"]),
        [(s, _tuple(m)) for s, m in history], [[int(c) for c in p] for p in obs["played"]], version)


def hand_loglik(cands: list, obs: dict, actor, version: int, last_k: int) -> np.ndarray:
    """For each candidate set of hidden hands: the log-probability, under the policy, of the other three players' last `last_k`
    real decisions if they held those hands (replays the deal from its start in every candidate, together)."""
    me = obs["seat"]
    hist = obs["history"]
    pool = len(cands)
    ll = np.zeros(pool)
    if not hist:
        return ll
    first = len(hist) - last_k
    inits = [[sorted(list(h[s]) + [int(c) for c in obs["played"][s]]) for s in range(4)] for h in cands]
    rss = [core.RsDeal(i, obs["level"], hist[0][0], tuple(obs["team_levels"]), obs["level_team"], version) for i in inits]
    for t, (seat, m) in enumerate(hist):
        kind, value, size, cards = _tuple(m)
        if t >= first and seat != me:
            S, A, n = core.batch_encode(rss, version)
            with torch.no_grad():
                logits, _ = fast.policy_logits(actor, S, A, n)
            off = np.concatenate([[0], np.cumsum(n)[:-1]])
            lg = logits.numpy()
            for w, rs in enumerate(rss):
                seg = lg[off[w]:off[w] + n[w]]
                seg = seg - seg.max()
                lse = np.log(np.exp(seg).sum())
                j = next((i for i, x in enumerate(rs.legal()) if x[0] == kind and x[1] == value and x[2] == size), None)
                ll[w] += (seg[j] - lse) if j is not None else -20.0
        for rs in rss:
            rs.play(kind, value, size, cards)
    return ll


def likelihood_hands(obs: dict, rng: np.random.Generator, actor, version: int, bel, power: float, pool: int, keep: int,
                     last_k: int = 12, temp: float = 1.0) -> list:
    """`keep` hidden-hand samples drawn from a pool of `pool` samples, weighted by how likely the policy finds the other three
    players' last `last_k` real decisions if they held those hands (the plays and passes carry information about the cards).
    temp 0 = no weighting, 1 = the plain likelihood."""
    cands = [sample_world(obs, rng, version, bel, power, hands_only=True) for _ in range(pool)]
    if not obs["history"] or temp <= 0:
        return cands[:keep]
    ll = hand_loglik(cands, obs, actor, version, last_k)
    likelihood_hands.last_ll = ll
    wts = np.exp(temp * (ll - ll.max()))
    wts /= wts.sum()
    return [cands[i] for i in rng.choice(pool, size=keep, p=wts)]


def mcmc_hands(obs: dict, rng: np.random.Generator, actor, version: int, bel, power: float, chains: int, iters: int,
               last_k: int = 12, beta: float = 1.0) -> list:
    """Hidden-hand samples from chains that start at ordinary samples and then swap one card between two hidden players at a time,
    keeping a swap when it makes the other players' last `last_k` real decisions more likely under the policy (Metropolis, inverse
    temperature `beta`). Hand sizes never change."""
    me = obs["seat"]
    others = [(me + 1 + k) % 4 for k in range(3)]
    cur = [sample_world(obs, rng, version, bel, power, hands_only=True) for _ in range(chains)]
    if not obs["history"] or iters <= 0:
        return cur
    ll = hand_loglik(cur, obs, actor, version, last_k)
    for _ in range(iters):
        prop = []
        for h in cur:
            a, b = rng.choice(3, size=2, replace=False)
            sa, sb = others[a], others[b]
            if not h[sa] or not h[sb]:
                prop.append(h)
                continue
            ca, cb = h[sa][int(rng.integers(len(h[sa])))], h[sb][int(rng.integers(len(h[sb])))]
            g = [list(x) for x in h]
            g[sa].remove(ca), g[sb].remove(cb)
            g[sa].append(cb), g[sb].append(ca)
            prop.append(g)
        new = hand_loglik(prop, obs, actor, version, last_k)
        acc = np.log(rng.random(chains)) < beta * (new - ll)
        for w in range(chains):
            if acc[w]:
                cur[w], ll[w] = prop[w], new[w]
    return cur


def rollout(sims: list, actor, version: int, rng: np.random.Generator, greedy: bool = True) -> None:
    """Play every deal to the end with the policy (greedy unless `greedy` is False), all together."""
    live = sims
    while True:
        nxt = []
        for s in live:
            while not s.done and s.n_legal() == 1:
                s.play_index(0)
            if not s.done:
                nxt.append(s)
        live = nxt
        if not live:
            return
        S, A, n = core.batch_encode(live, version)
        with torch.no_grad():
            logits, _ = fast.policy_logits(actor, S, A, n)
        idx, _, _ = fast.sample_rows(logits, n, rng, greedy=greedy)
        core.batch_play(live, [int(i) for i in idx])


def truth_choice(rs, actor, rng: np.random.Generator, samples: int = 8, topk: int = 5, version: int | None = None) -> int:
    """Move index for the player to act in the real deal `rs`, chosen by a player who SEES EVERY HAND: the policy's top `topk` moves
    are each played out `samples` times with the policy (sampled) on a copy of the true deal, and the best average wins. A strong
    oracle opponent for training and tests; far too slow to ship (tens of ms a decision)."""
    v = actor.version if version is None else version
    S, A, n = core.batch_encode([rs], v)
    with torch.no_grad():
        logits, _ = fast.policy_logits(actor, S, A, n)
    order = [int(j) for j in np.argsort(-logits.numpy())]
    cand = order[:topk]
    if len(cand) < 2:
        return order[0]
    sims, owner = [], []
    for k, j in enumerate(cand):
        for _ in range(samples):
            c = rs.copy()
            c.play_index(j)
            sims.append(c)
            owner.append(k)
    rollout(sims, actor, v, rng, greedy=False)
    me = rs.to_act % 2
    tot = np.zeros(len(cand))
    for c, k in zip(sims, owner):
        win, up = c.result()
        tot[k] += up if win == me else -up
    return cand[int(np.argmax(tot))]


def search_values(actor, obs: dict, rng: np.random.Generator, worlds: int = 16, topk: int = 3,
                  min_prob: float = 0.03, belief: float = 0.0, belief_net=None, lik=None):
    """Candidate moves, the policy's probabilities over all legal moves, and each candidate's
    estimated result (levels for the player's team). `None` when there is only one candidate."""
    v = actor.version
    _, _, p = policy_step(actor, encode_state(obs, v), encode_actions(obs, v), rng, greedy=True)
    order = [int(j) for j in np.argsort(-p)]
    cand = [order[0]] + [j for j in order[1:topk] if p[j] >= min_prob]
    if len(cand) < 2:
        return None
    bel = None
    if belief > 0:
        if belief_net is not None:
            if hasattr(belief_net, "from_obs"):          # an experiment's stand-in (rl/cheat.py)
                bel = belief_net.from_obs(obs)
            elif hasattr(belief_net, "cfg"):               # a sequence guesser (rl/seqbelief.py)
                from .seqbelief import belief_from_seq
                bel = belief_from_seq(belief_net, obs)
            else:
                from .belief import belief_from_net
                bel = belief_from_net(belief_net, obs)   # the dedicated hidden-hand guesser (rl/belief.py)
        else:
            bel = belief_probs(actor, obs)
    if lik and lik[0] > worlds:       # (pool, last_k, temp): weight the sampled hands by how well they explain the others' recent plays
        ws = [world_from_hands(h, obs, v) for h in likelihood_hands(obs, rng, actor, v, bel, belief, lik[0], worlds, lik[1], lik[2])]
    else:
        ws = [sample_world(obs, rng, v, bel, belief) for _ in range(worlds)]
    sims, owner = [], []
    for w in ws:
        for k, j in enumerate(cand):
            c = w.copy()
            c.play_index(j)
            sims.append(c)
            owner.append(k)
    rollout(sims, actor, v, rng)
    me = obs["seat"] % 2
    tot, cnt = np.zeros(len(cand)), np.zeros(len(cand))
    for c, k in zip(sims, owner):
        win, up = c.result()
        tot[k] += up if win == me else -up
        cnt[k] += 1
    return cand, p, tot / cnt


def solve_choice(actor, obs: dict, rng: np.random.Generator, worlds: int = 16, budget: int = 100_000,
                 belief: float = 0.0):
    """Endgame by exact solving: sample hidden hands, solve each sampled world exactly (every player choosing the
    best move for their team), and pick the move with the best average value. The policy's probability breaks
    ties. Returns the chosen index into obs["legal"] and the per-move mean values, or None when too few of the
    sampled worlds could be solved within `budget` positions each."""
    v = actor.version
    bel = belief_probs(actor, obs) if belief > 0 else None
    tot, done = None, 0
    for _ in range(worlds):
        vals = sample_world(obs, rng, v, bel, belief).solve(budget)
        if vals is None:
            continue
        vals = np.asarray(vals, dtype=float)
        tot = vals if tot is None else tot + vals
        done += 1
    if done * 2 < worlds:
        return None
    mean = tot / done
    _, _, p = policy_step(actor, encode_state(obs, v), encode_actions(obs, v), rng, greedy=True)
    return int(np.argmax(mean + 1e-3 * p)), mean


def improved_policy(p: np.ndarray, cand: list[int], val: np.ndarray, tau: float) -> np.ndarray:
    """The policy shifted toward better-looking candidates: they share their original total
    probability in proportion to p * exp(value / tau); every other move keeps its probability."""
    w = np.log(p[cand] + 1e-12) + np.asarray(val) / tau
    w = np.exp(w - w.max())
    t = p.copy()
    t[cand] = p[cand].sum() * w / w.sum()
    return t


def search_choice(actor, obs: dict, rng: np.random.Generator, worlds: int = 16, topk: int = 3,
                  min_prob: float = 0.03, margin: float = 0.0, belief: float = 0.0, belief_net=None, lik=None) -> tuple[int, dict]:
    """Index into obs["legal"] and a report: candidates with their policy probability and
    estimated result (levels for the player's team)."""
    res = search_values(actor, obs, rng, worlds, topk, min_prob, belief, belief_net, lik)
    if res is None:
        _, _, p = policy_step(actor, encode_state(obs, actor.version), encode_actions(obs, actor.version),
                              rng, greedy=True)
        return int(p.argmax()), {"searched": False}
    cand, p, val = res
    best = int(np.argmax(val))
    pick = best if val[best] - val[0] > margin else 0
    return cand[pick], {"searched": True, "cands": [(int(j), round(float(p[j]), 3), round(float(x), 2))
                                                    for j, x in zip(cand, val)], "changed": pick != 0}


class SearchAgent(Agent):
    """The policy plus search; plays like `PolicyAgent` when the search finds nothing better."""

    name = "ppo+"

    def __init__(self, actor, seed: int | None = None, worlds: int = 16, topk: int = 3, margin: float = 0.0,
                 belief: float = 0.0, endgame_cards: int = 0, endgame_worlds: int = 128, endgame_topk: int = 99,
                 solve_cards: int = 0, solve_worlds: int = 16, solve_budget: int = 100_000, plan_sets: int = 0, belief_net=None,
                 lead_worlds: int = 0, lead_topk: int = 0, lik=None):
        super().__init__(seed)
        self.lik = lik                      # (pool, last_k, temp) or None: see likelihood_hands
        self.lead_worlds, self.lead_topk = lead_worlds, lead_topk     # more search when LEADING a trick (0 = the ordinary numbers)
        self.actor, self.worlds, self.topk, self.margin, self.belief = actor, worlds, topk, margin, belief
        # With few cards left (all hands together), look at every legal move with many more sampled hands: the
        # hidden cards are few, so sampled worlds are close to the truth and the extra search is cheap.
        self.endgame_cards, self.endgame_worlds, self.endgame_topk = endgame_cards, endgame_worlds, endgame_topk
        # With very few cards left, solve sampled worlds exactly instead of playing them out with the policy.
        self.solve_cards, self.solve_worlds, self.solve_budget = solve_cards, solve_worlds, solve_budget
        # The endgame search also switches on when the player's own hand splits into at most this many sets, however many cards
        # are left on the table: choosing the order in which to lead the last few sets is where people beat the model.
        self.plan_sets = plan_sets
        self.belief_net = belief_net      # a rl.belief.BeliefNet used instead of the policy's belief head when sampling hidden hands

    def act(self, obs: dict) -> int:
        legal = obs["legal"]
        if len(legal) == 1:
            return 0
        if sum(obs["counts"]) <= self.solve_cards:
            res = solve_choice(self.actor, obs, self.rng, self.solve_worlds, self.solve_budget, self.belief)
            if res is not None:
                i, mean = res
                self.info = {"solved": {f"{legal[j].combo} x{len(legal[j].cards)}": {"value": round(float(x), 2)}
                                        for j, x in enumerate(mean)}}
                return i
        near_done = False
        if self.plan_sets:
            from .plan import min_sets
            near_done = min_sets(obs["hand"], obs["level"]) <= self.plan_sets
        if sum(obs["counts"]) <= self.endgame_cards or near_done:
            i, report = search_choice(self.actor, obs, self.rng, self.endgame_worlds, min(len(legal), self.endgame_topk), min_prob=0.0,
                                      margin=self.margin, belief=self.belief, belief_net=self.belief_net, lik=self.lik)
        else:
            lead = obs["leading"]
            i, report = search_choice(self.actor, obs, self.rng, (self.lead_worlds or self.worlds) if lead else self.worlds,
                                      (self.lead_topk or self.topk) if lead else self.topk, margin=self.margin,
                                      belief=self.belief, belief_net=self.belief_net, lik=self.lik)
        if report["searched"]:
            self.info = {"search": {f"{legal[j].combo} x{len(legal[j].cards)}": {"p": pr, "value": v}
                                    for j, pr, v in report["cands"]}}
        return i
