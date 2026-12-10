"""How well do different ways of sampling hidden hands recover the real ones? (offline, on recorded deals)

  python scripts/measure_inference.py --db games.db --positions 150

At random mid-deal decisions of an AI seat in recorded deals (the real hands are known), draw sampled hidden hands the way the
search does and report, per hidden player, the share of their real cards (by card type) that a sampled hand contains.
Methods: uniform, the policy's belief head, the dedicated guesser, and the guesser with likelihood weighting of a larger pool.
"""
import argparse
import collections
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from guandan.cards import ctype  # noqa: E402
from guandan.review import move_from_record, start_deal  # noqa: E402
from guandan.rl import search  # noqa: E402
from guandan.rl.belief import belief_from_net, load_belief  # noqa: E402
from guandan.rl.policy import load_policy  # noqa: E402


def overlap(world, truth, seat):
    out = []
    for k in range(3):
        s = (seat + 1 + k) % 4
        a, b = collections.Counter(ctype(c) for c in world[s]), collections.Counter(ctype(c) for c in truth[s])
        out.append(sum((a & b).values()) / max(sum(b.values()), 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="games.db")
    ap.add_argument("--positions", type=int, default=150)
    ap.add_argument("--model", default="runs/ppo/team1.pt")
    ap.add_argument("--guesser", default="runs/belief/b2.pt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    rng = np.random.default_rng(a.seed)
    actor = load_policy(a.model)
    g = load_belief(a.guesser)
    v = actor.version
    recs = [json.loads(r) for (r,) in sqlite3.connect(a.db).execute("select record from deals order by id desc limit 300")]
    methods = {"uniform": lambda o: (None, 0.0, 0), "side head": lambda o: (search.belief_probs(actor, o), 1.0, 0),
               "guesser": lambda o: (belief_from_net(g, o), 1.0, 0)}
    for lt in (0.1, 0.3, 1.0):
        methods[f"guesser + lik pool 256, temp {lt}"] = (lambda lt: lambda o: (belief_from_net(g, o), 1.0, lt))(lt)
    for beta, iters in ((1.0, 20), (1.0, 60), (0.3, 60)):
        methods[f"guesser + MCMC swaps, beta {beta}, {iters} iters"] = (lambda b, it: lambda o: (belief_from_net(g, o), 1.0, ("mcmc", b, it)))(beta, iters)
    res = collections.defaultdict(list)
    n = 0
    while n < a.positions:
        rec = recs[int(rng.integers(len(recs)))]
        if len(rec["humans"]) != 1:
            continue
        human = rec["humans"][0]
        d = start_deal(rec)
        stop = int(rng.integers(20, len(rec["moves"]) - 5))
        for entry in rec["moves"][:stop]:
            d.play(move_from_record(entry))
        me = d.to_act
        if me == human or d.done or len(d.legal()) < 2:
            continue
        obs = d.observation(me)
        obs["known"] = None
        truth = [list(h) for h in d.hands]
        for name, fn in methods.items():
            bel, power, lt = fn(obs)
            if isinstance(lt, tuple):
                ws = search.mcmc_hands(obs, rng, actor, v, bel, power, 16, lt[2], 12, lt[1])
            elif lt:
                ws = search.likelihood_hands(obs, rng, actor, v, bel, power, 256, 16, 12, lt)
            else:
                ws = [search.sample_world(obs, rng, v, bel, power, hands_only=True) for _ in range(16)]
            res[name].append(np.mean([overlap(w, truth, me) for w in ws], axis=0))
        n += 1
    print(f"{n} positions; share of the real cards (by type) found in the sampled hands: next / partner / previous / mean")
    for name, rows in res.items():
        m = np.mean(rows, axis=0)
        print(f"  {name:<36} {m[0]:.3f}  {m[1]:.3f}  {m[2]:.3f}   {m.mean():.3f}")


if __name__ == "__main__":
    main()
