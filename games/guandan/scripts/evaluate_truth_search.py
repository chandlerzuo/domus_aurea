"""How strong would a player be that sees every hidden hand and searches? (The teacher for an oracle opponent.)

  python scripts/evaluate_truth_search.py --policy runs/ppo/model.pt --pairs 40 --procs 10 --samples 8 --topk 5

The teacher team picks, at each decision, among the policy's top moves by playing each one out `samples` times on the REAL deal (all
hands known) with the policy, and keeping the best average. The other team is the plain policy (greedy). Duplicate deals: each deal is
played twice with the teams' seats swapped. Prints levels per deal for the teacher team.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402


def truth_choice(rs, actor, rng, samples, topk, version, core, fast, search, torch):
    """Move index for the player to act, chosen by search on the true deal."""
    S, A, n = core.batch_encode([rs], version)
    with torch.no_grad():
        logits, _ = fast.policy_logits(actor, S, A, n)
    p = torch.softmax(logits, -1).numpy()
    order = [int(j) for j in np.argsort(-p)]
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
    search.rollout(sims, actor, version, rng, greedy=False)
    me = rs.to_act % 2
    tot = np.zeros(len(cand))
    for c, k in zip(sims, owner):
        win, up = c.result()
        tot[k] += up if win == me else -up
    return cand[int(np.argmax(tot))]


def chunk(args):
    policy, pairs, seed, samples, topk = args
    import torch
    torch.set_num_threads(1)
    from guandan.agents import HeuristicAgent
    from guandan.game import team
    from guandan.rl import fast, search
    from guandan.rl.dmc import random_match
    from guandan.rl.policy import load_policy
    core = fast.core
    actor = load_policy(policy)
    v = actor.version
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(pairs):
        m = random_match(rng, 0.75)
        d = m.new_deal()
        for t in m.pending_returns:
            m.give_return(t.receiver, HeuristicAgent(0).choose_return(d.hands[t.receiver], d.level))
        for teacher in (0, 1):
            rs = fast.rs_from_deal(d)
            while not rs.done:
                if rs.n_legal() == 1:
                    rs.play_index(0)
                elif rs.to_act % 2 == teacher:
                    rs.play_index(truth_choice(rs, actor, rng, samples, topk, v, core, fast, search, torch))
                else:
                    S, A, n = core.batch_encode([rs], v)
                    with torch.no_grad():
                        logits, _ = fast.policy_logits(actor, S, A, n)
                    rs.play_index(int(logits.argmax()))
            win, up = rs.result()
            out.append(up if win == teacher else -up)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="runs/ppo/model.pt")
    ap.add_argument("--pairs", type=int, default=40, help="deals per process (each is played twice)")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--topk", type=int, default=5)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.procs) as ex:
        res = list(ex.map(chunk, [(a.policy, a.pairs, 500 + k, a.samples, a.topk) for k in range(a.procs)]))
    x = np.array([v for r in res for v in r], float)
    print(f"truth-search team vs the plain policy: {x.mean():+.3f} ± {x.std() / np.sqrt(len(x)):.3f} levels/deal, wins {100 * (x > 0).mean():.1f}% of {len(x)} deals")
