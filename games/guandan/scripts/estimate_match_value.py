"""How likely is team 0 to win the match from each level state? (the table behind the match-value reward, `--match-value`)

  python scripts/estimate_match_value.py --policy runs/ppo/team1.pt --per-state 250 --out runs/matchvalue/team1.npy

For every state (team 0's level, team 1's level, whose level is played) matches are played to the end by the policy against itself
(sampled moves). The table W[a, b, lt] = P(team 0 wins the match), symmetrised: W[a, b, lt] = 1 - W[b, a, 1 - lt]. A deal's result
then moves a team's match-win chance from W(before) to W(after), instead of paying "levels".
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402


def chunk(args):
    policy, states, per, seed = args
    import torch
    torch.set_num_threads(1)
    from guandan.rl.ensemble import load_actor
    from guandan.rl.matchsim import play_matches
    net = load_actor(policy)
    rng = np.random.default_rng(seed)
    starts, nets, keys = [], [], []
    for (a, b, lt) in states:
        for _ in range(per):
            order = [int(x) for x in rng.permutation(4)]
            while order[0] % 2 != lt:                 # the team whose level is played finished first last time
                order = [int(x) for x in rng.permutation(4)]
            starts.append(([a, b], lt, order))
            nets.append((net, net))
            keys.append((a, b, lt))
    res = play_matches(starts, nets, rng, net.version, greedy=False)
    return keys, [w for w, _ in res]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="runs/ppo/team1.pt")
    ap.add_argument("--per-state", type=int, default=250)
    ap.add_argument("--procs", type=int, default=11)
    ap.add_argument("--out", default="runs/matchvalue/team1.npy")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    states = [(x, y, lt) for x in range(13) for y in range(13) for lt in (0, 1)]
    parts = [states[k::a.procs] for k in range(a.procs)]
    with ProcessPoolExecutor(a.procs) as ex:
        res = list(ex.map(chunk, [(a.policy, p, a.per_state, a.seed + 17 * k) for k, p in enumerate(parts)]))
    wins, cnt = np.zeros((13, 13, 2)), np.zeros((13, 13, 2))
    for keys, ws in res:
        for (x, y, lt), w in zip(keys, ws):
            if w is not None:
                cnt[x, y, lt] += 1
                wins[x, y, lt] += (w == 0)
    W = wins / np.maximum(cnt, 1)
    W = 0.5 * (W + 1 - W.transpose(1, 0, 2)[:, :, ::-1])      # symmetrise: team 0 at (a, b, lt) == 1 - team 0 at (b, a, 1 - lt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, W)
    print(f"saved {a.out}; matches per state {cnt.mean():.0f}")
    for lt in (0, 1):
        print(f"W[a, b, lt={lt}] (rows team 0's level 2..A at every other step, columns team 1's):")
        print(np.round(W[::3, ::3, lt], 2))
