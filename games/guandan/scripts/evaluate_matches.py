"""Who wins whole matches? Policy A against policy B (greedy), from the first deal (both teams at 2), seats swapped half of the time.

  python scripts/evaluate_matches.py --a runs/x/model.pt --b runs/ppo/team1.pt --matches 3000 --procs 11
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402


def chunk(args):
    a, b, n, seed = args
    import torch
    torch.set_num_threads(1)
    from guandan.rl.matchsim import play_matches
    from guandan.rl.ensemble import load_actor
    na, nb = load_actor(a), load_actor(b)
    rng = np.random.default_rng(seed)
    starts, nets, a_team = [], [], []
    for k in range(n):
        at = k % 2
        starts.append(([0, 0], None, None))
        nets.append((na, nb) if at == 0 else (nb, na))
        a_team.append(at)
    res = play_matches(starts, nets, rng, na.version)
    return [(w == at) if w is not None else None for (w, _), at in zip(res, a_team)], [d for _, d in res]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--matches", type=int, default=3000)
    ap.add_argument("--procs", type=int, default=11)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    per = max(2, a.matches // a.procs // 2 * 2)
    with ProcessPoolExecutor(a.procs) as ex:
        res = list(ex.map(chunk, [(a.a, a.b, per, a.seed + 31 * k) for k in range(a.procs)]))
    wins = [w for r in res for w in r[0] if w is not None]
    deals = [d for r in res for d in r[1]]
    p = float(np.mean(wins))
    print(f"{a.a} vs {a.b}: A wins {100 * p:.1f}% ± {100 * np.sqrt(p * (1 - p) / len(wins)):.1f} of {len(wins)} matches; mean {np.mean(deals):.1f} deals per match")
