"""How strong is an oracle actor (policy with a peek at the hidden hands) against ordinary policies?

  python scripts/evaluate_oracle.py --oracle runs/oracle1/model.pt --opp runs/ppo/model.pt --lams 0 0.5 1 --deals 2000 --procs 10

Levels per deal for the oracle's team (positive = the oracle wins). Both sides sample their moves; the oracle's team is a random
side of a random match position. With no --oracle the plain --opp policy plays itself, with a fake zero peek, as a control (about 0).
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402


def chunk(args):
    oracle, opp, lam, deals, seed, guesser = args
    import torch
    torch.set_num_threads(1)
    from guandan.rl import fast
    from guandan.rl.dmc import REWARD_SCALE
    from guandan.rl.policy import add_peek, load_guesser, load_policy
    learner = load_policy(oracle or opp, critic=True)
    if not learner[0].peek_dim:
        learner = add_peek(*learner)
    net = load_policy(opp)
    g = load_guesser(guesser)
    rng = np.random.default_rng(seed)
    r = fast.play_batch(rng, deals, "ppo", learner, lambda _r: ("snapshot", net), 0.75, 0.95, REWARD_SCALE,
                        version=learner[0].version, peek_guesser=g, peek_lams=[lam])
    return r["scores_by"]["snapshot"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oracle", default="")
    ap.add_argument("--opp", default="runs/ppo/model.pt")
    ap.add_argument("--guesser", default="runs/belief/b2.pt")
    ap.add_argument("--lams", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    ap.add_argument("--deals", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    for lam in a.lams:
        per = max(32, a.deals // a.procs)
        with ProcessPoolExecutor(a.procs) as ex:
            res = list(ex.map(chunk, [(a.oracle, a.opp, lam, per, 1000 + k, a.guesser) for k in range(a.procs)]))
        x = np.array([v for r in res for v in r], float)
        print(f"lam {lam:4.2f}: {x.mean():+.3f} ± {x.std() / np.sqrt(len(x)):.3f} levels/deal for the oracle team, "
              f"wins {100 * (x > 0).mean():.1f}% of {len(x)} deals", flush=True)
