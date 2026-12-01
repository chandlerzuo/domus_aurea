"""Labels for an oracle student: a team that sees every hidden hand and searches (scripts/evaluate_truth_search.py) plays against
the policies in --opps, and every decision of the teacher team is saved with the move the search chose.

  python scripts/gen_truth_data.py --out runs/oracle2/data --minutes 150 --procs 10

Each shard (.npz) holds, per decision: S (state), A (legal moves, flat), n (their number), chosen (the search's pick), O (the true
hidden hands), G (the guesser's guess, 0..255). scripts/train_oracle_bc.py turns them into peek inputs with any share of truth.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402


def worker(args):
    policy, opps, guesser, out, seed, deadline, samples, topk, per_shard = args
    import torch
    torch.set_num_threads(1)
    from evaluate_truth_search import truth_choice
    from guandan.agents import HeuristicAgent
    from guandan.rl import fast, search
    from guandan.rl.dmc import random_match
    from guandan.rl.policy import load_guesser, load_policy
    core = fast.core
    actor = load_policy(policy)
    nets = [load_policy(p) for p in opps]
    g_net = load_guesser(guesser)
    v = actor.version
    rng = np.random.default_rng(seed)
    shard, total = 0, 0
    while time.time() < deadline:
        S, A, n, ch, O = [], [], [], [], []
        for _ in range(per_shard):
            m = random_match(rng, 0.75)
            d = m.new_deal()
            for t in m.pending_returns:
                m.give_return(t.receiver, HeuristicAgent(0).choose_return(d.hands[t.receiver], d.level))
            rs = fast.rs_from_deal(d)
            teacher = int(rng.integers(2))
            opp = nets[int(rng.integers(len(nets)))]
            while not rs.done:
                if rs.n_legal() == 1:
                    rs.play_index(0)
                    continue
                seat = rs.to_act
                if seat % 2 == teacher:
                    i = truth_choice(rs, actor, rng, samples, topk, v, core, fast, search, torch)
                    a = rs.encode_actions(v)
                    S.append(rs.encode_state(seat, v)), A.append(a), n.append(len(a)), ch.append(i), O.append(rs.encode_oracle(seat))
                    rs.play_index(i)
                else:
                    Sx, Ax, nx = core.batch_encode([rs], opp.version)
                    with torch.no_grad():
                        logits, _ = fast.policy_logits(opp, Sx, Ax, nx)
                    idx, _, _ = fast.sample_rows(logits, nx, rng)
                    rs.play_index(int(idx[0]))
        S = np.stack(S)
        with torch.no_grad():
            G = np.concatenate([torch.sigmoid(g_net(torch.from_numpy(S[k:k + 4096]).float())).numpy() for k in range(0, len(S), 4096)])
        np.savez(Path(out) / f"shard_{seed}_{shard:04d}.npz", S=S, A=np.concatenate(A), n=np.asarray(n, np.int32),
                 chosen=np.asarray(ch, np.int64), O=np.stack(O), G=np.rint(G * 255).astype(np.uint8))
        total += len(S)
        shard += 1
        print(f"proc {seed}: {total} decisions in {shard} shards", flush=True)
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="runs/ppo/model.pt", help="the policy the search rolls out with")
    ap.add_argument("--opps", nargs="+", default=["runs/ppo/model.pt", "runs/ppo/round2.pt", "runs/ppo/team1.pt", "runs/ppo/guess1.pt"])
    ap.add_argument("--guesser", default="runs/belief/b2.pt")
    ap.add_argument("--out", default="runs/oracle2/data")
    ap.add_argument("--minutes", type=float, default=150)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--per-shard", type=int, default=20, help="deals per shard file")
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    end = time.time() + 60 * a.minutes
    with ProcessPoolExecutor(a.procs) as ex:
        res = list(ex.map(worker, [(a.policy, a.opps, a.guesser, a.out, a.seed + k, end, a.samples, a.topk, a.per_shard) for k in range(a.procs)]))
    print("total decisions", sum(res))
