"""Distill an ensemble of policies into one student, on the states the student itself reaches (DAgger-style).

  python scripts/distill_ensemble.py --student runs/team1/model.pt --teachers runs/ppo/team1.pt runs/ppo/guess1.pt --out runs/ens1 --decisions 20000000

Workers play deals with the student in all four seats (moves sampled), and at every decision also compute the teachers' averaged
move scores. The learner minimises KL(teacher || student) over the legal moves, so the student ends up choosing like the ensemble
in the situations it creates. Unlike search distillation the labels are exact (no sampling noise) and free.
"""
import argparse
import json
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

_W: dict = {}


def init(teachers):
    torch.set_num_threads(1)
    from guandan.rl.ensemble import load_actor
    _W["teacher"] = load_actor("+".join(teachers))
    _W["student"] = None


def play(seed, n_tables, latest, version, p_tribute=0.75):
    from guandan.agents import HeuristicAgent
    from guandan.rl import fast
    from guandan.rl.dmc import random_match
    from guandan.rl.policy import load_policy
    core = fast.core
    rng = np.random.default_rng(seed)
    for _ in range(5):                                   # the learner may be writing the file
        try:
            student = load_policy(latest)
            break
        except Exception:
            time.sleep(0.5)
    teacher = _W["teacher"]
    tables = []
    for _ in range(n_tables):
        m = random_match(rng, p_tribute)
        d = m.new_deal()
        for t in m.pending_returns:
            m.give_return(t.receiver, HeuristicAgent(0).choose_return(d.hands[t.receiver], d.level))
        tables.append(fast.rs_from_deal(d))
    S_out, A_out, n_out, T_out = [], [], [], []
    live = tables
    while True:
        nxt = []
        for rs in live:
            while not rs.done and rs.n_legal() == 1:
                rs.play_index(0)
            if not rs.done:
                nxt.append(rs)
        live = nxt
        if not live:
            break
        S, A, n = core.batch_encode(live, version)
        with torch.no_grad():
            lt, _ = fast.policy_logits(teacher, S, A, n)
            ls, _ = fast.policy_logits(student, S, A, n)
        idx, _, _ = fast.sample_rows(ls, n, rng)
        S_out.append(S), A_out.append(A), n_out.append(n), T_out.append(lt.numpy().astype(np.float16))
        core.batch_play(live, [int(i) for i in idx])
    return {"S": np.concatenate(S_out), "A": np.concatenate(A_out), "n": np.concatenate(n_out), "T": np.concatenate(T_out)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", default="runs/team1/model.pt")
    ap.add_argument("--teachers", nargs="+", default=["runs/ppo/team1.pt", "runs/ppo/guess1.pt"])
    ap.add_argument("--out", default="runs/ens1")
    ap.add_argument("--decisions", type=int, default=20_000_000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tables", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--mb", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=100_000, help="decisions gathered before each learning pass")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from guandan.rl.dmc import _device
    from guandan.rl.policy import load_policy, padded_log_probs, save_policy
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = _device(a.device)
    actor, critic = load_policy(a.student, critic=True)
    version = actor.version
    actor = actor.to(dev).train()
    opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
    latest = out / "latest.pt"
    save_policy(actor.cpu(), critic, latest)
    actor.to(dev)
    rng = np.random.default_rng(a.seed)
    log = open(out / "metrics.jsonl", "a")
    done = 0
    t0 = time.time()
    updates = 0
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.teachers,)) as pool:
        inflight = {pool.submit(play, int(rng.integers(2**31)), a.tables, str(latest), version) for _ in range(a.workers)}
        parts, got = [], 0
        while done < a.decisions:
            fin, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            inflight = set(inflight)
            for f in fin:
                r = f.result()
                parts.append(r)
                got += len(r["n"])
                inflight.add(pool.submit(play, int(rng.integers(2**31)), a.tables, str(latest), version))
            if got < a.chunk:
                continue
            S = np.concatenate([p["S"] for p in parts])
            A = np.concatenate([p["A"] for p in parts])
            n = np.concatenate([p["n"] for p in parts]).astype(np.int64)
            T = np.concatenate([p["T"] for p in parts])
            parts, got = [], 0
            off = np.concatenate([[0], np.cumsum(n)[:-1]])
            order = rng.permutation(len(n))
            kl_sum, k = 0.0, 0
            for st in range(0, len(order), a.mb):
                idx = order[st:st + a.mb]
                c = n[idx]
                seg = np.repeat(np.arange(len(idx)), c)
                pos = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
                rows = off[idx][seg] + pos
                t = lambda x, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(x)).to(dev, dt)
                s, ac, lt = t(S[idx]), t(A[rows]), t(T[rows])
                seg_t, pos_t, w = torch.from_numpy(seg).to(dev), torch.from_numpy(pos).to(dev), int(c.max())
                lp_t = padded_log_probs(lt, seg_t, pos_t, len(idx), w)
                lp_s = padded_log_probs(actor.logits(actor.state(s), ac, seg_t), seg_t, pos_t, len(idx), w)
                kl = (lp_t.exp() * (lp_t - lp_s)).sum(1).mean()
                opt.zero_grad()
                kl.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                opt.step()
                kl_sum += kl.item()
                k += 1
            done += len(n)
            updates += 1
            tmp = out / "latest.tmp.pt"
            save_policy(actor.cpu().eval(), critic, tmp)
            tmp.replace(latest)
            save_policy(actor, critic, out / "model.pt", decisions=done)
            actor.to(dev).train()
            row = {"decisions": done, "updates": updates, "kl": kl_sum / k, "minutes": (time.time() - t0) / 60}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
