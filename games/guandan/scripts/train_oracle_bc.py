"""Teach an oracle actor to play like the truth-search teacher (data from scripts/gen_truth_data.py).

  python scripts/train_oracle_bc.py --data runs/oracle2/data --init runs/oracle1/model.pt --out runs/oracle2 --epochs 3

Cross-entropy of the teacher's move over the legal moves. Each decision gets a random share `lam` of truth in the peek, so the
student learns to use whatever the peek holds. Held-out shards report the loss and the teacher-move accuracy per `lam`.
"""
import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from guandan.rl.dmc import _device  # noqa: E402
from guandan.rl.policy import load_policy, save_policy, padded_log_probs  # noqa: E402


def load(files):
    parts = [np.load(f) for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("S", "A", "n", "chosen", "O", "G")}
    d["off"] = np.concatenate([[0], np.cumsum(d["n"])[:-1]])
    return d


def batch(d, idx, lam, dev):
    c = d["n"][idx]
    seg = np.repeat(np.arange(len(idx)), c)
    pos = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
    rows = d["off"][idx][seg] + pos
    t = lambda x, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(x)).to(dev, dt)
    lam_t = t(lam)[:, None]
    p = lam_t * t(d["O"][idx]) + (1 - lam_t) * t(d["G"][idx]) / 255
    s = torch.cat([t(d["S"][idx]), torch.round(p * 255), torch.round(lam_t * 255)], 1)
    return s, t(d["A"][rows]), torch.from_numpy(seg).to(dev), torch.from_numpy(pos).to(dev), int(c.max()), torch.from_numpy(d["chosen"][idx]).to(dev)


def evaluate(actor, d, lams, dev, bs=4096):
    out = {}
    with torch.no_grad():
        for lam in lams:
            nll = acc = 0.0
            for st in range(0, len(d["n"]), bs):
                idx = np.arange(st, min(st + bs, len(d["n"])))
                s, a, seg, pos, w, ch = batch(d, idx, np.full(len(idx), lam, np.float32), dev)
                lp = padded_log_probs(actor.logits(actor.state(s), a, seg), seg, pos, len(idx), w)
                nll += -lp.gather(1, ch[:, None]).sum().item()
                acc += (lp.argmax(1) == ch).sum().item()
            out[lam] = (nll / len(d["n"]), acc / len(d["n"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="runs/oracle2/data")
    ap.add_argument("--init", default="runs/oracle1/model.pt")
    ap.add_argument("--out", default="runs/oracle2")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lams", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0], help="truth shares drawn per decision")
    ap.add_argument("--chunk", type=int, default=100, help="shards held in memory at once")
    ap.add_argument("--peek-lr-mult", type=float, default=1.0, help="learning-rate multiplier for the first layer (it holds the peek columns)")
    ap.add_argument("--mb", type=int, default=2048)
    ap.add_argument("--val-shards", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.data}/shard_*.npz"))
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(files))
    val = load([files[i] for i in perm[:a.val_shards]])
    train_files = [files[i] for i in perm[a.val_shards:]]
    dev = _device(a.device)
    actor, critic = load_policy(a.init, critic=True)
    assert actor.peek_dim, "--init must be an oracle actor"
    actor = actor.to(dev).train()
    peek_w = actor.state[0].weight
    rest = [q for q in actor.parameters() if q is not peek_w]
    opt = torch.optim.Adam([{"params": rest, "mult": 1.0}, {"params": [peek_w], "mult": a.peek_lr_mult}], lr=a.lr)
    n_dec = sum(len(np.load(f)["n"]) for f in train_files[:5]) / 5 * len(train_files)
    total_steps = int(a.epochs * n_dec / a.mb)
    print(f"{len(train_files)} train shards (~{n_dec:,.0f} decisions), {len(val['n']):,} held out; {total_steps} steps on {dev}", flush=True)
    print("start", {k: (round(v[0], 3), round(v[1], 3)) for k, v in evaluate(actor.eval(), val, [0.0, 0.5, 1.0], dev).items()}, flush=True)
    actor.train()
    step, t0 = 0, time.time()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        order = [train_files[i] for i in rng.permutation(len(train_files))]
        for c0 in range(0, len(order), a.chunk):
            d = load(order[c0:c0 + a.chunk])
            idx_all = rng.permutation(len(d["n"]))
            for st in range(0, len(idx_all), a.mb):
                idx = idx_all[st:st + a.mb]
                for g in opt.param_groups:
                    g["lr"] = a.lr * g["mult"] * max(0.1, 1 - step / max(total_steps, 1))
                s, ac, seg, pos, w, ch = batch(d, idx, rng.choice(a.lams, len(idx)).astype(np.float32), dev)
                lp = padded_log_probs(actor.logits(actor.state(s), ac, seg), seg, pos, len(idx), w)
                loss = -lp.gather(1, ch[:, None]).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                opt.step()
                step += 1
                if step % 200 == 0:
                    print(f"step {step}/{total_steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
            res = evaluate(actor.eval(), val, [0.0, 0.5, 1.0], dev)
            actor.train()
            print(f"epoch {ep} chunk {c0 // a.chunk}: held-out (nll, top-1) " + str({k: (round(v[0], 3), round(v[1], 3)) for k, v in res.items()}), flush=True)
            save_policy(actor.cpu().eval(), critic, Path(a.out) / "model.pt")
            actor.to(dev).train()


if __name__ == "__main__":
    main()
