"""Imitate one human: fine-tune a policy on the moves that person chose in recorded games.

  python scripts/clone_player.py --db games.db --player Blackstar --init runs/ppo/model.pt --out runs/clone/blackstar.pt

Every decision of the player with more than one legal move (passing included) is a training example: cross-entropy of the move
they played over the legal moves. Deals played with the AI's move suggestions are left out. Whole deals are held out (the last
`--val` share, by time), and the epoch with the best held-out loss is kept, because a few thousand moves overfit quickly.
The result is a policy file: use it as an agent with  ppo~:PATH  (samples like the person does) or  ppo:PATH  (their most likely move),
e.g. as a partner in scripts/evaluate_partner.py.
"""
import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from guandan.review import move_from_record, start_deal  # noqa: E402
from guandan.rl.dmc import _device  # noqa: E402
from guandan.rl.features import encode_actions, encode_state  # noqa: E402
from guandan.rl.policy import load_policy, padded_log_probs, save_policy  # noqa: E402


def decisions(rec: dict, seat: int, version: int):
    """(state, actions, index of the move played) for each decision of `seat` that had a choice."""
    d = start_deal(rec)
    for entry in rec["moves"]:
        m = move_from_record(entry)
        if entry[0] == seat:
            legal = d.legal()
            if len(legal) > 1:
                idx = next((j for j, x in enumerate(legal) if x.combo == m.combo and sorted(x.cards) == sorted(m.cards)), None)
                if idx is not None:
                    obs = d.observation(seat)
                    yield encode_state(obs, version), encode_actions(obs, version), idx
        d.play(m)


def pack(items):
    S = np.stack([s for s, _, _ in items]).astype(np.float32)
    n = np.array([len(a) for _, a, _ in items])
    A = np.concatenate([a for _, a, _ in items]).astype(np.float32)
    return {"S": S, "A": A, "n": n, "off": np.concatenate([[0], np.cumsum(n)[:-1]]), "chosen": np.array([c for _, _, c in items])}


def batch(d, idx, dev):
    c = d["n"][idx]
    seg = np.repeat(np.arange(len(idx)), c)
    pos = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
    rows = d["off"][idx][seg] + pos
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    return t(d["S"][idx]), t(d["A"][rows]), t(seg), t(pos), int(c.max()), t(d["chosen"][idx])


def evaluate(actor, d, dev, bs=1024):
    nll = acc = 0.0
    with torch.no_grad():
        for st in range(0, len(d["n"]), bs):
            idx = np.arange(st, min(st + bs, len(d["n"])))
            s, a, seg, pos, w, ch = batch(d, idx, dev)
            lp = padded_log_probs(actor.logits(actor.state(s), a, seg), seg, pos, len(idx), w)
            nll += -lp.gather(1, ch[:, None]).sum().item()
            acc += (lp.argmax(1) == ch).sum().item()
    return nll / len(d["n"]), acc / len(d["n"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--player", required=True)
    ap.add_argument("--init", default="runs/ppo/model.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--mb", type=int, default=128)
    ap.add_argument("--val", type=float, default=0.15, help="share of the player's deals (the latest) held out")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = _device(a.device)
    actor, critic = load_policy(a.init, critic=True)
    rows = sqlite3.connect(a.db).execute("SELECT record FROM deals ORDER BY id").fetchall()
    recs = [r for r in (json.loads(x) for (x,) in rows)
            if len(r["humans"]) == 1 and not r["assisted"] and r["names"][r["humans"][0]] == a.player]
    cut = int(len(recs) * (1 - a.val))
    sets = {"train": [], "val": []}
    for i, r in enumerate(recs):
        sets["train" if i < cut else "val"].extend(decisions(r, r["humans"][0], actor.version))
    train, val = pack(sets["train"]), pack(sets["val"])
    print(f"{len(recs)} deals of {a.player}: {len(train['n'])} training and {len(val['n'])} held-out decisions", flush=True)
    actor = actor.to(dev)
    base = evaluate(actor.eval(), val, dev)
    print(f"start (the model as is): held-out nll {base[0]:.3f}  top-1 {base[1]:.1%}", flush=True)
    rng = np.random.default_rng(a.seed)
    opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
    best, best_state = base[0], None
    for ep in range(a.epochs):
        actor.train()
        order = rng.permutation(len(train["n"]))
        t0, tot = time.time(), 0.0
        for st in range(0, len(order), a.mb):
            s, ac, seg, pos, w, ch = batch(train, order[st:st + a.mb], dev)
            lp = padded_log_probs(actor.logits(actor.state(s), ac, seg), seg, pos, len(ch), w)
            loss = -lp.gather(1, ch[:, None]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(ch)
        v = evaluate(actor.eval(), val, dev)
        print(f"epoch {ep + 1}: train nll {tot / len(order):.3f}  held-out nll {v[0]:.3f}  top-1 {v[1]:.1%}  {time.time() - t0:.0f}s", flush=True)
        if v[0] < best:
            best, best_state = v[0], {k: x.detach().cpu().clone() for k, x in actor.state_dict().items()}
    if best_state is None:
        print("no epoch beat the starting model on held-out decisions; nothing saved")
        return
    actor.load_state_dict(best_state)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_policy(actor.cpu().eval(), critic, a.out, cloned_from=a.player)
    print(f"saved {a.out} (held-out nll {best:.3f}, top-1 {evaluate(actor.eval(), val, 'cpu')[1]:.1%})")


if __name__ == "__main__":
    main()
