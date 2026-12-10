"""Fixed evaluation suite: one agent against several opponents on the same duplicate deals, in parallel.

  python scripts/evaluate_suite.py --a ppo+ --vs ppo ppo:runs/ppo/v1.pt heuristic --pairs 1000 --procs 10

An agent spec is  KIND[:PATH][,key=value ...]  with KIND one of
  heuristic, random, style:NAME (bomber, turtle, overtaker, breaker, keeper, noisy, single_dumper, sprinter, hoarder), dmc, ppo (greedy policy), ppo~ (sampled), ppo+ / search (policy + search)
e.g.  ppo+:runs/ppo/model.pt,worlds=64,topk=5,margin=0.1,belief=1.0
Search keys: worlds, topk, margin, belief (0 = uniform hidden hands, 1 = weight by the belief head),
  eg (use the endgame search once all hands together hold at most this many cards), egworlds, egtopk,
  solve (exactly solve sampled worlds once all hands together hold at most this many cards), sworlds, sbudget,
  snet=PATH (the same with a sequence guesser, rl/seqbelief.py),
  bnet=PATH (deal hidden hands with a dedicated hidden-hand guesser, rl/belief.py),
  sets (use the endgame search whenever the player's own hand splits into at most this many sets).

Every number is levels per deal for the first agent, with its standard error over 2 x pairs deals
(each deal is played twice with the teams swapped). The same seeds are used for every opponent,
so differences between rows are paired.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402


def parse(spec: str):
    head, _, opts = spec.partition(",")
    kind, _, path = head.partition(":")
    kw = dict(p.split("=", 1) for p in opts.split(",") if p)
    return kind, path, kw


def factory(spec: str):
    import torch
    torch.set_num_threads(1)
    kind, path, kw = parse(spec)
    if kind in ("ppo+", "search"):
        from guandan.rl.ensemble import load_actor
        from guandan.rl.policy import DEFAULT_POLICY
        from guandan.rl.search import SearchAgent
        actor = load_actor(path or str(DEFAULT_POLICY))
        bnet = None
        if kw.get("cheat"):                 # cheat=LAM: sample hidden hands from lam * the TRUE hands + (1 - lam) * the guesser (an upper bound on better inference)
            from guandan import game
            from guandan.rl.belief import load_belief
            from guandan.rl.cheat import CheatBelief
            game.EXPOSE_HANDS = True
            bnet = CheatBelief(load_belief(kw.get("bnet") or "runs/belief/b2.pt"), float(kw["cheat"]), {"all": (0, 1, 2), "partner": (1,), "opp": (0, 2)}[kw.get("slots", "all")])
        elif kw.get("bnet"):
            from guandan.rl.belief import load_belief
            bnet = load_belief(kw["bnet"])
        if kw.get("snet"):
            from guandan.rl.seqbelief import load_seq
            bnet = load_seq(kw["snet"])
        return lambda seed: SearchAgent(actor, seed=seed, worlds=int(kw.get("worlds", 32)), topk=int(kw.get("topk", 4)),
                                        margin=float(kw.get("margin", 0.0)), belief=float(kw.get("belief", 0.0)),
                                        endgame_cards=int(kw.get("eg", 0)), endgame_worlds=int(kw.get("egworlds", 128)), endgame_topk=int(kw.get("egtopk", 99)),
                                        solve_cards=int(kw.get("solve", 0)), solve_worlds=int(kw.get("sworlds", 16)),
                                        solve_budget=int(kw.get("sbudget", 100000)), plan_sets=int(kw.get("sets", 0)), belief_net=bnet,
                                        lead_worlds=int(kw.get("lw", 0)), lead_topk=int(kw.get("ltk", 0)),
                                        lik=(int(kw["lp"]), int(kw.get("lk", 12)), float(kw.get("lt", 1.0))) if kw.get("lp") else None)
    if kind in ("ppo", "ppo~", "bc"):
        from guandan.rl.ensemble import load_actor
        from guandan.rl.policy import DEFAULT_POLICY, PolicyAgent
        actor = load_actor(path or str(DEFAULT_POLICY if kind != "bc" else DEFAULT_POLICY.with_name("bc.pt")))
        return lambda seed: PolicyAgent(actor, seed=seed, greedy=kind != "ppo~")
    if kind in ("lead", "follow"):          # lead:CLONE,main=PATH[,sample=1]: CLONE chooses when leading (kind "follow": when following)
        from guandan.rl.policy import DEFAULT_POLICY, load_policy
        from guandan.rl.variants import HybridAgent
        special, main = load_policy(path), load_policy(kw.get("main") or DEFAULT_POLICY)
        samp = kw.get("sample") == "1"
        if kind == "lead":
            return lambda seed: HybridAgent(special, main, seed, lead_greedy=not samp)
        return lambda seed: HybridAgent(main, special, seed, follow_greedy=not samp)
    if kind == "bombsaver":                  # bombsaver:PATH,t=12[,lead=1]: no bombs while every opponent holds more than t cards
        from guandan.rl.policy import DEFAULT_POLICY, load_policy
        from guandan.rl.variants import BombSaverAgent
        actor = load_policy(path or DEFAULT_POLICY)
        return lambda seed: BombSaverAgent(actor, int(kw.get("t", 12)), seed, keep_on_lead=kw.get("lead", "1") == "1")
    if kind == "dmc":
        from guandan.rl.dmc import DEFAULT_MODEL, DMCAgent, load_net
        net = load_net(path or DEFAULT_MODEL)
        return lambda seed: DMCAgent(net, seed=seed)
    if kind == "style":
        from guandan.agents import make_style
        return lambda seed: make_style(path, seed)
    from guandan.agents import AGENTS
    return lambda seed: AGENTS[kind](seed=seed)


def chunk(args):
    a, b, pairs, seed = args
    from guandan.evaluate import duplicate
    r = duplicate(factory(a), factory(b), pairs, seed)
    return r["points_per_deal"], r["stderr"], r["win_rate"], r["deals"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--vs", nargs="+", required=True)
    ap.add_argument("--pairs", type=int, default=1000, help="duplicate pairs per opponent (total, across processes)")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2024, help="the same seed for every opponent")
    a = ap.parse_args()
    per = max(1, a.pairs // a.procs)
    print(f"{a.a}  |  {per * a.procs} pairs = {2 * per * a.procs} deals per row")
    print(f"{'opponent':46s} {'levels/deal':>16s} {'win rate':>9s} {'minutes':>8s}")
    with ProcessPoolExecutor(a.procs) as ex:
        for b in a.vs:
            t0 = time.time()
            res = list(ex.map(chunk, [(a.a, b, per, a.seed + 7919 * k) for k in range(a.procs)]))
            m = np.mean([r[0] for r in res])
            se = np.sqrt(sum(r[1] ** 2 for r in res)) / len(res)
            win = np.mean([r[2] for r in res])
            print(f"{b:46s} {m:+9.3f} ± {se:.3f} {win:9.1%} {(time.time() - t0) / 60:8.1f}", flush=True)
