"""Imitation warm start from the heuristic, then PPO fine-tuning with an oracle critic.

  python scripts/train_ppo.py --bc-deals 200000 --ppo-deals 1000000 --out runs/ppo
  python scripts/train_ppo.py --bc-deals 0 --ppo-deals 1000000 --out runs/ppo   # PPO from runs/ppo/bc.pt
  python scripts/train_ppo.py --bc-deals 0 --ppo-deals 1000000 --resume          # continue from model.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guandan.rl.ppo import PPOConfig, train  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-deals", type=int, default=200_000)
    ap.add_argument("--ppo-deals", type=int, default=1_000_000)
    ap.add_argument("--out", default="runs/ppo")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--entropy", type=float, default=0.003)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", help="start from this policy checkpoint (widened to --version if older)")
    ap.add_argument("--version", type=int, default=1, help="feature version for new networks / widening (1 or 2)")
    ap.add_argument("--steps-per-update", type=int, default=65536)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--queue", type=int, default=1, help="tasks queued per actor; more keeps actors busy but trains on staler data")
    ap.add_argument("--tables", type=int, default=32, help="deals each actor plays side by side (Rust core)")
    ap.add_argument("--league", nargs="*", default=[], help="checkpoints that stay in the opponent pool all run (any feature version)")
    ap.add_argument("--p-heuristic", type=float, default=PPOConfig.p_heuristic)
    ap.add_argument("--p-dmc", type=float, default=PPOConfig.p_dmc)
    ap.add_argument("--p-snapshot", type=float, default=PPOConfig.p_snapshot, help="share of deals against league + snapshots")
    ap.add_argument("--match-bonus", type=float, default=0.0, help="extra levels of reward for the deal that ends the match")
    ap.add_argument("--p-endgame", type=float, default=0.0, help="share of deals that start late (12-40 cards left in total)")
    ap.add_argument("--p-runout", type=float, default=0.0, help="share of deals that start from a constructed saved-runout position")
    ap.add_argument("--styles", nargs="*", default=[], help="scripted opponent styles to train against (agents.STYLE_NAMES)")
    ap.add_argument("--p-style", type=float, default=0.0, help="share of deals against those styles")
    ap.add_argument("--shape-first", type=float, default=0.0, help="extra reward (levels) for the player who goes out first")
    ap.add_argument("--shape-bomb", type=float, default=0.0, help="extra reward (levels) per bomb the player plays")
    ap.add_argument("--style-coef", type=float, default=0.0, help="weight of the auxiliary loss that names the opponent's style")
    ap.add_argument("--max-snapshots", type=int, default=PPOConfig.max_snapshots, help="rolling snapshots kept as opponents (the --league files are always kept)")
    ap.add_argument("--widen-hidden", type=int, default=0, help="widen the starting networks to this many hidden units, keeping their behaviour")
    ap.add_argument("--shape-sets", type=float, default=0.0, help="levels per set removed from the own fewest-sets plan (potential-based, denser signal)")
    ap.add_argument("--shape-left", type=float, default=0.0, help="levels charged per set still held when the deal ends")
    ap.add_argument("--race-coef", type=float, default=0.0, help="weight of the auxiliary loss on the others' fewest-sets counts")
    ap.add_argument("--p-partner", type=float, default=0.0, help="share of deals where the learner plays one seat and its partner is the heuristic, a scripted style or an older network")
    ap.add_argument("--partner-files", nargs="*", default=[], help="policy files that can be the learner's partner (e.g. a clone made by scripts/clone_player.py)")
    ap.add_argument("--p-partner-file", type=float, default=0.0, help="share of the --p-partner deals whose partner is one of --partner-files")
    ap.add_argument("--shape-team", type=float, default=0.0, help="levels per set of difference in the team's progress (all four hands; potential-based)")
    ap.add_argument("--guesser", default="", help="a hidden-hand guesser file (rl/belief.py) to feed into the policy")
    ap.add_argument("--peek", action="store_true", help="train an oracle actor that also sees a noisy peek at the hidden hands (needs --peek-guesser)")
    ap.add_argument("--peek-guesser", default="", help="guesser file the peek is blended with (runs/belief/b2.pt, or a policy file with a guesser)")
    ap.add_argument("--peek-lams", nargs="*", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0], help="per-deal share of the truth in the peek, drawn uniformly")
    ap.add_argument("--p-truth", type=float, default=0.0, help="share of deals against opponents that see every hand and search (slow)")
    ap.add_argument("--truth-policy", default="", help="policy the all-seeing opponents roll out with")
    ap.add_argument("--truth-samples", type=int, default=4)
    ap.add_argument("--truth-topk", type=int, default=4)
    ap.add_argument("--match-value", default="", help="W table (scripts/estimate_match_value.py): reward = change in the chance of winning the match")
    ap.add_argument("--match-scale", type=float, default=8.0, help="levels of reward for a swing of 1.0 in match-win chance")
    a = ap.parse_args()
    cfg = PPOConfig(match_value=a.match_value, match_scale=a.match_scale, p_truth=a.p_truth, truth_policy=a.truth_policy, truth_samples=a.truth_samples, truth_topk=a.truth_topk, peek=a.peek, peek_guesser=a.peek_guesser, peek_lams=a.peek_lams, guesser=a.guesser, p_partner=a.p_partner, partner_files=a.partner_files, p_partner_file=a.p_partner_file, shape_team=a.shape_team, shape_sets=a.shape_sets, shape_left=a.shape_left, race_coef=a.race_coef, widen_hidden=a.widen_hidden, max_snapshots=a.max_snapshots, style_coef=a.style_coef, shape_first=a.shape_first, shape_bomb=a.shape_bomb, p_style=a.p_style, styles=a.styles, p_runout=a.p_runout, p_endgame=a.p_endgame, match_bonus=a.match_bonus, league=a.league, p_heuristic=a.p_heuristic, p_dmc=a.p_dmc, p_snapshot=a.p_snapshot, workers=a.workers, lr=a.lr, entropy=a.entropy, device=a.device, seed=a.seed, version=a.version,
                    steps_per_update=a.steps_per_update, tables_per_worker=a.tables, epochs=a.epochs,
                    queue_per_worker=a.queue)
    train(cfg, a.bc_deals, a.ppo_deals, a.out, resume=a.resume, init=a.init)
