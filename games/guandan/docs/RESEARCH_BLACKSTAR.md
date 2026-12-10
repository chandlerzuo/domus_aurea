# Research log: beating Blackstar

Living document. Update the tables and the log as results come in; every claim carries its number and the script that produced it.
Units are **levels per deal** (± standard error) for the stated team unless noted.

## 1. Goal and the measuring stick

Blackstar is the one regular human on the server (577 of 615 recorded deals; 2 other people play a handful). They always sit with
an AI partner against two AIs (`ppo+`, a random one of four strategies per seat).
"Defeating" them means the AI side beats their team on average. Where we stand (`scripts/human_vs_ai.py`, `scripts/profile_player.py`):

| Slice | Deals | Blackstar's team | wins |
|---|---|---|---|
| all | 574 | +0.18 ± 0.10 | 55.9% |
| before the current AIs (before tracking) | 140 | +0.28 ± 0.19 | 58% |
| latest AIs (`13b51bd9`, shipped v5) | 346 | +0.03 ± 0.13 | 53% |
| new since 2026-11-19 (id > 243) | 343 | +0.06 ± 0.14 | 53.6% |

The AI variants (v5, round2, team1, guess1) are indistinguishable live (+/-0.13 per ~200 seat-deals). **Live games cannot resolve
a 0.1-level change** (they need ~1,500 deals), so every candidate is judged in simulation against stand-ins for Blackstar
(section 4) and live data is used only as a final sanity check.

## 2. What we already know about training (summary of the repo's history)

| Topic | Finding |
|---|---|
| Algorithm | DMC from scratch lost to the heuristic for 10^4s of deals; imitation of the heuristic (83% agreement, -1.26 vs it) then PPO with an oracle critic (sees all hands) and a belief head won. Keep `--queue 1` (staler data hurt). |
| Features | Largest single gain was v2 (hand left after each move, 16 moves of history): +0.50 -> +1.36 vs the heuristic. v3 hand decomposition ("fewest sets"), v4 opponent behaviour counters, v5 control features followed. |
| Shaping | Potential-based `--shape-sets` (denser signal, same optimum), `--shape-left`, race head; `--shape-team` for teamwork. Shaped rewards made varied self-play opponents (racer / bomb saver / spender). |
| Opponents | League of snapshots + heuristic + DMC (+ frozen older models). Scripted style opponents leave little to exploit: a specialist gains only +0.09..+0.19 over the general model against its style. |
| Search (`ppo+`) | PIMC with 32 sampled worlds, top 4: +0.9 on weak policies, +0.3 on the v2 policy; endgame search (<= 28 cards left) +0.1..0.2; belief-weighted worlds +0.1 (1.4 sigma); exact endgame solving no better than rollouts. Distilling search into the policy: no gain (needs millions of labels). |
| Hidden-hand guesser | A dedicated 3x1536 guesser (`rl/belief.py`) as policy input (`guess1`) is no different live from the others. |
| Teamwork | Training with non-copy partners (`team1`) helped as a partner by +0.07..+0.10 in `evaluate_partner.py`. |
| Humans | 140 earlier recorded deals: the AIs' hindsight regret was *not* higher than the person's; the AI team lost by a tempo (more leftover low singles, fewer bombs held). Saved-runout pattern (bomb, full house, high single) cannot be stopped once formed; only prevented earlier. |
| **Oracle opponents (this project, 2026-11-29)** | A policy that also sees a noisy view of the hidden hands (`--peek`, `λ`-blend of truth and the guesser) does **not** learn to use it: PPO 1M deals gave +0.20 ± 0.10 at λ=1 vs +0.11 at λ=0; distillation from a truth-seeing search teacher (535k labels) ignored the peek (held-out loss identical for λ=0 and 1) and overfit. The teacher itself (search on the real deal) is strong (+2.2, 90% wins vs the plain policy) but ~85 ms/decision. `--p-truth` trains against it for a share of deals. |

Take-aways for design: (1) anything that needs millions of labelled decisions is out of budget; (2) gains came from inputs/features
and from the opponent/partner mix, not from distillation; (3) per-change effects are 0.05-0.2 levels, so evaluation must use
thousands of duplicate deals.

## 3. Blackstar's style (`scripts/profile_player.py`, `scripts/analyse_human_edge.py`)

Same deals, Blackstar's seat vs the three AI seats (574 deals; numbers in `runs/eval/profile_blackstar_*.txt`):

| | Blackstar | AI seats |
|---|---|---|
| finishing places 1/2/3/4 | 30/22/21/26% | 23/26/26/25% |
| team wins | 55.9% | 48.0% |
| bombs per deal | 1.73 | 1.60 |
| bombs played while an opponent still holds > 12 cards | 27% | 43% |
| bomb as a lead | 6.5% | 3.8% |
| mean lead size (cards) | 3.09 | 2.81 |
| leads that are singles / straights | 31% / 11% | 37% / 7% |
| deal ends on a single | 24% | 31% |
| a bomb among his last 3 plays | 64% | 56% |
| passes (all decisions) | 43.1% | 41.5% |
| start-of-deal fewest sets (luck check) | 7.46 | 7.36 |

Higher variance: he goes out first more often (30%) *and* last more often than the AIs' middle-heavy spread; he saves bombs for later, leads bigger,
rarely finishes on a lone single.

Where he beats the model (hindsight rollouts, model plays all seats; gain = human move minus model move, only where they differ;
3,403 of 11,377 plays, +0.027 ± 0.022 per decision, +0.16 per deal):

* **Leads: +0.254 ± 0.047 per differing lead (865 leads, +0.38 levels per deal in total).** The model leads straights where he leads a single (+0.42), a pair (+0.39) or a full house (+0.68); his leads are better with 2-4 sets in hand (+0.55..+0.60).
* Following an opponent the model is better (-0.068 ± 0.028, -0.25 per deal): he passes where the model plays (-0.08), and he picks a worse bomb vs straight flush (-0.82 on 122).
* "Both bomb but differently": he is worse by -0.48 (193).
* Late: when an opponent has <= 3 cards his deviations gain +0.20 (359).

## 4. Hypotheses

| # | Hypothesis | Test | Status |
|---|---|---|---|
| H1 | His edge is his **lead selection**, not following play. | Hybrid agent: Blackstar-clone leads, the AI follows (and the reverse), duplicate vs the AI. | **inconclusive**: clone leads -0.21 ± 0.04 (greedy) / -0.37 (sampled), clone follows -0.51, whole clone -0.88; leads cost least, but the clone is too weak to carry his lead skill |
| H2 | The AI **bombs too early**; saving bombs (as he does) gains. | Wrapper that suppresses early non-lead bombs (opp min > T), duplicate vs the unmodified AI, T in {8, 12}. | **rejected**: T=12 -0.057 ± 0.036, T=8 -0.258 ± 0.037 (3,982 deals each); the AI's early bombs are right for it |
| H3 | A BC clone of him is a **faithful stand-in** opponent. | Clone team vs the shipped AI, vs his real result. | **rejected**: retrained on 574 deals the clone gets 64.6% held-out top-1 (nll 1.24) and loses to the shipped v5 by -0.88 ± 0.04 (34.5% wins), while he wins +0.03..+0.18 against the live AIs. Imitation compounds small errors (as the heuristic clone did, -1.26) |
| H4 | Training against the stand-in (clone, hybrid-clone, or the clone with search) gives a specialist that beats him. | `--p-partner`/league with the stand-in; evaluate vs stand-in and vs the ordinary field. | blocked: no faithful stand-in (H3) |
| H5 | Luck-adjusted, his skill edge is real but small. | `scripts/replay_luck.py` on all deals (AI plays all four seats on the same hands). | **small, not significant**: 603 deals, actual +0.138 ± 0.097, the shipped search AI gets +0.067 on the same hands, so human - AI = +0.071 ± 0.076 (better in 32%, worse in 32%) |
| H6 | The tribute / return-card choice and opening plays matter. | Count, from the db, how often his team wins when he pays/receives tribute versus the AIs. | open |
| H7 | Search-time exploitation: sample hands for *him* with a model of his passes. | Needs H3 first. | parked |

## 5. Experiment log (newest last)

* 2026-12-05 Profile and hindsight edge computed on 574 deals (`runs/eval/profile_blackstar_all.txt`, `runs/eval/human_edge2.txt`).
* 2026-12-05 `truth1`: round2 trained 150k deals with 10% of deals against all-seeing search opponents (`--p-truth 0.1`). On ordinary opponents: +0.030 ± 0.042 vs round2, +0.099 ± 0.042 vs v5, +2.17 vs heuristic (`runs/eval/truth1_suite.txt`). No gain; the all-seeing opponent is not a useful sparring partner at this budget.
* 2026-12-05 H2 rejected, H3 rejected, H1 inconclusive (table above; files `runs/eval/h*_*.txt`). New agent kinds in `evaluate_suite.py`: `lead:`/`follow:` (hybrids), `bombsaver:`; new search knobs `lw=`/`ltk=` (more worlds / candidates when leading).
* 2026-12-05 Replay of 603 deals with the shipped search AI in all four seats (`runs/eval/replay_luck_all.txt`): human - AI = +0.071 ± 0.076. Blackstar is statistically level with the AI; the live +0.18 is mostly luck of the hands (+0.067).
* 2026-12-05 More search (all `ppo+`, 800 pairs = 1,600 deals each, vs the server's 32 worlds/top 4/endgame 28): 64 worlds, top 5: +0.004 ± 0.059; 96 worlds, top 6 only when LEADING: +0.049 ± 0.058. No gain; the earlier +0.1 for 64 worlds (on the v2 policy) does not carry over to the v5 policy.
* 2026-12-06 The four live variants, each with the server's search, against v5 with the same search (800 duplicate pairs = 1,600 deals each; `runs/eval/var_*.txt`): **team1 +0.160 ± 0.058, guess1 +0.149 ± 0.059, round2 +0.063 ± 0.059** (v5 = 0). team1 and guess1 are about 2.7 sigma better than v5; round2 is not distinguishable. Live results cannot confirm this (±0.13 per variant), so this simulation is the better evidence.

## 6. Where this stands (2026-12-06)

* Blackstar is statistically level with the shipped AI (luck-adjusted +0.071 ± 0.076, 603 deals); live +0.03..+0.06 against the latest AIs.
* No cheap lever helps: bomb timing, more search (also on leads only), all-seeing-search sparring partners, clone-based hybrids, all within noise or worse.
* One real gain is available without training: **serve only team1 and guess1** (`GUANDAN_AI_VARIANTS=team1,guess1`), about +0.15 over v5.
* A faithful stand-in for him does not exist (clone loses to v5 by 0.88), so a specialist trained against him is not possible with the current data.
* Next candidates: another training round from team1/guess1 (partner mix + guesser), judged with 1,600+ duplicate deals against v5 with search; collect more of his deals before trying imitation again.
* 2026-12-06 `combo1` (guess1 + team1's partner mix/shaping, 800k deals, `runs/combo1`), with search, 1,584 deals each: vs team1 +0.017 ± 0.059, vs guess1 +0.001 ± 0.058. **The two gains do not stack**; the recipe has saturated.
* 2026-12-07 Ensembles (`rl/ensemble.py`, spec `a.pt+b.pt`; averages the members' move scores), greedy policies, 1,000 pairs: team1+guess1 vs team1 +0.069 ± 0.052, vs guess1 +0.046 ± 0.052, vs v5 +0.153 ± 0.052; team1+guess1+round2+v5 vs team1 +0.060, vs guess1 +0.054 (all ± 0.052). A consistent small gain (~+0.05) of the ensemble over its best member, about 1 sigma per row.
* 2026-12-07 Weight averaging (`scripts/average_policies.py`), greedy, 1,000 pairs (± 0.052): average of combo1's last 5 snapshots +0.083 / +0.061 vs team1 / guess1; guess1+combo1 weights averaged +0.092 / +0.066; **team1's last 5 snapshots averaged +0.015 / -0.099 (worse)**. Not consistent across runs.
* 2026-12-07 Distilled student of the team1+guess1 ensemble (`scripts/distill_ensemble.py`, student starts at team1, 30M decisions of DAgger-style KL, final KL 0.009; `runs/ens1`), greedy, 2,000 pairs (± 0.037): vs team1 +0.076, vs guess1 +0.006, vs v5 +0.104. Keeps part of the ensemble's gain over team1, none over guess1.
* Note on method: greedy and search results differ (combo1 greedy-soups looked +0.07 over team1/guess1, but combo1 with search was +0.017 / +0.001): search compresses differences between policies. The deployed player uses search, so candidates need search evaluation against the same baseline (team1 + search), which costs 30-60 minutes per 1,600 deals.
* 2026-12-07 With search vs team1 + search (792 pairs = 1,584 deals): distilled ensemble student -0.003 ± 0.059 (no gain survives search); guess1+combo1 weight average +0.098 ± 0.059 (1.7 sigma). Confirmation run with a new seed vs team1 and guess1 started (`runs/eval/s_soup_gc_confirm.txt`).
* 2026-12-07 Confirmation (new seed, with search, 1,584 deals each): guess1+combo1 weight average vs team1 +0.100 ± 0.059 (pooled with the first run +0.099 ± 0.042, 2.4 sigma), vs guess1 +0.021 ± 0.059. The average (`runs/soup/guess1_combo1.pt`, float32, 55 MB; compact it with `scripts/compact_models.py` before shipping) is at least as good as both team1 and guess1 and probably a little better than team1; it is not distinguishable from guess1.
* 2026-12-08 **Value of better inference** (`rl/cheat.py`, `cheat=LAM` in `evaluate_suite.py`): the search deals its sampled hidden hands from `lam` x the TRUE hands + (1 - lam) x the guesser (b2), team1 + search vs plain team1 + search, 660 deals each (± 0.09): lam 0 -0.017, **lam 0.5 +0.247, lam 1 +0.632 (62% wins)**. So perfect hand inference is worth about +0.63 levels with this search and half-quality inference about +0.25: inference is the largest lever found so far (others were <= +0.15).
* 2026-12-09 Where the inference value sits (cheat=1 on one group of hands, 660 deals, ± 0.09): partner's hand only +0.164, opponents' hands only +0.402 (both: +0.632).
* 2026-12-09 **Inference is a dead end as a lever**, although its upper bound is large. (1) Sampling worlds from a pool weighted by the policy's likelihood of the others' last 12 plays (`lp=256,lt=0.3`) played *worse* than plain search: -0.225 ± 0.122 (400 deals); the opponents are search players and a human, not the raw policy. (2) Offline (`scripts/measure_inference.py`, 100 mid-deal positions of recorded deals; share of the real cards found in a sampled hand): uniform 0.369, policy belief head 0.440, dedicated guesser 0.478, guesser + likelihood pool 0.49-0.50. Search gain is roughly 1 level per 1.0 of overlap (lam 0.5 = 0.74 overlap = +0.25), so +0.02 is worth +0.02. (3) Metropolis card-swap chains on the likelihood *lower* the overlap (0.43), even on exact self-play from the same policy (0.456 vs guesser 0.489): without the guesser's prior the chain drifts to degenerate high-likelihood worlds, and the guesser already carries the information the history gives. The earlier belief harness agrees: guesser gain over uniform = +0.001 per decision, oracle +0.17.
* Reminder from `runs/size/log.txt` (earlier experiment, never adopted): widening the hidden layers 512 -> 1024 (function-preserving, `--widen-hidden 1024`) gave +0.136 ± 0.043 over the same training at 512 (greedy, 3,000 deals); all shipped models are still 512. Capacity is the one lever with a clean measured gain.
* 2026-12-09 `wide1`: team1 widened 512 -> 1024 (function-preserving) and trained 700k deals with team1's recipe (`runs/wide1`). Greedy, 1,496 pairs (± 0.043): vs team1 -0.027, vs guess1 -0.116, vs v5 +0.023. **No gain, slightly worse than its own starting point**; the earlier +0.136 for width (`runs/size`) did not reproduce on top of an already-trained, partner-mixed model. Training that continues from a strong model (combo1, wide1) keeps landing at or just below its start: the recipe is saturated at this level.
* 2026-12-09 **Match-level evaluation** (`rl/matchsim.py`, `scripts/evaluate_matches.py`): whole matches from 2/2 to a win at A, greedy policies, seats alternated; 8,000 matches take about 1 minute with 11 procs (± 0.6%), mean 11.4 deals per match (the same as Blackstar's recorded matches, 11.4). A wins: team1 vs v5 51.4%; guess1 vs team1 51.3%; **guess1+combo1 average vs team1 52.7%, vs guess1 52.4%**; combo1 vs team1 52.1%; wide1 vs team1 48.8%; round2 vs v5 53.4% (`runs/eval/matches_matrix.txt`). The average is the best model by match wins as well as by levels. Blackstar's team won 23 of 38 recorded matches (60%, ±8%).
* 2026-12-09 **Match-level reward** (`--match-value runs/matchvalue/soup.npy --match-scale 8`: reward = 8 x the change in the team's chance of winning the match; table from `scripts/estimate_match_value.py`; `runs/match1`, started from the guess1+combo1 average, 600k deals): match wins (8,000 matches, ± 0.6%) vs the average 50.5%, vs team1 53.5% (the average itself: 52.7%), vs guess1 53.1% (the average: 52.4%); levels per deal (greedy, 2,992 deals, ± 0.043) vs the average +0.060, vs team1 +0.081 (average vs team1: +0.09). **A tie within noise**: the objective is not the bottleneck either.

## 7. Summary of the 2026-12 exploration

Nothing beyond the guess1+combo1 weight average (about +0.10 over team1/guess1 with search, +2.5% match wins) improved the players. Tried and measured without gain: oracle/peek policies, truth-search sparring partners, ensemble distillation, wider network, combining team1+guess1 training, match-level reward, bomb timing, extra/leading search, hidden-hand inference (likelihood weighting, MCMC), clone-based hybrids. The measured headroom is in hidden information (perfect inference +0.63 levels), but the guesser already extracts what the history gives (0.48 of real cards found vs 0.37 chance); anything further needs information the player cannot have. Blackstar is level with the AI (luck-adjusted +0.071 ± 0.076).
