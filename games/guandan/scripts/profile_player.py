"""How does a person play, compared with the AIs that sat in the same deals?

  python scripts/profile_player.py --db games.db --player Blackstar [--since-id 243]

Replays every recorded deal (without move suggestions) in which `--player` sat, and for the person's seat and for the AI seats
of the same deals (so the cards are the same on average) measures: finishing places, how often they pass or lead, move sizes,
bombs (how many, when, against how short a hand), covering the partner, passing when a move was available, the opening lead,
and the last plays of a deal (the "runout" pattern: bomb, then full house, then a high single). Differences between the person's
column and the AI column are the style.
"""
import argparse
import collections
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from guandan.combos import Kind  # noqa: E402
from guandan.review import move_from_record, start_deal  # noqa: E402
from guandan.rl.plan import min_sets  # noqa: E402


def stats_for(rec: dict, seat: int) -> dict:
    d = start_deal(rec)
    level = rec["level"]
    s = collections.Counter()
    start_sets = min_sets(rec["hands"][seat], level)
    fin = rec["finished"]
    place = fin.index(seat)
    s["deals"] += 1
    s[f"place{place}"] += 1
    s["start_sets"] += start_sets
    s["team_12"] += int(fin[0] % 2 == seat % 2 and fin[1] % 2 == seat % 2)
    s["team_win"] += int(rec["result"]["win_team"] == seat % 2)
    s["up"] += rec["result"]["up"] * (1 if rec["result"]["win_team"] == seat % 2 else -1)
    mine = []
    for entry in rec["moves"]:
        m = move_from_record(entry)
        if d.to_act != entry[0]:
            raise RuntimeError("replay out of sync")
        obs = d.observation(d.to_act)
        if entry[0] == seat and len(obs["legal"]) > 1:
            opp_min = min(obs["counts"][o] for o in range(4) if o % 2 != seat % 2 and obs["counts"][o] > 0) if any(
                obs["counts"][o] > 0 for o in range(4) if o % 2 != seat % 2) else 0
            s["dec"] += 1
            leading = obs["leading"]
            can_play = any(not x.is_pass for x in obs["legal"])
            s["lead_dec" if leading else "follow_dec"] += 1
            if m.is_pass:
                s["pass"] += 1
                if can_play:
                    s["pass_when_could"] += 1
                    s["could_dec"] += 1
                    if obs["table_seat"] is not None and obs["table_seat"] == (seat + 2) % 4:
                        s["pass_partner"] += 1
                    elif obs["table_seat"] is not None:
                        s["pass_opp"] += 1
                        if any(x.combo.is_bomb for x in obs["legal"] if not x.is_pass):
                            s["pass_opp_bomb_avail"] += 1
            else:
                if not leading:
                    s["could_dec"] += 1
                    if obs["table_seat"] == (seat + 2) % 4:
                        s["cover_partner"] += 1
                    else:
                        s["play_on_opp"] += 1
                if leading:
                    s["lead"] += 1
                    s[f"lead_k{int(m.combo.kind)}"] += 1
                    s["lead_size"] += len(m.cards)
                    s["lead_val"] += m.combo.value
                s["play_size"] += len(m.cards)
                s["plays"] += 1
                if m.combo.is_bomb:
                    s["bombs"] += 1
                    if opp_min > 12:
                        s["bomb_early"] += 1
                    elif opp_min <= 5:
                        s["bomb_late"] += 1
                    s["bomb_opp_min"] += opp_min
                    if obs["table_seat"] == (seat + 2) % 4:
                        s["bomb_on_partner"] += 1
                    if leading:
                        s["bomb_lead"] += 1
            s["opp_min_sum"] += opp_min
            mine.append((m, len(obs["hand"]), obs["leading"]))
        d.play(m)
    s["moves_total"] += len(mine)
    if mine:                                                           # the last three real plays
        last = [x for x in mine if not x[0].is_pass][-3:]
        kinds = [int(x[0].combo.kind) for x in last]
        s["last_is_single"] += int(kinds[-1] == int(Kind.SINGLE))
        s["last_leading"] += int(last[-1][2])
        if len(last) == 3 and any(k in (8, 9, 10) for k in kinds):
            s["ends_with_bomb"] += int(kinds[-1] in (8, 9, 10))
        s["ends_with_bomb_any"] += int(any(k in (8, 9, 10) for k in kinds))
    return dict(s)


def agg(rows):
    t = collections.Counter()
    for r in rows:
        t.update(r)
    return t


def show(name, t):
    n, dec = max(t["deals"], 1), max(t["dec"], 1)
    pct = lambda a, b: 100 * t[a] / max(t[b], 1)
    fin = "/".join(f"{100 * t[f'place{k}'] / n:.0f}" for k in range(4))
    return (f"{name:<10} deals {t['deals']:>5}  places 1-4 {fin:>12}%  team win {100 * t['team_win'] / n:5.1f}%  levels {t['up'] / n:+.2f}  "
            f"start sets {t['start_sets'] / n:4.2f}\n"
            f"           decisions/deal {t['dec'] / n:5.1f}  pass {pct('pass', 'dec'):4.1f}%  lead share {pct('lead_dec', 'dec'):4.1f}%  "
            f"mean play size {t['play_size'] / max(t['plays'], 1):4.2f}  lead size {t['lead_size'] / max(t['lead'], 1):4.2f}  lead value {t['lead_val'] / max(t['lead'], 1):4.1f}\n"
            f"           passes when a move existed {pct('pass_when_could', 'could_dec'):4.1f}% of those  (of which on partner {pct('pass_partner', 'pass_when_could'):4.1f}%, "
            f"on an opponent with a bomb available {pct('pass_opp_bomb_avail', 'pass_opp'):4.1f}% of opp passes)  covers partner {pct('cover_partner', 'could_dec'):4.1f}%\n"
            f"           bombs/deal {t['bombs'] / n:4.2f}  early (opp min>12) {pct('bomb_early', 'bombs'):4.1f}%  late (opp min<=5) {pct('bomb_late', 'bombs'):4.1f}%  "
            f"as lead {pct('bomb_lead', 'bombs'):4.1f}%  on partner {pct('bomb_on_partner', 'bombs'):4.1f}%  mean opp min {t['bomb_opp_min'] / max(t['bombs'], 1):4.1f}\n"
            f"           team 1-2 finish {100 * t['team_12'] / n:4.1f}%  deal ends on a single {100 * t['last_is_single'] / n:4.1f}%  bomb among last 3 plays {100 * t['ends_with_bomb_any'] / n:4.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="games.db")
    ap.add_argument("--player", default="Blackstar")
    ap.add_argument("--since-id", type=int, default=0)
    a = ap.parse_args()
    c = sqlite3.connect(a.db)
    hum, ai = [], []
    for did, rec, assisted in c.execute("select id, record, assisted from deals where id > ?", (a.since_id,)):
        rec = json.loads(rec)
        if a.player not in rec["names"] or json.loads(assisted if isinstance(assisted, str) else "[]"):
            continue
        seat = rec["names"].index(a.player)
        if rec["humans"] != [seat]:
            continue
        hum.append(stats_for(rec, seat))
        for s in range(4):
            if s != seat:
                ai.append(stats_for(rec, s))
    th, ta = agg(hum), agg(ai)
    print(f"{a.player}: {th['deals']} deals (id > {a.since_id}); AI seats of the same deals: {ta['deals']}\n")
    print(show(a.player, th))
    print()
    print(show("AI seats", ta))
    print("\nlead kinds (share of leads):")
    names = {1: "single", 2: "pair", 3: "triple", 4: "full house", 5: "straight", 6: "tube", 7: "plate", 8: "bomb", 9: "str.flush"}
    for k, nm in names.items():
        print(f"  {nm:<11} {100 * th[f'lead_k{k}'] / max(th['lead'], 1):5.1f}%   AI {100 * ta[f'lead_k{k}'] / max(ta['lead'], 1):5.1f}%")


if __name__ == "__main__":
    main()
