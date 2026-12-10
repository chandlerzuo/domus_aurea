"""Average the weights of several policy checkpoints of the same architecture ("model soup" / snapshot averaging).

  python scripts/average_policies.py runs/combo1/snapshots/u00280.pt runs/combo1/snapshots/u00290.pt --out runs/soup/combo1_last.pt

The critic of the first file is kept (the result can be trained further). Files must be float32 checkpoints with a critic.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from guandan.rl.policy import load_policy, save_policy  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    actor, critic = load_policy(a.files[0], critic=True)
    sds = [load_policy(f).state_dict() for f in a.files]
    avg = {k: sum(sd[k].float() for sd in sds) / len(sds) for k in sds[0]}
    actor.load_state_dict(avg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_policy(actor, critic, a.out)
    print(f"averaged {len(a.files)} files -> {a.out}")
