"""Policy over legal moves (with a belief head) and an oracle critic, for imitation + PPO.

Actor: embeds the state once, scores each legal move with f(state, move), and
takes a softmax over the legal set, so the action space can be any size. A
belief head predicts the three hidden hands from the state embedding; it is
trained as an auxiliary loss (the simulator knows the true hands) to shape the
representation.

Critic: sees the state *and* the three hidden hands (perfect-information
training, imperfect-information execution, as in PerfectDou). Only the actor
is needed to play, so the trained agent never uses information a real player
would not have.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .compact import state_of

from ..agents import Agent
from .features import ACTION_DIM, CARD_DIM, STATE_DIM, action_dim, card_vec, encode_actions, encode_state, state_dim

ORACLE_DIM = 3 * CARD_DIM
PEEK_DIM = ORACLE_DIM + 1   # an oracle actor's extra input: its noisy view of the other three hands + how reliable the view is
N_STYLES = 24   # opponent identities the style head can name: 0 self, 1 heuristic, 2 dmc, 3-11 scripted styles, 12 runout, 13+ league members
DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "runs" / "ppo" / "model.pt"


def encode_oracle(hands: list[list[int]], seat: int) -> np.ndarray:
    """Hidden hands of the next, partner and previous player (relative to `seat`)."""
    x = np.zeros(ORACLE_DIM, np.uint8)
    for k in range(3):
        card_vec(hands[(seat + 1 + k) % 4], x[k * CARD_DIM:(k + 1) * CARD_DIM])
    return x


class GuessLinear(nn.Linear):
    """The first layer of the state network. With a `guesser` (a frozen rl.belief.BeliefNet that reads the same features) it also
    receives the guesser's probabilities for the other three players' hands: the policy chooses its move *with* its best guess of
    who holds what in view, partner included."""

    def __init__(self, in_features: int, out_features: int, guesser=None, peek_dim: int = 0):
        super().__init__(in_features + (ORACLE_DIM if guesser is not None else 0) + peek_dim, out_features)
        self.guesser = guesser
        self.peek_dim = peek_dim
        if guesser is not None:
            for p in guesser.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.peek_dim:                               # the last `peek_dim` columns are a quantized peek at the hidden hands (0..255)
            x = torch.cat([x[..., :-self.peek_dim], x[..., -self.peek_dim:] / 255.0], -1)
        if self.guesser is not None:
            with torch.no_grad():
                g = torch.sigmoid(self.guesser.eval()(x))
            x = torch.cat([x, g], -1)
        return super().forward(x)


class Actor(nn.Module):
    def __init__(self, hidden: int = 512, version: int = 1, guesser=None, peek: bool = False):
        super().__init__()
        self.hidden, self.version = hidden, version
        self.peek_dim = PEEK_DIM if peek else 0
        assert not (peek and guesser is not None), "an oracle actor does not also take a guesser"
        assert guesser is None or guesser.version == version, "the guesser must read the same features as the policy"
        self.state = nn.Sequential(GuessLinear(state_dim(version), hidden, guesser, self.peek_dim), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.action = nn.Sequential(nn.Linear(action_dim(version), 256), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(hidden + 256, 256), nn.ReLU(), nn.Linear(256, 1))
        self.belief = nn.Linear(hidden, ORACLE_DIM)
        self.style = nn.Linear(hidden, N_STYLES)    # who is on the other team? (auxiliary: shapes the state embedding)
        self.race = nn.Linear(hidden, 3)            # the others' fewest sets to go, /10 (auxiliary: how far ahead or behind am I?)

    def _score(self, hp: torch.Tensor, ea: torch.Tensor) -> torch.Tensor:
        """score([h, e]) with the first layer split: W [h, e] + b = W_h h + (W_e e + b). `hp` is the
        state half W_h h (computed once per state), `ea` the embedded moves (one row per move)."""
        l1, l2 = self.score[0], self.score[2]
        z = torch.relu(hp + nn.functional.linear(ea, l1.weight[:, self.hidden:], l1.bias))
        return l2(z).squeeze(-1)

    def logits(self, hs: torch.Tensor, a: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        """hs (B, H) state embeddings, a (M, A) flat legal moves, seg (M,) owning state -> (M,) logits."""
        hp = nn.functional.linear(hs, self.score[0].weight[:, :self.hidden])
        return self._score(hp[seg], self.action(a))

    def move_logits(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """One state (S,) against its n legal moves (n, A)."""
        hp = nn.functional.linear(self.state(s[None]), self.score[0].weight[:, :self.hidden])
        return self._score(hp, self.action(a))


class Critic(nn.Module):
    def __init__(self, hidden: int = 512, version: int = 1):
        super().__init__()
        self.version = version
        self.sdim = state_dim(version)
        self.net = nn.Sequential(nn.Linear(state_dim(version) + ORACLE_DIM, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, s: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s[..., :self.sdim], o], -1)).squeeze(-1)   # an oracle actor's state has peek columns after the state


def widen_policy(actor: Actor, critic: Critic, version: int) -> tuple[Actor, Critic]:
    """The same networks with version-`version` inputs. The new input columns start at zero weight,
    so the widened policy plays exactly like the original until training uses them."""
    if version == actor.version:
        return actor, critic
    assert version > actor.version, "can only widen to a newer feature version"
    na, nc = Actor(actor.hidden, version), Critic(actor.hidden, version)
    old, new = actor.state_dict(), na.state_dict()
    for k, v in old.items():
        if v.shape == new[k].shape:
            new[k] = v.clone()
    for k, dim in (("state.0.weight", state_dim(actor.version)), ("action.0.weight", action_dim(actor.version))):
        new[k] = torch.zeros_like(new[k])
        new[k][:, :dim] = old[k]
    na.load_state_dict(new)
    old, new = critic.state_dict(), nc.state_dict()
    for k, v in old.items():
        if v.shape == new[k].shape:
            new[k] = v.clone()
    w = torch.zeros_like(new["net.0.weight"])  # inputs are [state | oracle]
    old_s = state_dim(actor.version)
    extra = state_dim(version) - old_s
    w[:, :old_s] = old["net.0.weight"][:, :old_s]
    w[:, old_s + extra:] = old["net.0.weight"][:, old_s:]
    new["net.0.weight"] = w
    nc.load_state_dict(new)
    return na.eval() if not actor.training else na, nc.eval() if not critic.training else nc


def widen_hidden(actor: Actor, critic: Critic, hidden: int) -> tuple[Actor, Critic]:
    """The same networks with `hidden` units per layer instead of actor.hidden. The new units start with zero outgoing
    weights, so the widened networks give exactly the same outputs until training uses them (Net2Net-style)."""
    h0 = actor.hidden
    assert hidden > h0, "can only widen"
    na, nc = Actor(hidden, actor.version), Critic(hidden, actor.version)
    with torch.no_grad():
        def rows(new: nn.Linear, old: nn.Linear, cols=None):          # new rows keep their fresh init
            new.weight[:old.out_features, :old.in_features if cols is None else cols] = old.weight[:, :old.in_features if cols is None else cols]
            new.bias[:old.out_features] = old.bias

        a_o, a_n = actor, na
        rows(a_n.state[0], a_o.state[0])
        a_n.state[2].weight[:, h0:] = 0                                # old units ignore the new ones
        rows(a_n.state[2], a_o.state[2], h0)
        a_n.action.load_state_dict(a_o.action.state_dict())
        l_o, l_n = a_o.score[0], a_n.score[0]
        l_n.weight.zero_()
        l_n.weight[:, :h0] = l_o.weight[:, :h0]
        l_n.weight[:, hidden:] = l_o.weight[:, h0:]
        l_n.bias.copy_(l_o.bias)
        a_n.score[2].load_state_dict(a_o.score[2].state_dict())
        for name in ("belief", "style", "race"):
            n, o = getattr(a_n, name), getattr(a_o, name)
            n.weight.zero_()
            n.weight[:, :h0] = o.weight
            n.bias.copy_(o.bias)
        c_o, c_n = critic.net, nc.net
        rows(c_n[0], c_o[0])
        c_n[2].weight[:, h0:] = 0
        rows(c_n[2], c_o[2], h0)
        c_n[4].weight.zero_()
        c_n[4].weight[:, :h0] = c_o[4].weight
        c_n[4].bias.copy_(c_o[4].bias)
        c_n[6].load_state_dict(c_o[6].state_dict())
    return na.eval() if not actor.training else na, nc.eval() if not critic.training else nc


def add_guesser(actor: Actor, critic: Critic, guesser) -> tuple[Actor, Critic]:
    """The same policy with a frozen hidden-hand guesser feeding its first layer. The new inputs start at zero weight, so the
    policy plays exactly as before until training learns to use the guesses."""
    assert actor.state[0].guesser is None
    na = Actor(actor.hidden, actor.version, guesser)
    sd = actor.state_dict()
    new = na.state_dict()
    for k, v in sd.items():
        if k == "state.0.weight":
            w = torch.zeros_like(new[k])
            w[:, :v.shape[1]] = v
            new[k] = w
        else:
            new[k] = v.clone()
    na.load_state_dict(new)
    return na.eval() if not actor.training else na, critic


def add_peek(actor: Actor, critic: Critic) -> tuple[Actor, Critic]:
    """The same policy as an oracle actor: its first layer also reads PEEK_DIM columns (see `make_peek`), starting at zero weight,
    so it plays exactly as before until training learns to use them."""
    assert actor.state[0].guesser is None and not actor.peek_dim
    na = Actor(actor.hidden, actor.version, None, peek=True)
    sd, new = actor.state_dict(), na.state_dict()
    for k, v in sd.items():
        if k == "state.0.weight":
            w = torch.zeros_like(new[k])
            w[:, :v.shape[1]] = v
            new[k] = w
        else:
            new[k] = v.clone()
    na.load_state_dict(new)
    return na.eval() if not actor.training else na, critic


def load_guesser(path: str | Path):
    """A frozen hidden-hand guesser from a rl/belief.py file, or the one inside a policy file that has one."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "actor" in ck:
        g = load_policy(path).state[0].guesser
        assert g is not None, f"{path} has no guesser"
        return g.eval()
    from .belief import load_belief
    return load_belief(path)


def make_peek(S: np.ndarray, O: np.ndarray, lam: np.ndarray, guesser) -> np.ndarray:
    """(B, PEEK_DIM) uint8 peek for each state S (B, state): lam * the true hidden hands O (B, 324) + (1 - lam) * the guesser's
    probabilities, scaled to 0..255, then lam itself. lam 0 is a fair guess, 1 sees every card."""
    with torch.no_grad():
        g = torch.sigmoid(guesser.eval()(torch.from_numpy(S).float())).numpy()
    lam = lam.astype(np.float32)[:, None]
    p = lam * O.astype(np.float32) + (1 - lam) * g
    return np.concatenate([np.rint(p * 255), np.rint(lam * 255)], 1).astype(np.uint8)


def padded_log_probs(logits: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor, batch: int, width: int):
    """Flat per-move logits -> (batch, width) log-probabilities; padding gets probability 0."""
    pad = logits.new_full((batch, width), -1e9)
    pad[seg, pos] = logits
    return torch.log_softmax(pad, -1)


def save_policy(actor: Actor, critic: Critic, path: str | Path, **extra) -> None:
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    cpu = lambda m: {k: v.detach().cpu() for k, v in m.state_dict().items()}
    g = actor.state[0].guesser
    cfg = {} if g is None else {"guesser": {"hidden": g.hidden, "version": g.version, "layers": g.layers}}   # the guesser's weights are in "actor"
    if actor.peek_dim:
        cfg["peek"] = True
    torch.save({"hidden": actor.hidden, "version": actor.version, "actor": cpu(actor), "critic": cpu(critic), **cfg, **extra}, tmp)
    os.replace(tmp, path)  # actors may be reading the file


def load_policy(path: str | Path, device: str = "cpu", critic: bool = False):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    version = ckpt.get("version", 1)
    guesser = None
    if "guesser" in ckpt:
        from .belief import BeliefNet
        guesser = BeliefNet(ckpt["guesser"]["hidden"], ckpt["guesser"]["version"], ckpt["guesser"]["layers"])
    actor = Actor(ckpt["hidden"], version, guesser, peek=bool(ckpt.get("peek")))
    res = actor.load_state_dict(state_of(ckpt, "actor"), strict=False)
    assert not [k for k in res.missing_keys if not k.startswith(("style.", "race."))] and not res.unexpected_keys, res   # older files have no style head
    actor = actor.to(device).eval()
    if not critic:
        return actor
    if "critic" not in ckpt:
        raise ValueError(f"{path} is a compact file without the critic; training needs the original float32 checkpoint")
    c = Critic(ckpt["hidden"], version)
    c.load_state_dict(state_of(ckpt, "critic"))
    return actor, c.to(device).eval()


def policy_step(actor: Actor, s: np.ndarray, a: np.ndarray, rng: np.random.Generator,
                greedy: bool = False) -> tuple[int, float, np.ndarray]:
    """Pick a move index; returns (index, log-prob, probabilities)."""
    with torch.no_grad():
        lg = actor.move_logits(torch.from_numpy(s).float(), torch.from_numpy(a).float())
        p = torch.softmax(lg, -1).numpy().astype(float)
    p /= p.sum()
    i = int(p.argmax()) if greedy else int(rng.choice(len(p), p=p))
    return i, float(np.log(p[i] + 1e-12)), p


class PolicyAgent(Agent):
    name = "ppo"

    def __init__(self, actor: Actor | None = None, seed: int | None = None, greedy: bool = True,
                 path: str | Path = DEFAULT_POLICY):
        super().__init__(seed)
        self.actor = actor if actor is not None else load_policy(path)
        self.greedy = greedy

    def act(self, obs: dict) -> int:
        legal = obs["legal"]
        if len(legal) == 1:
            return 0
        v = self.actor.version
        i, _, p = policy_step(self.actor, encode_state(obs, v), encode_actions(obs, v), self.rng, self.greedy)
        top = np.argsort(-p)[:3]
        self.info = {"policy": {f"{legal[j].combo} x{len(legal[j].cards)}": round(float(p[j]), 2) for j in top}}
        return i
