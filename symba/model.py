"""Seed model: a set encoder over data points and a transformer decoder.

The encoder is a Transformer without positional encodings, so the order of the
data points does not matter (as in the Set Transformer and NeSymReS). The
decoder writes the equation in the Task 1.1 prefix format. Sampling is
constrained by the grammar: digits only after INT+/INT-, and <eos> exactly
when the prefix tree is complete, so every finished sample parses.
"""

from __future__ import annotations

import torch
from torch import nn

from expressions import ARITY
from synthetic import BOS, EOS, MAX_TOKENS, PAD, TOKEN_ID, VOCAB

N_FEATURES = 30  # 3 features x (9 variables + output)


class SeedModel(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, enc_layers: int = 3,
                 dec_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.point_proj = nn.Sequential(nn.Linear(N_FEATURES, d_model), nn.GELU(),
                                        nn.Linear(d_model, d_model))
        enc = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                         batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False)
        self.tok_emb = nn.Embedding(len(VOCAB), d_model, padding_idx=PAD)
        self.pos_emb = nn.Embedding(MAX_TOKENS + 2, d_model)
        dec = nn.TransformerDecoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                         batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, dec_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, len(VOCAB))

    def encode(self, points: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.point_proj(points))

    def decode(self, memory: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        t = ids.shape[1]
        pos = torch.arange(t, device=ids.device)
        x = self.tok_emb(ids) + self.pos_emb(pos)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=ids.device), 1)
        h = self.decoder(x, memory, tgt_mask=causal, tgt_is_causal=True,
                         tgt_key_padding_mask=ids == PAD)
        return self.head(self.norm(h))

    def forward(self, points: torch.Tensor, ids_in: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(points), ids_in)


# ------------------------------------------------------------ constrained sampling

_DIGIT_IDS = {TOKEN_ID[str(i)] for i in range(10)}
_INT_IDS = {TOKEN_ID["INT+"], TOKEN_ID["INT-"]}
_OP_ARITY = {TOKEN_ID[tok]: a for tok, a in ARITY.items()}
_VAR_IDS = [TOKEN_ID[f"x{i}"] for i in range(1, 10)]


class Grammar:
    """Tracks how many subtrees a partial prefix sequence still needs.

    A number (INT+ followed by digits) counts as one finished leaf as soon as
    its first digit is written; more digits may follow.
    """

    def __init__(self, n_vars: int):
        self.n_vars = n_vars
        self.need = 1
        self.in_int = False
        self.has_digit = False
        self.digits = 0
        self.length = 0

    def allowed(self) -> list[int]:
        if self.in_int and not self.has_digit:
            return sorted(_DIGIT_IDS)
        # Numbers have at most 3 digits (the largest integer in AI Feynman is 20).
        room = MAX_TOKENS - self.length - self.need  # tokens to spare
        more_digits = self.in_int and self.digits < 3 and room >= 1
        out = sorted(_DIGIT_IDS) if more_digits else []
        if self.need == 0:
            return out + [EOS]
        # A unary op costs 1 spare token, a binary op 2, a number 1.
        out += [i for i, a in _OP_ARITY.items() if room >= a]
        out += _VAR_IDS[: self.n_vars] + [TOKEN_ID["pi"]]
        if room >= 1:
            out += sorted(_INT_IDS)
        return out

    def step(self, tok: int) -> None:
        self.length += 1
        if tok in _DIGIT_IDS:
            if not self.has_digit:
                self.need -= 1
            self.has_digit = True
            self.digits += 1
        elif tok in _INT_IDS:
            self.in_int, self.has_digit, self.digits = True, False, 0
        else:
            self.in_int = self.has_digit = False
            if tok in _OP_ARITY:
                self.need += _OP_ARITY[tok] - 1
            elif tok != EOS:
                self.need -= 1


@torch.no_grad()
def sample(model: SeedModel, points: torch.Tensor, n_vars: int, n_samples: int,
           temperature: float = 1.0, greedy: bool = False) -> list[list[str]]:
    """Draw n_samples complete equations for one dataset (points: (n, 30))."""
    device = points.device
    memory = model.encode(points.unsqueeze(0)).expand(n_samples, -1, -1)
    ids = torch.full((n_samples, 1), BOS, dtype=torch.long, device=device)
    states = [Grammar(n_vars) for _ in range(n_samples)]
    done = [False] * n_samples
    for _ in range(MAX_TOKENS + 1):
        logits = model.decode(memory, ids)[:, -1].float().cpu()
        mask = torch.full_like(logits, -float("inf"))
        for i, s in enumerate(states):
            mask[i, [PAD] if done[i] else s.allowed()] = 0.0
        logits = logits + mask
        if greedy:
            nxt = logits.argmax(-1)
        else:
            nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1).squeeze(1)
        for i, tok in enumerate(nxt.tolist()):
            if not done[i]:
                states[i].step(tok)
                done[i] = tok == EOS
        ids = torch.cat([ids, nxt.unsqueeze(1).to(device)], dim=1)
        if all(done):
            break
    out = []
    for row in ids[:, 1:].tolist():
        toks = []
        for t in row:
            if t in (EOS, PAD):
                break
            toks.append(VOCAB[t])
        out.append(toks)
    return out
