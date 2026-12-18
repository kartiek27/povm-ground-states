"""Autoregressive GRU generator for SIC-POVM outcome strings (manuscript Sec. IV A).

p(x) = prod_j p(x_j | x_<j),  with logits computed from GRU hidden states.

Streams
-------
* ``pos_encoding='none'``   : a single GRU stack that sees only the previous outcome.
* ``pos_encoding='parity'`` : the dual-stream model of the paper (Fig. 2).  A second
  GRU stack additionally receives the site parity (-1)^j, and its output is
  added through a learned gate:  h_out = h0 + sigmoid(W h0 + b) * h_pi   (Eqs. 41-44).
* ``pos_encoding='fourier'``: as 'parity' but the second stream receives
  (cos 2 pi m j/L, sin 2 pi m j/L) for m = 1..M.  With M = L/2 this is a complete
  basis of site-dependent functions (equivalent to a one-hot site index), so the
  ordering wave-vector does not need to be known in advance; parity is the
  special case m = L/2.

Depth
-----
``n_layers`` stacked GRU layers per stream.  With ``dilation='exp'``
layer l (l = 1..n_layers) connects site j to site j - 2^(l-1) (dilated RNN,
Refs. [60, 61]); with n_layers ~ log2 L the receptive field covers the chain
with only log L recurrent steps between any two sites.

Sampling and gradients
----------------------
:meth:`sample` draws exact samples by the Gumbel-max trick.  With
``straight_through=True`` it also returns the Gumbel-softmax straight-through
relaxation used for the paper's gradient estimator (forward: hard one-hots;
backward: through softmax((logits + g)/T)).  :meth:`log_prob` evaluates
log p(x) by teacher forcing, as needed by the score-function estimator.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedGRU(nn.Module):
    """Stack of single-layer GRUs; layer l uses the hidden state from d_l sites back."""

    def __init__(self, input_size: int, hidden: int, dilations: list[int]):
        super().__init__()
        self.dilations = list(dilations)
        self.hidden = hidden
        self.layers = nn.ModuleList(
            [nn.GRU(input_size if i == 0 else hidden, hidden, num_layers=1, batch_first=True) for i in range(len(dilations))]
        )

    def forward(self, x: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        """Teacher forcing.  x: (B, L, F), h0: (n_layers, 1|B, H).  Returns (B, L, H).

        A dilation-d layer is d independent GRU chains over the sub-sequences
        j = r, r+d, r+2d, ...; they are run in parallel by folding r into the batch.
        """
        B, L, _ = x.shape
        out = x
        for i, (gru, d) in enumerate(zip(self.layers, self.dilations)):
            Lp = math.ceil(L / d) * d
            inp = F.pad(out, (0, 0, 0, Lp - L)) if Lp != L else out
            Fdim = inp.shape[-1]
            inp = inp.view(B, Lp // d, d, Fdim).permute(0, 2, 1, 3).reshape(B * d, Lp // d, Fdim)
            h = h0[i : i + 1].expand(1, B * d, self.hidden).contiguous()
            y, _ = gru(inp, h)
            out = y.view(B, d, Lp // d, self.hidden).permute(0, 2, 1, 3).reshape(B, Lp, self.hidden)[:, :L]
        return out

    def init_state(self, h0: torch.Tensor, B: int):
        return [[] for _ in self.layers], h0

    def step(self, x_t: torch.Tensor, state, t: int):
        """One autoregressive step at site t.  x_t: (B, 1, F).  Returns (out (B,1,H), state)."""
        hist, h0 = state
        inp = x_t
        B = x_t.shape[0]
        for i, (gru, d) in enumerate(zip(self.layers, self.dilations)):
            h_prev = hist[i][-d] if len(hist[i]) >= d else h0[i : i + 1].expand(1, B, self.hidden).contiguous()
            y, h_new = gru(inp, h_prev)
            hist[i].append(h_new)
            if len(hist[i]) > d:
                hist[i].pop(0)
            inp = y
        return inp, (hist, h0)


class _CudnnStack:
    """Adapter giving nn.GRU (num_layers stacked, no dilation) the DilatedGRU step API."""

    @staticmethod
    def init_state(h0: torch.Tensor, B: int):
        return h0.expand(h0.shape[0], B, h0.shape[2]).contiguous()

    @staticmethod
    def step(gru: nn.GRU, x_t, state, t):
        return gru(x_t, state)


class SICAutoregressiveGenerator(nn.Module):
    """Dual-stream autoregressive GRU over the 4 tetrahedral SIC outcomes.

    Parameter names match the original ``model_SIC_RoPE_distbias_pbc_GRU_dualstream_gated.py``
    so that checkpoints of the paper runs load directly (for ``dilation='none'``).
    """

    K = 4  # outcomes per qubit

    def __init__(self, L: int, d_model: int = 72, n_layers: int = 2, pos_encoding: str = "parity",
                 fourier_modes: int = 0, dilation: str = "none", gate_bias: float = 0.0):
        super().__init__()
        self.L, self.d_model, self.n_layers = L, d_model, n_layers
        self.pos_encoding = pos_encoding
        if pos_encoding == "fourier":
            M = fourier_modes if fourier_modes > 0 else L // 2
            self.fourier_m = list(range(1, M + 1))
            pos_dim = 2 * M
        elif pos_encoding == "parity":
            pos_dim = 1
        else:
            pos_dim = 0
        self.pos_dim = pos_dim
        self.dilation = dilation

        if dilation == "none":
            self.gru_uniform = nn.GRU(self.K, d_model, num_layers=n_layers, batch_first=True)
            self.gru_parity = nn.GRU(self.K + pos_dim, d_model, num_layers=n_layers, batch_first=True)
        elif dilation == "exp":
            dil = [2 ** i for i in range(n_layers)]
            self.gru_uniform = DilatedGRU(self.K, d_model, dil)
            self.gru_parity = DilatedGRU(self.K + pos_dim, d_model, dil)
        else:
            raise ValueError(dilation)

        self.parity_gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, self.K)
        self.bos_logits = nn.Parameter(torch.zeros(self.K))
        self.h0_uniform = nn.Parameter(torch.zeros(n_layers, 1, d_model))
        self.h0_parity = nn.Parameter(torch.zeros(n_layers, 1, d_model))

        for p in self.parameters():
            if p.dim() >= 2:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)
        with torch.no_grad():
            self.bos_logits.zero_()
            self.h0_uniform.zero_()
            self.h0_parity.zero_()
            self.parity_gate.bias.fill_(gate_bias)

    # ------------------------------------------------------------------ pieces
    @property
    def use_second_stream(self) -> bool:
        return self.pos_encoding != "none"

    def site_features(self, start: int, T: int, device, dtype) -> torch.Tensor:
        """(T, pos_dim) features for sites start..start+T-1."""
        j = torch.arange(start, start + T, device=device)
        if self.pos_encoding == "parity":
            return torch.where(j % 2 == 0, 1.0, -1.0).to(dtype).view(T, 1)
        if self.pos_encoding == "fourier":
            m = torch.tensor(self.fourier_m, device=device, dtype=dtype)
            ang = 2.0 * math.pi * j.to(dtype)[:, None] * m[None, :] / self.L
            return torch.cat([torch.cos(ang), torch.sin(ang)], dim=1)
        return torch.empty(T, 0, device=device, dtype=dtype)

    def _combine(self, out_u: torch.Tensor, out_p: Optional[torch.Tensor]) -> torch.Tensor:
        if out_p is None:
            return out_u
        return out_u + torch.sigmoid(self.parity_gate(out_u)) * out_p

    def _bos(self, B: int, device) -> torch.Tensor:
        return F.softmax(self.bos_logits, dim=-1).to(device).view(1, 1, self.K).expand(B, 1, self.K)

    # --------------------------------------------------------- teacher forcing
    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """Logits (B, L, 4) of p(x_j | x_<j) for given outcome strings ``tokens`` (B, L)."""
        B, L = tokens.shape
        dev = tokens.device
        inp = torch.cat([self._bos(B, dev), F.one_hot(tokens[:, :-1].long(), self.K).float()], dim=1)
        if self.dilation == "none":
            out_u, _ = self.gru_uniform(inp, self.h0_uniform.expand(-1, B, -1).contiguous())
        else:
            out_u = self.gru_uniform(inp, self.h0_uniform)
        out_p = None
        if self.use_second_stream:
            feats = self.site_features(0, L, dev, inp.dtype).unsqueeze(0).expand(B, -1, -1)
            inp_p = torch.cat([inp, feats], dim=-1)
            if self.dilation == "none":
                out_p, _ = self.gru_parity(inp_p, self.h0_parity.expand(-1, B, -1).contiguous())
            else:
                out_p = self.gru_parity(inp_p, self.h0_parity)
        return self.out_proj(self._combine(out_u, out_p))

    def log_prob(self, tokens: torch.Tensor) -> torch.Tensor:
        """log p(x) for outcome strings ``tokens`` (B, L).  Returns (B,)."""
        lp = F.log_softmax(self.logits(tokens), dim=-1)
        return lp.gather(-1, tokens.long().unsqueeze(-1)).squeeze(-1).sum(dim=1)

    # ---------------------------------------------------------------- sampling
    def sample(self, B: int, device, *, T: float = 1.0, straight_through: bool = False,
               generator: Optional[torch.Generator] = None):
        """Draw B exact samples.  Returns ``(onehot (B, L, 4), tokens (B, L))``.

        If ``straight_through`` the returned one-hots carry the Gumbel-softmax
        straight-through gradient at temperature T; otherwise they are plain
        (detached) one-hots.  The forward values and the random-number stream
        are identical in both cases, and identical to the original sampler.
        """
        if self.dilation == "none":
            st_u = _CudnnStack.init_state(self.h0_uniform, B).to(device)
            st_p = _CudnnStack.init_state(self.h0_parity, B).to(device)
        else:
            st_u = self.gru_uniform.init_state(self.h0_uniform, B)
            st_p = self.gru_parity.init_state(self.h0_parity, B)

        x_t = self._bos(B, device).contiguous()
        xs, toks = [], []
        for t in range(self.L):
            if self.dilation == "none":
                out_u, st_u = self.gru_uniform(x_t, st_u)
            else:
                out_u, st_u = self.gru_uniform.step(x_t, st_u, t)
            out_p = None
            if self.use_second_stream:
                feat = self.site_features(t, 1, device, x_t.dtype).view(1, 1, -1).expand(B, 1, -1)
                xp = torch.cat([x_t, feat], dim=-1)
                if self.dilation == "none":
                    out_p, st_p = self.gru_parity(xp, st_p)
                else:
                    out_p, st_p = self.gru_parity.step(xp, st_p, t)
            logits = self.out_proj(self._combine(out_u, out_p)[:, 0])

            u = torch.rand(logits.shape, device=logits.device, dtype=logits.dtype, generator=generator).clamp_(1e-6, 1.0 - 1e-6)
            g = -torch.log(-torch.log(u))
            if straight_through:
                soft = torch.softmax((logits + g) / T, dim=-1)
                idx = torch.argmax(soft, dim=-1)
                hard = F.one_hot(idx, self.K).to(soft.dtype)
                x_next = hard.detach() + soft - soft.detach()
            else:
                idx = torch.argmax(logits + g, dim=-1)
                x_next = F.one_hot(idx, self.K).to(logits.dtype).detach()
            xs.append(x_next)
            toks.append(idx)
            x_t = x_next.view(B, 1, self.K)
        return torch.stack(xs, 1), torch.stack(toks, 1)


def build_model(cfg) -> SICAutoregressiveGenerator:
    return SICAutoregressiveGenerator(
        L=cfg.L, d_model=cfg.d_model, n_layers=cfg.n_layers, pos_encoding=cfg.pos_encoding,
        fourier_modes=cfg.fourier_modes, dilation=cfg.dilation, gate_bias=cfg.parity_gate_bias,
    )
