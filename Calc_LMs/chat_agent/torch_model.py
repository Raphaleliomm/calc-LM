"""PyTorch training implementation of the chat agent (Kaggle 2xT4 pretraining).

Architecture (README_chat_agent.md, v2 - Budget ohne Embeddings ausgenutzt):
- hidden 256, MQA mit 8 Query-Heads / 1 KV-Head, head_dim 32 (Ratio 8:1)
- 2 Prelude-Bloecke -> rekurrente Schleife: Router waehlt pro Token & Loop
  Core A / Core B / Early Exit (Training: Gumbel-Softmax-STE, Eval: Argmax)
  mit loop-spezifischen LoRA-Deltas (Rank 4, fp32) -> 2 Coda-Bloecke
- LM-Head ueber 8.192 Output-Tokens (decoupled vom 32k-Input-Vokabular,
  dessen Embedding nur zur INFERENZ ausgelagert wird - beim Training liegt
  es fp32 im VRAM)
- Trainingsplan: kurze fp16-Startphase (2000-10.000 Steps), danach direkt
  durchgehend 1.58-bit QAT (set_qat) - kein langer fp32-Schedule
- KV-Freeze auch im Training: Core-K/V werden einmal bei Loop 0 berechnet
  und in allen weiteren Loops wiederverwendet

Alle TernaryLinear-Module heissen genau so wie ihre Pendants in der
numpy-Inferenz (model.py), damit train.py das state_dict 1:1 als NPZ
exportieren kann (Codes + Alpha + fp32-Router/LoRA/Normen).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ---------------------------------------------------------------------------
# BitNet b1.58 ternare Quantisierung (STE) - identisch zu firsttry/model.py
# ---------------------------------------------------------------------------
def ternary_components(weight, *, rowwise=False):
    """Use the same reduction, thresholds and stored scales in QAT and export."""
    if rowwise:
        weight = weight.float()
        raw = weight.abs().mean(-1, keepdim=True).clamp(min=1e-6)
        scale = raw.half().float()
    else:
        raw = scale = weight.abs().mean().clamp(min=1e-8)
    return (weight / raw).round().clamp(-1, 1), scale


class _TernaryQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight):
        codes, scale = ternary_components(weight)
        return codes * scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # straight-through


class _RowQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight):
        codes, scale = ternary_components(weight, rowwise=True)
        return codes * scale

    @staticmethod
    def backward(ctx, grad):
        return grad


@dataclass
class ModelConfig:
    vocab_size: int = 8192           # geteiltes Input/Output-Vokabular
    output_vocab_size: int = 8192    # LM-Head (identisch zum Input)
    hidden_size: int = 256
    num_heads: int = 8               # Query-Heads
    num_kv_heads: int = 1            # MQA
    head_dim: int = 32               # 256 / 8
    ffn_size: int = 1024             # 4x hidden
    num_prelude: int = 2
    num_coda: int = 2
    max_loops: int = 12              # Training UND Inferenz (Early Exit)
    router_hidden: int = 32
    lora_rank: int = 4
    lora_scale: float = 1.0
    max_seq_len: int = 2048
    aux_loss_coef: float = 0.05      # Balancing-Loss (README: 0.01-0.1)
    z_loss_coef: float = 1e-4        # Router-Z-Loss (README)
    kv_freeze: bool = True
    exit_p0: float = 0.05            # small initial exit prior keeps deep loops trained
    exit_gamma: float = 0.85         # Exit-Ziel klingt pro Loop ab (p_k = p0*gamma^k)
    act_bits: int = 8                # Aktivierungs-QAT (int8, per-Token-Absmax)
    export_version: int = 3

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))


class _ActQuant(torch.autograd.Function):
    """Per-Token-Absmax-Aktivierungsquantisierung (int8, STE).

    Spiegelt das Verhalten echter Hardware (int8-MACs); NumPy-Inferenz
    quantisiert identisch (model.py:quant_act) -> Paritaet bleibt erhalten.
    """

    @staticmethod
    def forward(ctx, x):
        xf = x.float()
        s = xf.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        return (torch.round(xf / s).clamp(-127.0, 127.0) * s).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # straight-through


class TernaryLinear(nn.Module):
    """Linear mit ternaren Gewichten im Forward (STE), fp32-Schattengewichten."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, std=0.02)
        self.qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat:
            quantizer = _RowQuant if getattr(self, 'rowwise', False) else _TernaryQuant
            w = quantizer.apply(self.weight)
        else:
            w = self.weight
        if self.qat or getattr(self, 'act_only', False):
            x = _ActQuant.apply(x)   # int8-Aktivierungen wie auf dem Geraet
        return F.linear(x, w)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class MQAAttention(nn.Module):
    """Multi-Query Attention (8 Q / 1 KV) mit SDPA (O(T)-Speicher)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        C, hd, H = cfg.hidden_size, cfg.head_dim, cfg.num_heads
        self.q = TernaryLinear(C, H * hd)
        self.k = TernaryLinear(C, cfg.num_kv_heads * hd)
        self.v = TernaryLinear(C, cfg.num_kv_heads * hd)
        self.o = TernaryLinear(H * hd, C)
        self.H, self.hd = H, hd

    def compute_kv(self, x: torch.Tensor):
        B, T, _ = x.shape
        k = self.k(x).view(B, T, 1, self.hd).transpose(1, 2)   # (B,1,T,hd)
        v = self.v(x).view(B, T, 1, self.hd).transpose(1, 2)
        return k, v

    def forward(self, x: torch.Tensor, kv=None,
                q_extra: Optional[torch.Tensor] = None):
        B, T, _ = x.shape
        q = self.q(x)
        if q_extra is not None:
            q = q + q_extra
        q = q.view(B, T, self.H, self.hd).transpose(1, 2)      # (B,H,T,hd)
        if kv is None:
            kv = self.compute_kv(x)
        k, v = kv
        if k.shape[1] != self.H:                               # GQA-Broadcast
            k = k.expand(B, self.H, T, self.hd)
            v = v.expand(B, self.H, T, self.hd)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, self.H * self.hd)
        return self.o(y), kv


class TransformerBlock(nn.Module):
    """Pre-Norm-Block: RMSNorm -> MQA -> Residual, RMSNorm -> FFN -> Residual."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.hidden_size)
        self.attn = MQAAttention(cfg)
        self.norm2 = RMSNorm(cfg.hidden_size)
        self.ffn_up = TernaryLinear(cfg.hidden_size, cfg.ffn_size)
        self.ffn_down = TernaryLinear(cfg.ffn_size, cfg.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _ = self.attn(self.norm1(x))
        x = x + a
        h = F.gelu(self.ffn_up(self.norm2(x)))
        return x + self.ffn_down(h)


class LoRADelta(nn.Module):
    """Loop-spezifische LoRA-Deltas (Rank 4, fp32 - NICHT ternar, s. README)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        r, C, Ff = cfg.lora_rank, cfg.hidden_size, cfg.ffn_size
        self.a_q = nn.Parameter(torch.randn(r, C) * 0.01)
        self.b_q = nn.Parameter(torch.randn(cfg.num_heads * cfg.head_dim, r) * 0.01)
        self.a_d = nn.Parameter(torch.randn(r, Ff) * 0.01)
        self.b_d = nn.Parameter(torch.randn(C, r) * 0.01)
        self.scale = cfg.lora_scale

    def q_delta(self, xn: torch.Tensor) -> torch.Tensor:
        return (xn @ self.a_q.T) @ self.b_q.T * self.scale

    def down_delta(self, h: torch.Tensor) -> torch.Tensor:
        return (h @ self.a_d.T) @ self.b_d.T * self.scale


class CoreBlock(nn.Module):
    """Rekurrenter Core (A oder B): Block + per-Loop-LoRA auf q und ffn_down."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.hidden_size)
        self.attn = MQAAttention(cfg)
        self.norm2 = RMSNorm(cfg.hidden_size)
        self.ffn_up = TernaryLinear(cfg.hidden_size, cfg.ffn_size)
        self.ffn_down = TernaryLinear(cfg.ffn_size, cfg.hidden_size)
        self.loras = nn.ModuleList([LoRADelta(cfg) for _ in range(cfg.max_loops)])

    def compute_kv(self, x: torch.Tensor):
        return self.attn.compute_kv(self.norm1(x))

    def forward(self, x: torch.Tensor, kv, loop_idx: int) -> torch.Tensor:
        xn = self.norm1(x)
        a, _ = self.attn(xn, kv=kv, q_extra=self.loras[loop_idx].q_delta(xn))
        x = x + a
        h = F.gelu(self.ffn_up(self.norm2(x)))
        return x + self.ffn_down(h) + self.loras[loop_idx].down_delta(h)


class Router(nn.Module):
    """MLP hidden -> 32 -> 3 (Core A / Core B / Exit). fp32, nicht ternar."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.router_hidden),
            nn.GELU(),
            nn.Linear(cfg.router_hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def gumbel_ste(logits: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Harte Auswahl vorwaerts, weiche Gradienten rueckwaerts (Gumbel-STE)."""
    u = torch.rand_like(logits, dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
    g = -torch.log(-torch.log(u))
    soft = F.softmax((logits.float() + g) / tau, dim=-1)
    hard = F.one_hot(soft.argmax(dim=-1), logits.shape[-1]).to(logits.dtype)
    return hard + soft - soft.detach()


class ChatAgentLM(nn.Module):
    """Komplettes Sprachmodell mit Loss im Forward (DataParallel-tauglich).

    forward(input_ids) -> dict mit 'loss' (skalar, CE + Router-Losses) und
    detached Statistiken. Targets sind die um 1 verschobenen Input-Ids
    (nächstes-Token-Vorhersage über das 8k-Output-Vokabular).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.lm_head = TernaryLinear(cfg.hidden_size, cfg.output_vocab_size)
        if cfg.vocab_size != cfg.output_vocab_size:
            raise ValueError('Shared vocabulary requires equal input/output sizes')
        self.lm_head.weight = self.embedding.weight
        self.lm_head.rowwise = True
        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.num_prelude)])
        self.core_a = CoreBlock(cfg)
        self.core_b = CoreBlock(cfg)
        self.router = Router(cfg)
        with torch.no_grad():
            self.router.net[2].bias[2] = -3.0
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.num_coda)])
        self.norm_out = RMSNorm(cfg.hidden_size)
        self.grad_ckpt = False
        self.qat = False

    def set_qat(self, flag: bool) -> None:
        """1.58-bit QAT global ein-/ausschalten (fp16-Startphase -> QAT)."""
        self.qat = flag
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                m.qat = flag

    def _run(self, fn, *args):
        if self.grad_ckpt and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, idx: torch.Tensor, loop_cap: Optional[int] = None,
                return_logits: bool = False) -> Dict:
        cfg = self.cfg
        e = _RowQuant.apply(self.embedding.weight) if self.qat else self.embedding.weight
        x = F.embedding(idx, e)
        for blk in self.prelude:
            x = self._run(blk, x)

        aux = x.new_zeros(())
        zloss = x.new_zeros(())
        ka = va = kb = vb = None
        L = cfg.max_loops if loop_cap is None else min(loop_cap, cfg.max_loops)
        n_loops = 0
        n_exit = x.new_zeros(())
        n_tok = float(idx.shape[0] * idx.shape[1])
        active = torch.ones_like(idx, dtype=x.dtype).unsqueeze(-1)

        for loop in range(L):
            r_logits = self.router(x)                      # (B,T,3)
            alive = active.detach().squeeze(-1).float()
            denom = alive.sum().clamp(min=1.0)
            zloss = zloss + (torch.logsumexp(r_logits.float(), dim=-1).pow(2) * alive).sum() / denom
            if self.training:
                choice = gumbel_ste(r_logits)              # (B,T,3)
            else:
                choice = F.one_hot(r_logits.argmax(-1), 3).to(x.dtype)
            # Balancing: A/B-Last gleichmaessig, Exit-Ziel klingt pro Loop ab
            # (p0 * gamma^loop) -> spaete LoRA-Slots bekommen noch Gradienten.
            te = cfg.exit_p0 * (cfg.exit_gamma ** loop)
            target = x.new_tensor([(1.0 - te) / 2.0, (1.0 - te) / 2.0, te])
            probabilities = F.softmax(r_logits.float(), dim=-1)
            mean_choice = (probabilities * alive.unsqueeze(-1)).sum(dim=(0, 1)) / denom
            aux = aux + ((mean_choice - target) ** 2).sum() * (alive.sum() > 0)
            if cfg.kv_freeze:
                if loop == 0:  # K/V einmal berechnen, dann frozen
                    ka, va = self.core_a.compute_kv(x)
                    kb, vb = self.core_b.compute_kv(x)
            else:  # dense per-loop cache includes already exited tokens
                ka, va = self.core_a.compute_kv(x)
                kb, vb = self.core_b.compute_kv(x)
            xa = self._run(self.core_a, x, (ka, va), loop)
            xb = self._run(self.core_b, x, (kb, vb), loop)
            p_a, p_b, p_e = choice[..., 0:1], choice[..., 1:2], choice[..., 2:3]
            x = x + active * (p_a * (xa - x) + p_b * (xb - x))
            n_exit = n_exit + (active * p_e).sum()
            active = active * (1 - p_e)
            n_loops += 1

        for blk in self.coda:
            x = self._run(blk, x)

        x = self.norm_out(x)
        logits = self.lm_head(x)                          # (B,T,out_vocab)

        if return_logits:
            return {'logits': logits}
        targets = idx[:, 1:]
        if torch.any((targets < 0) | (targets >= cfg.output_vocab_size)):
            raise ValueError('Targets outside output vocabulary: use output-compatible tokenizer')
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.output_vocab_size).float(),
                             targets.reshape(-1))
        scale = 1.0 / max(n_loops, 1)
        loss = ce + cfg.aux_loss_coef * aux * scale + cfg.z_loss_coef * zloss * scale

        return {
            "loss": loss,
            "ce": ce.detach(),
            "aux": (aux * scale).detach(),
            "zloss": (zloss * scale).detach(),
            "exit_frac": (n_exit / n_tok).detach(),
            "n_loops": torch.tensor(float(n_loops), device=x.device),
        }

    def num_parameters(self, only_on_device: bool = False) -> int:
        """Parameterzahl; ternare Linears zaehlen 1:1, Embedding optional
        ausgenommen (wird zur Inferenz ausgelagert)."""
        return self.num_parameters() if only_on_device else sum(p.numel() for p in self.parameters())
