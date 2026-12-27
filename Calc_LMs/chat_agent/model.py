"""Chat-Agent model (numpy inference implementation).

Architecture (see README_chat_agent.md):
- hidden 192, MQA with 6 query heads / 1 KV head, head_dim 32
- 2 prelude blocks (run once) -> recurrent loop (Core A / Core B chosen by a
  router, max 8-16 loops, early exit) with per-loop LoRA rank-4 deltas
  -> 2 coda blocks (run once)
- ternary (1.58-bit) weights {-1, 0, +1} with absmean scaling (BitNet b1.58)
- decoupled vocabularies: 32k input embedding (offloaded, see
  embedding_store.py), ~1.500-token LM head (identity id mapping)
- weights are fully decoupled from PyTorch: pure numpy, int8 ternary codes

This implementation processes one token at a time (like a real calculator
would), with incremental KV caches. KV-Freeze: the core caches compute K/V
once per token (first loop visit) and reuse them in later loops; tokens that
never visit a core get "ghost" K/V filled from their exit-time hidden state so
caches stay dense.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# Router choices
CHOICE_CORE_A = 0
CHOICE_CORE_B = 1
CHOICE_EXIT = 2


@dataclass
class ModelConfig:
    vocab_size: int = 8192           # shared input/output vocabulary
    output_vocab_size: int = 8192    # LM head vocab (stays in RAM)
    hidden_size: int = 256
    num_heads: int = 8               # query heads
    num_kv_heads: int = 1            # MQA: shared KV head
    head_dim: int = 32               # 256 / 8
    ffn_size: int = 1024             # 4x hidden
    num_prelude: int = 2
    num_coda: int = 2
    max_loops: int = 12
    router_hidden: int = 32
    lora_rank: int = 4
    lora_scale: float = 1.0
    max_seq_len: int = 512


def gelu(x: np.ndarray) -> np.ndarray:
    # Match torch.nn.GELU's default erf variant. The tanh approximation can
    # change activation rounding in the next quantized projection.
    scaled = x * np.float32(1.0 / math.sqrt(2.0))
    erf = np.fromiter(map(math.erf, scaled.flat), dtype=np.float32, count=x.size)
    return 0.5 * x * (1.0 + erf.reshape(x.shape))


def quant_act(x: np.ndarray) -> np.ndarray:
    """int8-Aktivierungsquantisierung (per-Token-Absmax), identisch zu
    torch_model._ActQuant -> Torch/NumPy-Paritaet bleibt erhalten."""
    s = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-8) / 127.0
    return np.round(x / s).clip(-127, 127) * s


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class TernaryLinear:
    """BitNet b1.58 linear: int8 codes {-1,0,+1} * absmean scale."""

    def __init__(self, name: str, in_features: int, out_features: int):
        self.name = name
        self.in_features = in_features
        self.out_features = out_features
        self.codes: Optional[np.ndarray] = None   # (out, in) int8
        self.alpha: float = 1.0
        self._w: Optional[np.ndarray] = None      # dequantized cache

    def init_random(self, rng: np.random.Generator, std: float = 0.02) -> None:
        w = rng.normal(0.0, std, size=(self.out_features, self.in_features))
        w = w.astype(np.float32)
        self.alpha = max(float(np.mean(np.abs(w))), 1e-8)
        self.codes = np.clip(np.round(w / self.alpha), -1, 1).astype(np.int8)
        self._refresh()

    def _refresh(self) -> None:
        self._w = self.codes.astype(np.float32) * self.alpha

    @property
    def macs(self) -> int:
        return self.in_features * self.out_features

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, int]:
        # x: (..., in) -> (..., out)
        y = quant_act(x) @ self._w.T
        return y, self.macs * (int(np.prod(x.shape[:-1])) if x.ndim > 1 else 1)

    def state_items(self):
        return {f"{self.name}.codes": self.codes, f"{self.name}.alpha": self.alpha}

    def load_state(self, d: Dict[str, np.ndarray]) -> None:
        self.codes = d[f"{self.name}.codes"].astype(np.int8)
        self.alpha = np.asarray(d[f"{self.name}.alpha"], dtype=np.float32)
        self._refresh()


class RMSNorm:
    def __init__(self, dim: int, eps: float = 1e-6):
        self.dim = dim
        self.eps = eps
        self.weight = np.ones(dim, dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)
        return x / rms * self.weight


class KVCache:
    """Incremental K/V cache for one (layer [x loop]) over the sequence."""

    def __init__(self, kv_dim: int):
        self.kv_dim = kv_dim
        self.k = np.zeros((0, kv_dim), dtype=np.float32)
        self.v = np.zeros((0, kv_dim), dtype=np.float32)

    def append(self, k: np.ndarray, v: np.ndarray) -> None:
        self.k = np.vstack([self.k, k[None, :]])
        self.v = np.vstack([self.v, v[None, :]])

    @property
    def size(self) -> int:
        return self.k.shape[0]


class MQAAttention:
    """Multi-Query Attention: 6 query heads share 1 KV head (ratio 6:1)."""

    def __init__(self, name: str, cfg: ModelConfig, rng: np.random.Generator):
        self.cfg = cfg
        hd, nq = cfg.head_dim, cfg.num_heads
        self.q = TernaryLinear(f"{name}.q", cfg.hidden_size, nq * hd)
        self.k = TernaryLinear(f"{name}.k", cfg.hidden_size, cfg.num_kv_heads * hd)
        self.v = TernaryLinear(f"{name}.v", cfg.hidden_size, cfg.num_kv_heads * hd)
        self.o = TernaryLinear(f"{name}.o", nq * hd, cfg.hidden_size)
        self.q.init_random(rng)
        self.k.init_random(rng)
        self.v.init_random(rng)
        self.o.init_random(rng)
        self._scale = np.float32(1.0 / math.sqrt(hd))

    def compute_kv(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        k, _ = self.k.forward(x)
        v, _ = self.v.forward(x)
        return k, v

    def forward(self, x: np.ndarray, cache: KVCache,
                kv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                q_bias: Optional[np.ndarray] = None,
                append: bool = True) -> Tuple[np.ndarray, int]:
        """Single-token attention over the cache. Returns (out, macs)."""
        macs = 0
        q, m = self.q.forward(x)
        macs += m
        if q_bias is not None:
            q = q + q_bias
        q = q.reshape(self.cfg.num_heads, self.cfg.head_dim)
        if kv is None:
            kv = self.compute_kv(x)
            macs += self.k.macs + self.v.macs
        if append:
            cache.append(*kv)
        # scores (n_heads, T); causal, da Cache nur Positionen <= aktuell enthaelt
        scores = (q @ cache.k.T) * self._scale
        probs = softmax(scores, axis=-1)
        ctx = (probs @ cache.v).reshape(-1)          # (n_heads*head_dim,)
        out, m = self.o.forward(ctx)
        macs += m + 2 * self.cfg.num_heads * self.cfg.head_dim * cache.size
        return out, macs

    def state_items(self):
        d = {}
        for lin in (self.q, self.k, self.v, self.o):
            d.update(lin.state_items())
        return d

    def load_state(self, d: Dict[str, np.ndarray]) -> None:
        for lin in (self.q, self.k, self.v, self.o):
            lin.load_state(d)


class TransformerBlock:
    """Pre-norm block: RMSNorm -> MQA -> residual, RMSNorm -> FFN -> residual."""

    def __init__(self, name: str, cfg: ModelConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.norm1 = RMSNorm(cfg.hidden_size)
        self.attn = MQAAttention(f"{name}.attn", cfg, rng)
        self.norm2 = RMSNorm(cfg.hidden_size)
        self.ffn_up = TernaryLinear(f"{name}.ffn_up", cfg.hidden_size, cfg.ffn_size)
        self.ffn_up.init_random(rng)
        self.ffn_down = TernaryLinear(f"{name}.ffn_down", cfg.ffn_size, cfg.hidden_size)
        self.ffn_down.init_random(rng)

    def _ffn(self, x: np.ndarray) -> Tuple[np.ndarray, int]:
        h, m = self.ffn_up.forward(self.norm2.forward(x))
        y, m2 = self.ffn_down.forward(gelu(h))
        return y, m + m2

    def forward(self, x: np.ndarray, cache: KVCache, append: bool = True
                ) -> Tuple[np.ndarray, int]:
        macs = 0
        a, m = self.attn.forward(self.norm1.forward(x), cache, append=append)
        macs += m
        x = x + a
        f, m = self._ffn(x)
        macs += m
        return x + f, macs

    def state_items(self):
        d = self.attn.state_items()
        d.update(self.ffn_up.state_items())
        d.update(self.ffn_down.state_items())
        return d

    def load_state(self, d: Dict[str, np.ndarray]) -> None:
        self.attn.load_state(d)
        self.ffn_up.load_state(d)
        self.ffn_down.load_state(d)


class CoreBlock(TransformerBlock):
    """Recurrent core (Core A / Core B): shared block + per-loop LoRA deltas
    (rank 4) applied to the q projection and the FFN down projection. LoRA
    deltas stay in fp32 (ternary rounding wuerde sie ausloeschen, s. README)."""

    def __init__(self, name: str, cfg: ModelConfig, rng: np.random.Generator):
        super().__init__(name, cfg, rng)
        self.loras: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        r = cfg.lora_rank
        for _ in range(cfg.max_loops):
            a_q = rng.normal(0, 0.01, (r, cfg.hidden_size)).astype(np.float32)
            b_q = rng.normal(0, 0.01, (cfg.num_heads * cfg.head_dim, r)).astype(np.float32)
            a_d = rng.normal(0, 0.01, (r, cfg.ffn_size)).astype(np.float32)
            b_d = rng.normal(0, 0.01, (cfg.hidden_size, r)).astype(np.float32)
            self.loras.append((a_q, b_q, a_d, b_d))

    def forward(self, x: np.ndarray, cache: KVCache, loop_idx: int,
                kv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                append: bool = True) -> Tuple[np.ndarray, int]:
        cfg = self.cfg
        macs = 0
        a_q, b_q, a_d, b_d = self.loras[loop_idx]
        # attention with LoRA-adjusted query
        xn = self.norm1.forward(x)
        q_lora = (xn @ a_q.T) @ b_q.T * cfg.lora_scale
        macs += 2 * cfg.lora_rank * cfg.hidden_size
        a, m = self.attn.forward(xn, cache, kv=kv, q_bias=q_lora, append=append)
        macs += m
        x = x + a
        # FFN with LoRA-adjusted down projection
        h, m = self.ffn_up.forward(self.norm2.forward(x))
        macs += m
        h = gelu(h)
        d_lora = (h @ a_d.T) @ b_d.T * cfg.lora_scale
        macs += cfg.lora_rank * cfg.ffn_size + cfg.hidden_size * cfg.lora_rank
        y, m = self.ffn_down.forward(h)
        macs += m
        return x + y + d_lora, macs


class Router:
    """MLP (hidden -> 32 -> 3): Core A / Core B / Early Exit.
    Bleibt in fp32 (winzig, braucht Praezision fuer stabiles Routing)."""

    def __init__(self, cfg: ModelConfig, rng: np.random.Generator):
        self.w1 = rng.normal(0, 0.02, (cfg.router_hidden, cfg.hidden_size)).astype(np.float32)
        self.b1 = np.zeros(cfg.router_hidden, dtype=np.float32)
        self.w2 = rng.normal(0, 0.02, (3, cfg.router_hidden)).astype(np.float32)
        self.b2 = np.zeros(3, dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = gelu(self.w1 @ x + self.b1)
        return self.w2 @ h + self.b2

    @property
    def macs(self) -> int:
        return self.w1.size + self.w2.size


class ChatAgentModel:
    """Full chat agent: Prelude -> recurrent loop (Router/Core A/Core B) -> Coda.

    Works position-by-position (like a real calculator) with incremental KV
    caches. `step()` processes one token and returns the final hidden state;
    `head()` maps it to output-vocab logits.
    """

    def __init__(self, cfg: ModelConfig, embedding, kv_freeze: bool = True,
                 seed: int = 42):
        self.cfg = cfg
        self.embedding = embedding
        self.kv_freeze = kv_freeze
        rng = np.random.default_rng(seed)
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        self.prelude = [TransformerBlock(f"prelude.{i}", cfg, rng)
                        for i in range(cfg.num_prelude)]
        self.cores = [CoreBlock("core_a", cfg, rng), CoreBlock("core_b", cfg, rng)]
        self.coda = [TransformerBlock(f"coda.{i}", cfg, rng)
                     for i in range(cfg.num_coda)]
        self.router = Router(cfg, rng)
        self.norm_out = RMSNorm(cfg.hidden_size)
        self.lm_head = TernaryLinear("lm_head", cfg.hidden_size, cfg.output_vocab_size)
        self.lm_head.init_random(rng)
        self._kv_dim = kv_dim
        self.sample_rng = np.random.default_rng(seed + 1)
        self.reset_caches()

    # -- caches ---------------------------------------------------------------
    def reset_caches(self) -> None:
        self.prelude_caches = [KVCache(self._kv_dim) for _ in self.prelude]
        self.coda_caches = [KVCache(self._kv_dim) for _ in self.coda]
        self.core_caches: Dict[tuple, KVCache] = {}

    def _core_cache(self, core_idx: int, loop_idx: int) -> KVCache:
        key = (core_idx,) if self.kv_freeze else (core_idx, loop_idx)
        if key not in self.core_caches:
            self.core_caches[key] = KVCache(self._kv_dim)
        return self.core_caches[key]

    def cache_full(self) -> bool:
        return any(c.size >= self.cfg.max_seq_len for c in self.prelude_caches)

    # -- RAM-Streaming-Kosten (Roofline, fuer den Taschenrechner-Simulator) -----
    @property
    def block_packed_bytes(self) -> int:
        """Gepackte ternare Gewichte eines Blocks (5 Trits/Byte), pro Pass aus RAM."""
        blk = self.prelude[0]
        n = sum(lin.codes.size for lin in (blk.attn.q, blk.attn.k, blk.attn.v,
                                           blk.attn.o, blk.ffn_up, blk.ffn_down))
        return n // 5

    @property
    def lora_pass_bytes(self) -> int:
        a_q, b_q, a_d, b_d = self.cores[0].loras[0]
        return (a_q.size + b_q.size + a_d.size + b_d.size) * 2   # fp16

    @property
    def router_bytes(self) -> int:
        r = self.router
        return (r.w1.size + r.w2.size + r.b1.size + r.b2.size) * 2  # fp16

    @property
    def head_ram_bytes(self) -> int:
        return self.lm_head.codes.size // 5

    def _kv_read_bytes(self, cache: KVCache) -> int:
        # fp16 K+V, 1 KV-Head (MQA) fuer alle Query-Heads
        return cache.size * self._kv_dim * 4

    def _linear_packed_bytes(self, *linears: TernaryLinear) -> int:
        return sum(lin.codes.size for lin in linears) // 5

    # -- forward ---------------------------------------------------------------
    def step(self, token_id: int) -> Tuple[np.ndarray, Dict]:
        """Process one token through the whole model. Returns (hidden, info)."""
        cfg = self.cfg
        macs = 0
        ram = 0
        x = self.embedding.lookup(token_id)     # offloaded fetch (host: memmap)
        for blk, cache in zip(self.prelude, self.prelude_caches):
            x, m = blk.forward(x, cache)
            macs += m
            ram += self.block_packed_bytes + self._kv_read_bytes(cache)
        choices: List[int] = []
        exited = False
        for loop in range(cfg.max_loops):
            # KV v2: normalized prelude state for frozen caches; normalized
            # start-of-loop state otherwise, including tokens already exited.
            if loop == 0 or not self.kv_freeze:
                for ci, core in enumerate(self.cores):
                    kv = core.attn.compute_kv(core.norm1.forward(x))
                    self._core_cache(ci, loop).append(*kv)
                    macs += core.attn.k.macs + core.attn.v.macs
                    ram += self._linear_packed_bytes(core.attn.k, core.attn.v)
            if exited:
                continue
            r_logits = self.router.forward(x)
            macs += self.router.macs
            ram += self.router_bytes
            choice = int(np.argmax(r_logits))
            if choice == CHOICE_EXIT:
                exited = True
                if self.kv_freeze:
                    break
                continue
            choices.append(choice)
            core = self.cores[choice]
            cache = self._core_cache(choice, loop)
            kv = (cache.k[-1], cache.v[-1])
            x, m = core.forward(x, cache, loop_idx=loop, kv=kv, append=False)
            macs += m
            ram += (self.block_packed_bytes + self.lora_pass_bytes
                    + self._kv_read_bytes(cache))
        for blk, cache in zip(self.coda, self.coda_caches):
            x, m = blk.forward(x, cache)
            macs += m
            ram += self.block_packed_bytes + self._kv_read_bytes(cache)
        info = {
            "loops": len(choices),
            "core_a": choices.count(CHOICE_CORE_A),
            "core_b": choices.count(CHOICE_CORE_B),
            "macs": macs,
            "ram_bytes": ram,
        }
        return x, info

    def head(self, x: np.ndarray) -> np.ndarray:
        logits, _ = self.lm_head.forward(self.norm_out.forward(x))
        return logits

    def sample(self, logits: np.ndarray, temperature: float = 1.0,
               top_k: int = 40) -> int:
        if temperature <= 0:
            return int(np.argmax(logits))
        scaled = logits / max(temperature, 1e-6)
        if top_k and top_k < len(scaled):
            kth = np.sort(scaled)[-top_k]
            scaled = np.where(scaled < kth, -np.inf, scaled)
        probs = softmax(scaled)
        return int(self.sample_rng.choice(len(probs), p=probs))

    # -- memory report ---------------------------------------------------------
    def ram_report(self) -> Tuple[float, str]:
        cfg = self.cfg
        ternary_params = 0
        n_linears = 0
        blocks = [*self.prelude, *self.cores, *self.coda]
        for blk in blocks:
            for lin in (blk.attn.q, blk.attn.k, blk.attn.v, blk.attn.o,
                        blk.ffn_up, blk.ffn_down):
                ternary_params += lin.codes.size
                n_linears += 1
        ternary_params += self.lm_head.codes.size
        n_linears += 1
        fp_params = (self.router.w1.size + self.router.w2.size +
                     self.router.b1.size + self.router.b2.size)
        for core in self.cores:
            for a_q, b_q, a_d, b_d in core.loras:
                fp_params += a_q.size + b_q.size + a_d.size + b_d.size
        n_norms = 2 * (cfg.num_prelude + cfg.num_coda + 2)
        fp_params += n_norms * cfg.hidden_size + n_linears  # norms + alpha scales
        n_caches = cfg.num_prelude + cfg.num_coda + \
            (2 if self.kv_freeze else 2 * cfg.max_loops)
        kv_bytes = n_caches * cfg.max_seq_len * self._kv_dim * 2 * 2   # fp16 K+V
        ternary_bytes = (ternary_params + 4) // 5                      # 5 Trits/Byte
        fp_bytes = fp_params * 2                                        # fp16
        act_bytes = 16 * cfg.hidden_size * 4 + cfg.output_vocab_size * 4
        total = ternary_bytes + fp_bytes + kv_bytes + act_bytes
        emb_disk = self.embedding.file_size_bytes
        report = (f"ternär {ternary_bytes/1024:.0f} KB + fp16 {fp_bytes/1024:.0f} KB + "
                  f"KV-Cache {kv_bytes/1024:.0f} KB + Akt. {act_bytes/1024:.0f} KB "
                  f"= {total/1e6:.2f} MB | Embedding ausgelagert: "
                  f"{emb_disk/1e6:.2f} MB auf Disk")
        return total / 1e6, report

    # -- state ---------------------------------------------------------------
    def state_dict(self) -> Dict[str, np.ndarray]:
        d: Dict[str, np.ndarray] = {}
        for blk in [*self.prelude, *self.cores, *self.coda]:
            d.update(blk.state_items())
        d.update(self.lm_head.state_items())
        # Norm-Gewichte (trainiert, muessen mitexportiert werden)
        for i, blk in enumerate(self.prelude):
            d[f"prelude.{i}.norm1.weight"] = blk.norm1.weight
            d[f"prelude.{i}.norm2.weight"] = blk.norm2.weight
        for name, core in zip(("core_a", "core_b"), self.cores):
            d[f"{name}.norm1.weight"] = core.norm1.weight
            d[f"{name}.norm2.weight"] = core.norm2.weight
        for i, blk in enumerate(self.coda):
            d[f"coda.{i}.norm1.weight"] = blk.norm1.weight
            d[f"coda.{i}.norm2.weight"] = blk.norm2.weight
        d["norm_out.weight"] = self.norm_out.weight
        for ci, core in enumerate(self.cores):
            for i, (a_q, b_q, a_d, b_d) in enumerate(core.loras):
                d[f"core.{ci}.lora.{i}.a_q"] = a_q
                d[f"core.{ci}.lora.{i}.b_q"] = b_q
                d[f"core.{ci}.lora.{i}.a_d"] = a_d
                d[f"core.{ci}.lora.{i}.b_d"] = b_d
        d["router.w1"], d["router.b1"] = self.router.w1, self.router.b1
        d["router.w2"], d["router.b2"] = self.router.w2, self.router.b2
        return d

    def load_state_dict(self, d: Dict[str, np.ndarray]) -> None:
        for blk in [*self.prelude, *self.cores, *self.coda]:
            blk.load_state(d)
        self.lm_head.load_state(d)
        # Norm-Gewichte
        for i, blk in enumerate(self.prelude):
            blk.norm1.weight = d[f"prelude.{i}.norm1.weight"].astype(np.float32)
            blk.norm2.weight = d[f"prelude.{i}.norm2.weight"].astype(np.float32)
        for name, core in zip(("core_a", "core_b"), self.cores):
            core.norm1.weight = d[f"{name}.norm1.weight"].astype(np.float32)
            core.norm2.weight = d[f"{name}.norm2.weight"].astype(np.float32)
        for i, blk in enumerate(self.coda):
            blk.norm1.weight = d[f"coda.{i}.norm1.weight"].astype(np.float32)
            blk.norm2.weight = d[f"coda.{i}.norm2.weight"].astype(np.float32)
        self.norm_out.weight = d["norm_out.weight"].astype(np.float32)
        for ci, core in enumerate(self.cores):
            for i in range(self.cfg.max_loops):
                core.loras[i] = (
                    d[f"core.{ci}.lora.{i}.a_q"].astype(np.float32),
                    d[f"core.{ci}.lora.{i}.b_q"].astype(np.float32),
                    d[f"core.{ci}.lora.{i}.a_d"].astype(np.float32),
                    d[f"core.{ci}.lora.{i}.b_d"].astype(np.float32),
                )
        self.router.w1 = d["router.w1"].astype(np.float32)
        self.router.b1 = d["router.b1"].astype(np.float32)
        self.router.w2 = d["router.w2"].astype(np.float32)
        self.router.b2 = d["router.b2"].astype(np.float32)
