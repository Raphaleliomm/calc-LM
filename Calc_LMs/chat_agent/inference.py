"""Inference for the Chat-Agent with offloaded embeddings.

Two speed modes:
  --speed real  ... runs as fast as the host allows, but still reports what
                    the simulated calculator would need
  --speed calc  ... throttles generation to the speed of the selected
                    calculator hardware profile (real sleeps!)

The 32k x 192 embedding matrix is NOT kept in memory: it lives in a packed
ternary file (~1.2 MB) that is memory-mapped and read row-by-row (true
offloading, like flash lookups on a calculator).

Weights: pure numpy, ternary codes {-1,0,+1} (BitNet b1.58 style).
If no checkpoint is given, weights are randomly initialized (--seed) - the
model is then UNTRAINED and outputs nonsense; this exists to validate the
pipeline and measure speed/memory. Load a trained state with --ckpt model.npz.

Examples:
  python Calc_LMs/chat_agent/inference.py "Hallo" --speed real
  python Calc_LMs/chat_agent/inference.py "Hallo" --speed calc --profile hp-prime-g2
  python Calc_LMs/chat_agent/inference.py --profile ti-84-plus-ce --speed calc
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

# UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from embedding_store import OffloadedEmbedding, build_embedding_file
from model import ChatAgentModel, ModelConfig
from tokenizer import BPETokenizer, ChatTokenizer
from calculator_sim import PROFILES, CalculatorSimulator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
EMB_VOCAB, EMB_DIM = 32000, 256
EMB_FILE = os.path.join(CKPT_DIR, f"embedding_{EMB_VOCAB}x{EMB_DIM}_ternary.bin")
TOK_FILE = os.path.join(CKPT_DIR, "tokenizer.json")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat-Agent inference (offloaded embeddings)")
    p.add_argument("prompt", nargs="?", default=None,
                   help="Prompt; ohne Prompt wird der interaktive Modus gestartet")
    p.add_argument("--speed", choices=["real", "calc"], default="real",
                   help="real = volle Host-Geschwindigkeit, calc = simulierte "
                        "Taschenrechner-Geschwindigkeit (mit echtem Throttling)")
    p.add_argument("--profile", default="hp-prime-g2", choices=sorted(PROFILES),
                   help="Hardware-Profil des Taschenrechners (default: hp-prime-g2)")
    p.add_argument("--list-profiles", action="store_true",
                   help="Alle Hardware-Profile anzeigen und beenden")
    p.add_argument("--ckpt", default=None, help="Trainierter Zustand (.npz); "
                   "ohne: zufaellige Gewichte (--seed), NICHT trainiert")
    p.add_argument("--seed", type=int, default=42, help="Seed fuer Zufalls-Gewichte")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--max-loops", type=int, default=None)
    p.add_argument("--no-kv-freeze", action="store_true",
                   help="KV-Cache pro (Core, Loop) statt KV-Freeze (mehr RAM)")
    p.add_argument("--ram-budget-mb", type=float, default=32.0,
                   help="RAM-Zielbudget des Taschenrechners (default: 32)")
    p.add_argument("--efficiency", type=float, default=0.25,
                   help="Realisierte MAC-Effizienz gegenueber dem Peak "
                        "(default 0.25 = natives C; interpretiertes Python: ~0.01)")
    # hardware overrides
    p.add_argument("--clock-mhz", type=float, default=None)
    p.add_argument("--macs-per-cycle", type=float, default=None)
    p.add_argument("--ram-mb", type=float, default=None)
    p.add_argument("--ram-bandwidth-mbps", type=float, default=None)
    p.add_argument("--read-mbps", type=float, default=None)
    p.add_argument("--fetch-latency-ms", type=float, default=None)
    p.add_argument("--verbose", action="store_true", help="Per-Token-Statistiken")
    return p.parse_args()


def resolve_profile(args) -> CalculatorSimulator:
    profile = PROFILES[args.profile]
    if any(v is not None for v in (args.clock_mhz, args.macs_per_cycle,
                                   args.ram_mb, args.ram_bandwidth_mbps,
                                   args.read_mbps, args.fetch_latency_ms)):
        from dataclasses import replace
        profile = replace(
            profile,
            clock_mhz=args.clock_mhz if args.clock_mhz is not None else profile.clock_mhz,
            macs_per_cycle=(args.macs_per_cycle if args.macs_per_cycle is not None
                            else profile.macs_per_cycle),
            ram_mb=args.ram_mb if args.ram_mb is not None else profile.ram_mb,
            ram_bandwidth_mbps=(args.ram_bandwidth_mbps if args.ram_bandwidth_mbps is not None
                                else profile.ram_bandwidth_mbps),
            storage_read_mbps=(args.read_mbps if args.read_mbps is not None
                               else profile.storage_read_mbps),
            fetch_latency_ms=(args.fetch_latency_ms if args.fetch_latency_ms is not None
                              else profile.fetch_latency_ms),
        )
    return CalculatorSimulator(profile, ram_budget_mb=args.ram_budget_mb,
                               enabled=(args.speed == "calc"),
                               efficiency=args.efficiency)


def load_model_and_embedding(args) -> tuple:
    """Model + offloaded embedding. Embedding-Datei wird bei Bedarf erzeugt."""
    import json
    from dataclasses import fields
    os.makedirs(CKPT_DIR, exist_ok=True)
    if args.ckpt:
        folder = os.path.dirname(os.path.abspath(args.ckpt))
        with open(os.path.join(folder, 'model_config.json'), encoding='utf-8') as f:
            metadata = json.load(f)
        if (metadata.get('act_bits') != 8 or metadata.get('vocab_size') != 8192
                or metadata.get('export_version') != 3):
            raise ValueError('Incompatible export: requires shared 8k/int8 v3 export')
        allowed = {field.name for field in fields(ModelConfig)}
        cfg = ModelConfig(**{k: v for k, v in metadata.items() if k in allowed})
        if args.max_loops is not None and args.max_loops != cfg.max_loops:
            raise ValueError('Checkpoint loop count must match training; omit --max-loops')
        if args.no_kv_freeze and metadata.get('kv_freeze', True):
            raise ValueError('Cannot change checkpoint KV semantics at inference')
        frozen = metadata.get('kv_freeze', True)
        emb_path = os.path.join(folder, 'embedding_offloaded_ternary.bin')
        args.tokenizer_path = os.path.join(folder, 'tokenizer.json')
        if not os.path.isfile(args.tokenizer_path):
            raise FileNotFoundError(args.tokenizer_path)
    else:
        cfg = ModelConfig(max_loops=args.max_loops or 8)
        frozen = not args.no_kv_freeze
        emb_path = EMB_FILE
        args.tokenizer_path = TOK_FILE
        if not os.path.exists(emb_path):
            build_embedding_file(emb_path, vocab_size=cfg.vocab_size,
                                 dim=cfg.hidden_size, seed=args.seed)
    emb = OffloadedEmbedding(emb_path)
    if (emb.vocab_size, emb.dim) != (cfg.vocab_size, cfg.hidden_size):
        raise ValueError('Embedding dimensions do not match checkpoint')
    model = ChatAgentModel(cfg, emb, kv_freeze=frozen, seed=args.seed)
    if args.ckpt:
        with np.load(args.ckpt, allow_pickle=False) as state:
            if int(state.get('format_version', 0)) != 2:
                raise ValueError('Legacy export: incompatible cache semantics; retrain/export v2')
            model.load_state_dict({k: state[k] for k in state.files})
        from resident_embedding import ResidentEmbedding
        emb.close()
        emb = ResidentEmbedding(model.lm_head._w)
        model.embedding = emb
        print(f"Checkpoint geladen: {args.ckpt} (shared resident embedding/head)")
    else:
        print('HINWEIS: Zufallsgewichte, nicht trainiert.')
    return model, emb


def chat_once(model: ChatAgentModel, tok: ChatTokenizer, sim: CalculatorSimulator,
              user_text: str, args, verbose: bool) -> str:
    emb = model.embedding
    ids = tok.encode_chat(user_text, model.cfg.max_seq_len)

    # ---- Prefill (Prompt verarbeiten, inkl. Embedding-Fetches von "Disk") ----
    io_ops0, io_bytes0 = emb.lookups, emb.bytes_read
    t0 = time.perf_counter()
    x, _ = None, None
    prefill_macs = 0
    prefill_ram = 0
    for t in ids:
        x, info = model.step(int(t))
        prefill_macs += info["macs"]
        prefill_ram += info["ram_bytes"]
    prefill_real = time.perf_counter() - t0
    prefill_io_ops = emb.lookups - io_ops0
    prefill_io_bytes = emb.bytes_read - io_bytes0
    sim.add_prefill(prefill_macs, prefill_ram, prefill_io_bytes, prefill_io_ops,
                    prefill_real)
    if sim.enabled:  # Prefill ebenfalls auf Taschenrechner-Tempo drosseln
        time.sleep(max(0.0, sim.prefill.sim_seconds - prefill_real))

    # ---- Generierung ----
    logits = model.head(x)
    out_ids = []
    for i in range(args.max_new_tokens):
        next_id = model.sample(logits, args.temperature, args.top_k)
        if tok.is_eos(next_id):
            break
        out_ids.append(next_id)
        if model.cache_full():
            print("  [Kontext voll - Generierung gestoppt]")
            break

        sim.begin_token()
        b0 = emb.bytes_read
        x, info = model.step(next_id)
        token_macs = info["macs"] + model.lm_head.macs
        token_ram = info["ram_bytes"] + model.head_ram_bytes
        # genau 1 Embedding-Fetch von "Disk" pro Token
        sim.add_io(emb.bytes_read - b0, 1)
        sim.add_macs(token_macs)
        sim.add_ram(token_ram)
        sim.add_loops(info["loops"], info["core_a"], info["core_b"])
        logits = model.head(x)
        st = sim.end_token()
        if verbose:
            print(f"  [{i + 1:3d}] loops={info['loops']:2d} "
                  f"A={info['core_a']} B={info['core_b']} | "
                  f"echt {st.real_seconds * 1000:7.1f} ms | "
                  f"sim {st.sim_seconds * 1000:7.1f} ms | "
                  f"{token_macs:>9,} MACs | {token_ram:>7,} B RAM")

    return tok.decode(out_ids)


def main() -> None:
    args = parse_args()
    if args.list_profiles:
        for prof in PROFILES.values():
            print(f"{prof.key:16s} {prof.name:18s} {prof.cpu:26s} "
                  f"RAM {prof.ram_mb:g} MB  ({prof.notes})")
        return

    sim = resolve_profile(args)
    model, emb = load_model_and_embedding(args)
    if os.path.exists(args.tokenizer_path):
        tok = BPETokenizer(args.tokenizer_path, model.cfg.output_vocab_size)
        print(f"Tokenizer: output-kompatibler BPE ({args.tokenizer_path})")
    else:
        tok = ChatTokenizer(vocab_size=model.cfg.vocab_size)
        print("Tokenizer: Demo-Tokenzier (kein tokenizer.json gefunden)")
    ram_mb, ram_report = model.ram_report()
    sim.set_ram_report(ram_mb)

    mode = ("TASCHENRECHNER-SIMULATION (echtes Throttling)" if sim.enabled
            else "ECHTE GESCHWINDIGKEIT (nur Messung, kein Throttling)")
    print("=" * 68)
    print("CHAT-AGENT INFERENCE - BitNet b1.58 / recurrent MoE / offloaded Embedding")
    print("-" * 68)
    print(f"  Modus:        {mode}")
    print(f"  Profil:       {sim.profile.name} ({sim.profile.cpu})")
    print(f"  Embedding:    {model.cfg.vocab_size} x {model.cfg.hidden_size} "
          f"ausgelagert -> {emb.file_size_bytes / 1e6:.2f} MB Datei (memmap), "
          f"{emb.lookups} Lookups bisher")
    print(f"  RAM on device:{ram_mb:.2f} MB ({ram_report})")
    print(f"  Loops:        max {model.cfg.max_loops} | "
          f"KV-Freeze: {'an' if model.kv_freeze else 'aus'}")
    print("=" * 68)

    def run(text: str) -> None:
        print(f"\nUSER: {text}")
        answer = chat_once(model, tok, sim, text, args, args.verbose)
        print(f"AGENT: {answer if answer.strip() else '(leere Ausgabe)'}")
        sim.print_summary(ram_report, len(tok.encode_chat(text, model.cfg.max_seq_len)))

    if args.prompt:
        run(args.prompt)
    else:
        print("\nInteraktiver Modus - 'exit' oder Ctrl+C beendet. "
              "(Pro Eingabe wird der Kontext zurueckgesetzt.)")
        while True:
            try:
                text = input("\n>>> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text or text.lower() in ("exit", "quit"):
                break
            run(text)


if __name__ == "__main__":
    main()
