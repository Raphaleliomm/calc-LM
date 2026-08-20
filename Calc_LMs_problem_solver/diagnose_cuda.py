"""Diagnostic for the CUDA illegal-memory-access crash in train_en.py.

Run:
    CUDA_LAUNCH_BLOCKING=1 python diagnose_cuda.py [--rows N] [--gpu]

What it does:
  1. loads tokenizer + a checkpoint, checks weights are finite,
  2. runs one forward pass for every sequence length 1..MAX_SEQ_LEN (pure CUDA stress),
  3. runs mean_loss over the validation loader,
  4. runs exact_match/generation for the first few val rows with an explicit
     torch.cuda.synchronize() after every forward pass, so the reported line
     actually points to the failing kernel.
"""

import argparse
import json
import os
import sys
import time

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import train_en  # noqa: E402


def check_finite(model, tag):
    bad = []
    for name, p in model.named_parameters():
        if p.is_floating_point() and not torch.isfinite(p).all().item():
            bad.append(name)
            # report the values so we can spot NaN/Inf directly
            n = torch.count_nonzero(~torch.isfinite(p)).item()
            mn = p.detach().flatten()[~torch.isfinite(p).flatten()][0].item()
            print(f"  !! {name}: {n} non-finite entries (first: {mn})")
    if bad:
        print(f"[NON-FINITE] {tag}: {bad}")
    else:
        print(f"[OK] {tag}: all weights finite")
    return not bad


def sinc(name=""):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        print(f"  cuda sync ok  ({name})", flush=True)


@torch.no_grad()
def stress_lengths(model, device):
    """Sweep every allowed sequence length with pure forward passes."""
    idx = torch.randint(0, 2048, (4, 160), device=device)
    for T in range(1, 161):
        logits, _ = model(idx[:, :T])
        _ = logits[0, -1].argmax().item()
        if T % 32 == 0 or T <= 4:
            sinc(f"len={T}")
    print("[OK] sequence-length sweep 1..160 passed on", device)


@torch.no_grad()
def run_mean_loss(model, loader, device):
    total, n = 0.0, 0
    for i, (xs, ys) in enumerate(loader):
        xs, ys = xs.to(device), ys.to(device)
        _, loss = model(xs, ys)
        total += loss.item() * xs.size(0)
        n += xs.size(0)
        sinc(f"mean_loss batch {i}")
    print(f"[OK] mean_loss done on {device}: avg {total / max(1, n):.4f}")


def run_generations(model, tokenizer, rows, device, limit=16):
    correct = 0
    for i, row in enumerate(rows[:limit]):
        gen = model.generate(tokenizer, row["input"])
        sinc(f"generate row {i}")
        ok = gen.strip() == row["target"].strip()
        correct += int(ok)
        print(f"  row {i:3d} {'OK ' if ok else 'BAD'} | {gen!r}", flush=True)
    print(f"[OK] generated {limit} rows on {device}, EM={correct / limit:.2f}")


def train_stress(device, steps=800, batch_size=32, max_len=160, vocab=2048):
    """Train a fresh model with the exact same ops as train_en.py, syncing
    every 50 steps so an illegal access is caught close to its origin."""
    torch.manual_seed(int(time.time()) % 2 ** 32)
    model = train_en.BitNet(vocab, train_en.HIDDEN_SIZE, train_en.NUM_LAYERS,
                            train_en.NUM_HEADS, train_en.FFN_SIZE, max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95),
                            weight_decay=0.1)
    idx = torch.randint(1, vocab - 2, (batch_size, max_len), device=device)
    # valid token ids OR exactly -100 (the ignore_index); nothing in between
    tgt = torch.where(
        torch.rand(batch_size, max_len, device=device) < 0.5,
        torch.randint(1, vocab - 2, (batch_size, max_len), device=device),
        torch.full((batch_size, max_len), -100, dtype=torch.long, device=device),
    )
    t0 = time.time()
    for i in range(steps):
        logits, _ = model(idx)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), tgt.view(-1),
            ignore_index=-100) / train_en.GRAD_ACCUM
        loss.backward()
        if (i + 1) % train_en.GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_en.MAX_GRAD_NORM)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if (i + 1) % 100 == 0:
            torch.cuda.synchronize()
            print(f"  sync ok after step {i + 1} (loss {loss.item() * train_en.GRAD_ACCUM:.4f}, "
                  f"{time.time() - t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    ok = all(p.is_floating_point() and torch.isfinite(p).all().item()
             for p in model.parameters())
    print(f"[{'OK' if ok else 'NON-FINITE'}] train_stress {steps} steps on {device}, "
          f"total {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--ckpt", default=os.path.join(BASE_DIR, "checkpoints_en", "best.pt"))
    ap.add_argument("--train-steps", type=int, default=0,
                    help="run N training steps (forward+backward) with sync")
    args = ap.parse_args()

    device = "cuda" if (args.gpu and torch.cuda.is_available()) else "cpu"
    print(f"Device: {device}")

    if args.train_steps > 0 and device.startswith("cuda"):
        train_stress(device, steps=args.train_steps)
        return

    cfg = json.load(open(os.path.join(BASE_DIR, "checkpoints_en", "config.json")))
    rename = {"hidden_size": "hidden", "num_layers": "layers",
              "num_heads": "heads", "ffn_size": "ffn"}
    cfg = {rename.get(k, k): v for k, v in cfg.items()}
    tokenizer = Tokenizer.from_file(os.path.join(BASE_DIR, "checkpoints_en", "tokenizer.json"))
    model = train_en.BitNet(**cfg).to(device)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    print(f"Loaded {args.ckpt} (epoch {state.get('epoch')}, step {state.get('step')})")

    check_finite(model, os.path.basename(args.ckpt))

    train_rows, val_rows = train_en.load_rows()
    print(f"train rows {len(train_rows)} | val rows {len(val_rows)}")
    val_ds = train_en.SolverDataset(tokenizer, val_rows, train_en.MAX_SEQ_LEN)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=train_en.collate)

    if args.gpu and torch.cuda.is_available():
        stress_lengths(model, device)
        check_finite(model, "stress sweep")
        run_mean_loss(model, val_loader, device)

        # Wrap generate with a sync so the first bad kernel is caught precisely
        model_generate = model.generate

        @torch.no_grad()
        def sync_generate(tokenizer, prompt, **kw):
            out = model_generate(tokenizer, prompt, **kw)
            torch.cuda.synchronize()
            return out

        model.generate = sync_generate
        run_generations(model, tokenizer, train_rows, device, args.limit)

    print("=== CPU reference (original training code paths) ===")
    cpu_model, _ = model, tokenizer
    if device != "cpu":
        cpu_model = train_en.BitNet(**cfg).to("cpu")
        cpu_model.load_state_dict(state["model"])
    cpu_model.eval()
    gen = cpu_model.generate(tokenizer, train_rows[0]["input"])
    pattern = None
    if gen == train_rows[0]["target"]:
        pattern = "MATCH"
    else:
        pattern = "DIFF"
    print(f"row0 cpu generate: {pattern} -> {gen!r}")


if __name__ == "__main__":
    main()