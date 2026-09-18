"""Pretraining des Chat-Agents auf FineWeb-Edu (Kaggle 2xT4 / lokal).

Trainingsplan laut Spezifikation:
1. KURZE fp16-Startphase: 2000-10.000 Steps in voller Praezision (fp16-AMP)
2. Danach SOFORT durchgehend 1.58-bit QAT (set_qat) bis zum Ende

Beispiel Kaggle (2xT4, vorab tokenisiertes 4B-Token-Budget):
  python train.py --tokens 4000000000 --batch-size 32 --seq-len 2048 \
      --packed-glob "/kaggle/input/calclm-tokens/*.bin" \
      --qat-start-step 4000 --save-every 2000
Fortsetzen nach Session-Abbruch (Replay beginnt exakt am Batch-Grenzwert):
  ... --resume checkpoints/model.pt

Smoke-Test lokal:
  python train.py --max-docs 2000 --steps 30 --batch-size 2 --seq-len 256
"""

from __future__ import annotations

import argparse
import math
import hashlib
import json
from dataclasses import asdict
import shutil
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_v2 import FineWebPacked
from tokenizer import load_output_tokenizer
from torch_model import ChatAgentLM, ModelConfig, TernaryLinear, RMSNorm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(BASE_DIR, "checkpoints")


def parse_args():
    p = argparse.ArgumentParser(description="Chat-Agent Pretraining")
    p.add_argument("--tokenizer", default=os.path.join(DEFAULT_OUT, "tokenizer.json"))
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--config", default="sample-10BT", help="FineWeb-Edu-Config")
    p.add_argument("--steps", type=int, default=None,
                   help="Anzahl Steps; alternativ --tokens als Budget")
    p.add_argument("--tokens", type=int, default=None,
                   help="Token-Budget (trainierte Targets); Stop wenn erreicht")
    p.add_argument("--max-docs", type=int, default=None,
                   help="Nur fuer Smoke-Tests: Stream auf N Dokumente begrenzen")
    p.add_argument("--packed-glob", default=None,
                   help="Glob ueber vorab tokenisierte uint16-Blockdateien "
                        "(statt FineWeb-Streaming; siehe pretokenize_fineweb.py)")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=8, help="Globaler Mikro-Batch (alle GPUs)")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--local-jsonl", default=None)
    p.add_argument("--val-jsonl", default=None, help="Separater held-out JSONL-Split")
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--decay-steps", type=int, default=100000)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--min-lr-frac", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--qat-start-step", type=int, default=4000,
                   help="fp16-Startphase laeuft bis hier, danach 1.58-bit QAT "
                        "(Spezifikation: 2000-10000)")
    p.add_argument("--train-loop-cap", type=int, default=12,
                   help="Loop-Anzahl (cfg.max_loops) fuer Training UND "
                        "Inferenz - Early Exit beendet die Schleife pro Token")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--session-hours", type=float, default=0,
                   help="Save/export and exit cleanly before a hosted session expires")
    p.add_argument("--resume", default=None, help="Pfad zu model.pt zum Fortsetzen")
    p.add_argument("--export-npz", action="store_true",
                   help="Nach dem Training NPZ fuer die numpy-Inferenz exportieren")
    return p.parse_args()


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    # Epoch length is tokenizer-dependent; configure decay explicitly.
    progress = min(max((step - args.warmup) / max(args.decay_steps - args.warmup, 1), 0.0), 1.0)
    return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac)
                      * 0.5 * (1 + math.cos(math.pi * progress)))


def build_optimizer(model, args):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8)


def rng_state():
    return {'torch': torch.get_rng_state(), 'python': random.getstate(),
            'numpy': np.random.get_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    torch.set_rng_state(state['torch'].cpu())
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def save_checkpoint(path, model, opt, scaler, step, tokens_seen, batches_seen, args):
    temporary = path + '.tmp'
    torch.save({'format_version': 2, 'model': model.state_dict(),
                'model_config': asdict(model.cfg), 'opt': opt.state_dict(),
                'scaler': scaler.state_dict(), 'step': step,
                'tokens_seen': tokens_seen, 'batches_seen': batches_seen,
                'qat': model.qat, 'rng': rng_state(), 'args': vars(args)}, temporary)
    os.replace(temporary, path)
    print(f'Checkpoint: {path} (step {step}, {tokens_seen} targets, {batches_seen} batches)')


def export_npz(model: ChatAgentLM, out_dir: str) -> str:
    """Exportiert das trainierte Torch-Modell als NPZ fuer die numpy-Inferenz
    (ternare Codes + Alpha, fp32-Router/LoRA/Normen) und baut die
    ausgelagerte Embedding-Datei aus den gelernten Embeddings."""
    from embedding_store import build_embedding_file

    os.makedirs(out_dir, exist_ok=True)
    out = {'format_version': np.int64(2)}
    for name, mod in model.named_modules():
        if isinstance(mod, TernaryLinear):
            w = mod.weight.detach().float().cpu().numpy()
            rowwise = getattr(mod, 'rowwise', False)
            alpha = (np.maximum(np.abs(w).mean(axis=1, keepdims=True), 1e-6)
                     if rowwise else max(float(np.abs(w).mean()), 1e-8))
            out[f"{name}.codes"] = np.clip(np.round(w / alpha), -1, 1).astype(np.int8)
            out[f"{name}.alpha"] = (alpha.astype(np.float16).astype(np.float32)
                                     if rowwise else np.float32(alpha))
        elif isinstance(mod, RMSNorm):
            out[f"{name}.weight"] = mod.weight.detach().float().cpu().numpy()
    sd = model.state_dict()
    out["router.w1"] = sd["router.net.0.weight"].cpu().numpy()
    out["router.b1"] = sd["router.net.0.bias"].cpu().numpy()
    out["router.w2"] = sd["router.net.2.weight"].cpu().numpy()
    out["router.b2"] = sd["router.net.2.bias"].cpu().numpy()
    for ci, core in enumerate((model.core_a, model.core_b)):
        for i, lora in enumerate(core.loras):
            for pn in ("a_q", "b_q", "a_d", "b_d"):
                out[f"core.{ci}.lora.{i}.{pn}"] = \
                    getattr(lora, pn).detach().float().cpu().numpy()
    npz_path = os.path.join(out_dir, "chat_agent_state.npz")
    np.savez(npz_path, **out)
    emb_path = os.path.join(out_dir, "embedding_offloaded_ternary.bin")
    build_embedding_file(
        emb_path, vocab_size=model.cfg.vocab_size, dim=model.cfg.hidden_size,
        float_weights=model.embedding.weight.detach().float().cpu().numpy())
    cfg_path = os.path.join(out_dir, 'model_config.json')
    model.cfg.to_json(cfg_path)
    print(f"NPZ exportiert: {npz_path}\nEmbedding-Datei: {emb_path}")
    return npz_path


@torch.no_grad()
def validate(model, args, device):
    state = rng_state()
    was_training = model.training
    model.eval()
    try:
        ds = FineWebPacked(args.tokenizer, seq_len=args.seq_len,
                           local_jsonl=args.val_jsonl, seed=args.seed)
        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size,
                    generator=torch.Generator().manual_seed(args.seed))
        total, count = 0.0, 0
        for i, batch in enumerate(loader):
            if i >= args.eval_batches:
                break
            out = model(batch.to(device), loop_cap=model.cfg.max_loops)
            n = batch.shape[0] * (batch.shape[1] - 1)
            total += float(out['ce']) * n
            count += n
        if not count:
            raise ValueError('Validation split contains no complete block')
        print(f'validation ce {total / count:.4f} | {count} targets')
    finally:
        model.train(was_training)
        restore_rng(state)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    for name in ('batch_size', 'grad_accum', 'seq_len', 'train_loop_cap',
                 'save_every', 'log_every', 'eval_every', 'eval_batches'):
        if getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    if not 1 <= args.train_loop_cap <= 16 or args.seq_len < 2:
        raise ValueError('loop cap must be 1..16 and seq_len >= 2')
    if args.workers < 0 or (args.workers and not args.local_jsonl and not args.packed_glob):
        raise ValueError('Use --workers 0 for FineWeb streaming')
    if args.export_only and not args.resume:
        raise ValueError('--export-only requires --resume')
    canonical_tokenizer = load_output_tokenizer(args.tokenizer)
    args.tokenizer_sha256 = hashlib.sha256(canonical_tokenizer.to_str().encode('utf-8')).hexdigest()
    args.local_sha256 = None
    if args.local_jsonl:
        with open(args.local_jsonl, 'rb') as f:
            args.local_sha256 = hashlib.sha256(f.read()).hexdigest()
    micro_targets = args.batch_size * (args.seq_len - 1)
    if args.tokens is not None and (args.tokens <= 0 or args.tokens % micro_targets):
        raise ValueError('--tokens must be a positive multiple of batch_size*(seq_len-1)')
    if args.steps is not None and args.steps < 1:
        raise ValueError('--steps must be positive')
    if args.packed_glob and args.local_jsonl:
        raise ValueError('Choose packed data OR local JSONL')
    packed = None
    args.packed_sha256 = None
    if args.packed_glob:
        from pretokenize_fineweb import PackedTokenDataset
        packed = PackedTokenDataset(args.packed_glob, args.seq_len, args.tokenizer_sha256)
        args.packed_sha256 = packed.fingerprint
    ck = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume else None
    if ck and ck['model_config'].get('export_version') != 3:
        raise ValueError('Old checkpoint predates shared-head/int8 training; retrain')
    if ck and ck.get('format_version') != 2:
        raise ValueError('Legacy checkpoint has incompatible cache/target semantics; retrain')
    cfg = ModelConfig(**ck['model_config']) if ck else ModelConfig(
        max_seq_len=args.seq_len, max_loops=args.train_loop_cap)
    model = ChatAgentLM(cfg)
    n_device = model.num_parameters(only_on_device=True)
    n_total = model.num_parameters()
    print(f'Model: {n_total / 1e6:.2f}M unique parameters; shared resident '
          f'{cfg.vocab_size}x{cfg.hidden_size} embedding/head, {cfg.max_loops} loops')

    ngpu = torch.cuda.device_count()
    if ngpu > 1 and (args.batch_size < ngpu or args.batch_size % ngpu):
        raise ValueError('Global batch must be divisible by GPU count')
    raw_model = model
    if device == "cuda" and ngpu > 1:
        model = torch.nn.DataParallel(model)
        print(f"DataParallel ueber {ngpu} GPUs")
    model.to(device)

    opt = build_optimizer(raw_model, args)
    scaler = torch.amp.GradScaler(enabled=(device == 'cuda'))
    step, tokens_seen, batches_seen = 0, 0, 0
    if ck:
        raw_model.load_state_dict(ck['model'])
        raw_model.set_qat(ck['qat'])
        if not args.export_only:
            for key in ('batch_size', 'grad_accum', 'seq_len', 'workers', 'seed',
                        'train_loop_cap', 'config', 'max_docs', 'tokenizer_sha256',
                        'local_sha256', 'qat_start_step', 'lr', 'warmup',
                        'decay_steps', 'min_lr_frac', 'max_grad_norm', 'weight_decay',
                        'tokens', 'packed_sha256'):
                if ck['args'].get(key) != vars(args).get(key):
                    raise ValueError(f'Resume configuration changed: {key}')
            opt.load_state_dict(ck['opt'])
            scaler.load_state_dict(ck['scaler'])
        step, tokens_seen, batches_seen = ck['step'], ck['tokens_seen'], ck['batches_seen']
        print(f'Resume step {step}; replay {batches_seen} consumed batches')
    else:
        raw_model.set_qat(args.qat_start_step <= 0)
    load_output_tokenizer(args.tokenizer, cfg.output_vocab_size).save(
        os.path.join(args.out_dir, 'tokenizer.json'))
    if args.export_only:
        export_npz(raw_model, args.out_dir)
        return
    if packed is not None:
        start = batches_seen * args.batch_size
        if start > len(packed):
            raise ValueError('Resume offset exceeds packed dataset')
        ds = torch.utils.data.Subset(packed, range(start, len(packed)))
        print(f'Packed resume: direct sample offset {start}')
    else:
        ds = FineWebPacked(args.tokenizer, seq_len=args.seq_len, config=args.config,
                           max_docs=args.max_docs, seed=args.seed,
                           local_jsonl=args.local_jsonl)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size,
        num_workers=args.workers, drop_last=True, pin_memory=(device == 'cuda'),
        generator=torch.Generator().manual_seed(args.seed))
    iterator = iter(dl)
    for _ in range(0 if packed is not None else batches_seen):
        try:
            next(iterator)
        except StopIteration as exc:
            raise ValueError('Resume stream shorter than checkpoint position') from exc
    if ck:
        restore_rng(ck['rng'])

    raw_model.grad_ckpt = not args.no_grad_ckpt
    print(f'Training: seq_len {args.seq_len}, global batch {args.batch_size}, '
          f'GPUs {max(ngpu, 1)}, QAT ab {args.qat_start_step}, loops {cfg.max_loops}')
    win_tokens, win_ce, win_steps = 0, 0.0, 0
    win_time = time.perf_counter()
    session_start = time.perf_counter()
    while ((args.steps is None or step < args.steps)
           and (args.tokens is None or tokens_seen < args.tokens)):
        if args.session_hours and time.perf_counter() - session_start >= args.session_hours * 3600:
            print('Session time limit reached: saving for continuation.')
            break
        microbatches = []
        remaining = (args.tokens - tokens_seen) // micro_targets if args.tokens else args.grad_accum
        for _ in range(min(args.grad_accum, remaining)):
            try:
                microbatches.append(next(iterator))
            except StopIteration:
                break
        if not microbatches:
            print('Stream-Ende: eine Epoche beendet (unvollstaendiger Rest verworfen).')
            break
        if step >= args.qat_start_step:
            raw_model.set_qat(True)
        lr = lr_at(step, args)
        for group in opt.param_groups:
            group['lr'] = lr
        opt.zero_grad(set_to_none=True)
        ce_value = 0.0
        for batch in microbatches:
            ids = batch.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=(device == 'cuda')):
                out = model(ids, loop_cap=cfg.max_loops)
                # DataParallel: gleich grosse Chunks (Batch % GPUs == 0, oben
                # geprueft); Rueckgabe sind Skalare je Replikat -> mean.
                loss = out['loss'].mean() / len(microbatches)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss; checkpoint not advanced')
            scaler.scale(loss).backward()
            ce_value += float(out['ce'].mean()) / len(microbatches)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.max_grad_norm,
                                      error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        step += 1
        batches_seen += len(microbatches)
        count = sum(b.shape[0] * (b.shape[1] - 1) for b in microbatches)
        tokens_seen += count
        win_tokens += count
        win_ce += ce_value
        win_steps += 1
        if step % args.log_every == 0:
            now = time.perf_counter()
            print(f'step {step:7d} | ce {win_ce / win_steps:.4f} | lr {lr:.2e} | '
                  f'QAT {raw_model.qat} | {win_tokens / max(now - win_time, 1e-9):.0f} tok/s | '
                  f'{tokens_seen} targets | exit {float(out["exit_frac"].mean()):.3f}')
            win_tokens, win_ce, win_steps, win_time = 0, 0.0, 0, now
        if args.val_jsonl and step % args.eval_every == 0:
            validate(raw_model, args, device)
        if step % args.save_every == 0:
            save_checkpoint(os.path.join(args.out_dir, 'model.pt'), raw_model,
                            opt, scaler, step, tokens_seen, batches_seen, args)
    save_checkpoint(os.path.join(args.out_dir, 'model.pt'), raw_model,
                    opt, scaler, step, tokens_seen, batches_seen, args)
    if args.export_npz:
        export_npz(raw_model, args.out_dir)
    print(f'Fertig: {step} Steps, {tokens_seen} targets, {batches_seen} batches.')


if __name__ == "__main__":
    main()

