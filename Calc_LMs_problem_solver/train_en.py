"""Train a small language model on the ENGLISH problem-solver dataset.

- Data:        Calc_LMs_problem_solver/Datasets/dataset_en.jsonl
- Split:       90% train / 10% validation
- Training:    a fixed number of full epochs over the training split
- Outputs:     train loss, val loss, train exact-match %, val exact-match %

The model is a small BitNet b1.58 (ternary-weight) transformer, trained
from scratch with a BPE tokenizer built on the English data only. It maps a
word problem (input) to a compact equation/term (target). Exact-match means
the greedily generated output string equals the target string exactly.
"""

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from torch.utils.data import DataLoader, Dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Datasets", "dataset_en.jsonl")
MODEL_DIR = os.path.join(BASE_DIR, "checkpoints_en")

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
SEED = 42
VOCAB_SIZE = 2048
HIDDEN_SIZE = 256
NUM_LAYERS = 6
NUM_HEADS = 4
FFN_SIZE = 512
MAX_SEQ_LEN = 160
BATCH_SIZE = 32             # erhöht (vorher 16)
GRAD_ACCUM = 4              # effective batch = 32 * 4 = 128
LEARNING_RATE = 3e-3
MIN_LR = 1e-4
WARMUP_STEPS = 200
MAX_EPOCHS = int(os.environ.get("TRAIN_EPOCHS", "10"))   # Epochen statt fester Schrittzahl
# Konsolen-Nachführung, Evaluierung und Checkpoints passieren NUR einmal pro
# Epoche (am Epochen-Ende im Trainings-Loop) - keine schrittbasierten Ausgaben.
VAL_RATIO = 0.10            # 10 % der Daten als Validation
MAX_GRAD_NORM = 1.0
MAX_NEW_TOKENS = 64
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
random.seed(SEED)
os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# BitNet b1.58 building blocks (ternary weights {-1, 0, +1} * absmean)
# ---------------------------------------------------------------------------
class TernaryQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight):
        alpha = weight.abs().mean().clamp(min=1e-8)
        w_scaled = weight / alpha
        wq = torch.clamp(torch.round(w_scaled), -1, 1)
        return wq * alpha

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class QuantLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        wq = TernaryQuant.apply(self.weight)
        return F.linear(x, wq, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, hidden, heads, max_seq_len, dropout=0.0):
        super().__init__()
        assert hidden % heads == 0
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv = QuantLinear(hidden, 3 * hidden)
        self.out = QuantLinear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(1, 1, max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        att = att.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        y = att @ v
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.drop(self.out(y))


class Block(nn.Module):
    def __init__(self, hidden, heads, ffn, max_seq_len, dropout=0.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden)
        self.attn = CausalSelfAttention(hidden, heads, max_seq_len, dropout)
        self.norm2 = RMSNorm(hidden)
        self.up = QuantLinear(hidden, ffn)
        self.down = QuantLinear(ffn, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.drop(self.down(F.gelu(self.up(self.norm2(x)))))
        return x


class BitNet(nn.Module):
    def __init__(self, vocab_size, hidden, layers, heads, ffn, max_seq_len,
                 pad_id=0, bos_id=1, eos_id=2):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, hidden_size=hidden, num_layers=layers,
                        num_heads=heads, ffn_size=ffn, max_seq_len=max_seq_len,
                        pad_id=pad_id, bos_id=bos_id, eos_id=eos_id)
        self.wte = nn.Embedding(vocab_size, hidden)
        self.wpe = nn.Embedding(max_seq_len, hidden)
        self.blocks = nn.ModuleList(
            [Block(hidden, heads, ffn, max_seq_len) for _ in range(layers)]
        )
        self.ln_f = RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, tokenizer, prompt, max_new_tokens=MAX_NEW_TOKENS):
        """Deterministische Greedy-Generierung (KEIN Sampling, KEINE Temperatur).

        Für jede Aufgabe gibt es genau eine korrekte Lösung. Deshalb wird nie ein
        Zufallstoken gezogen: Es wird immer das wahrscheinlichste Token gewaehlt
        (argmax). Temperatur/Top-k/Top-p/Sampling sind hier bewusst unzulaessig,
        weil jede Abweichung von der exakten Loesung das Ergebnis unbrauchbar macht.
        """
        self.eval()
        device = next(self.parameters()).device
        bos_id = self.cfg["bos_id"]
        eos_id = self.cfg["eos_id"]
        prompt_ids = tokenizer.encode(prompt).ids
        ids = [bos_id] + prompt_ids
        if len(ids) > self.cfg["max_seq_len"]:
            ids = ids[-self.cfg["max_seq_len"]:]
        max_new = min(max_new_tokens, self.cfg["max_seq_len"] - len(ids))
        for _ in range(max(0, max_new)):
            x = torch.tensor(ids[-self.cfg["max_seq_len"]:], dtype=torch.long,
                             device=device).unsqueeze(0)
            logits, _ = self(x)
            next_id = int(logits[0, -1].argmax().item())
            ids.append(next_id)
            if next_id == eos_id:
                break
        gen_ids = ids[1 + len(prompt_ids):]
        self.train()
        return tokenizer.decode(gen_ids)

# ---------------------------------------------------------------------------
# Tokenizer (BPE on the English data only)
# ---------------------------------------------------------------------------
def iter_texts():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield row.get("input", "")
            yield row.get("target", "")


def build_tokenizer():
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL_TOKENS,
                         show_progress=True)
    tokenizer.train_from_iterator(iter_texts(), trainer=trainer)
    tokenizer.decoder = ByteLevelDecoder(add_prefix_space=False)
    return tokenizer


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_rows():
    rows = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    rng = random.Random(SEED)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * VAL_RATIO))
    return rows[n_val:], rows[:n_val]


class SolverDataset(Dataset):
    """Input tokens are masked (-100), target tokens (+ <eos>) are trained on."""

    def __init__(self, tokenizer, rows, max_len):
        self.max_len = max_len
        self.pad_id = tokenizer.token_to_id("<pad>")
        self.bos_id = tokenizer.token_to_id("<bos>")
        self.eos_id = tokenizer.token_to_id("<eos>")
        self.sequences = []
        for row in rows:
            user_ids = tokenizer.encode(row["input"]).ids
            tgt_ids = tokenizer.encode(row["target"]).ids
            ids = [self.bos_id] + user_ids + tgt_ids + [self.eos_id]
            mask = [-100] * (1 + len(user_ids)) + [1] * (len(tgt_ids) + 1)
            for start in range(0, len(ids), max_len):
                in_ids = ids[start:start + max_len]
                tgt = ids[start + 1:start + max_len + 1]
                tgt_mask = mask[start + 1:start + max_len + 1]
                if not tgt:
                    continue
                self.sequences.append((in_ids, tgt, tgt_mask))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        in_ids, tgt_ids, tgt_mask = self.sequences[idx]
        if len(in_ids) < self.max_len:
            in_ids = in_ids + [self.pad_id] * (self.max_len - len(in_ids))
        if len(tgt_ids) < self.max_len:
            tgt_ids = tgt_ids + [-100] * (self.max_len - len(tgt_ids))
            tgt_mask = tgt_mask + [-100] * (self.max_len - len(tgt_mask))
        xs = torch.tensor(in_ids, dtype=torch.long)
        ys = torch.tensor(tgt_ids, dtype=torch.long)
        m = torch.tensor(tgt_mask, dtype=torch.long)
        ys[m != 1] = -100
        return xs, ys


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    ys = torch.stack([b[1] for b in batch])
    return xs, ys


def get_lr(step, warmup, max_steps, base_lr, min_lr):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if step > max_steps:
        return min_lr
    p = (step - warmup) / (max_steps - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * p))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def mean_loss(model, loader, device):
    model.eval()
    total = 0.0
    n = 0
    for xs, ys in loader:
        xs, ys = xs.to(device), ys.to(device)
        _, loss = model(xs, ys)
        total += loss.item() * xs.size(0)
        n += xs.size(0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    model.train()
    return total / max(1, n)


@torch.no_grad()
def exact_match(model, tokenizer, rows, device):
    """Share of rows whose greedily generated output matches the target exactly."""
    model.eval()
    correct = 0
    for i, row in enumerate(rows):
        generated = model.generate(tokenizer, row["input"])
        if generated.strip() == row["target"].strip():
            correct += 1
        if torch.cuda.is_available() and (i + 1) % 100 == 0:
            # Alle 100 Generierungen synchronisieren: Falls ein asynchroner
            # CUDA-Fehler auftritt, zeigt der Stacktrace auf einen Bereich von
            # 100 Zeilen statt auf einen zufaelligen spaeteren Aufruf.
            torch.cuda.synchronize()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    model.train()
    return correct / max(1, len(rows))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train English problem-solver LM")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS,
                        help="Anzahl kompletter Epochen (ein Gesamtdurchlauf pro Epoche)")
    parser.add_argument("--resume", default=None,
                        help="Pfad zu einem checkpoint_epoch_XX.pt, um das Training "
                             "von dort fortzusetzen (LR-Schedule laeuft mit Schritt-Zahl weiter)")
    args = parser.parse_args()
    max_epochs = args.epochs

    print(f"Data: {DATA_PATH}")
    train_rows, val_rows = load_rows()
    print(f"Train examples: {len(train_rows)} | Val examples: {len(val_rows)} "
          f"(= {VAL_RATIO:.0%})")

    print("Building tokenizer ...")
    tokenizer = build_tokenizer()
    tok_path = os.path.join(MODEL_DIR, "tokenizer.json")
    tokenizer.save(tok_path)
    print(f"Tokenizer saved to {tok_path} (vocab {tokenizer.get_vocab_size()})")

    train_ds = SolverDataset(tokenizer, train_rows, MAX_SEQ_LEN)
    val_ds = SolverDataset(tokenizer, val_rows, MAX_SEQ_LEN)
    print(f"Train sequences: {len(train_ds)} | Val sequences: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = BitNet(VOCAB_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_HEADS, FFN_SIZE,
                   MAX_SEQ_LEN).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  betas=(0.9, 0.95), weight_decay=0.1)
    with open(os.path.join(MODEL_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump(model.cfg, f, indent=2)

    # Selektion des besten Modells ueber die Val-Exact-Match-Rate: In der
    # Praxis ist jeder Fehler gleich schlimm (egal ob "plus" vs. "mal" oder
    # eine komplett falsche Funktion), daher zaehlt nur exakte Trefferquote.
    best_val_em = -1.0
    start = time.time()

    # Epochentraining: jede Epoche = ein kompletter Durchlauf durch die
    # Trainingsdaten. Der DataLoader mischt bei shuffle=True jede Epoche neu.
    # Der LR-Schedule (Warmup + Kosinus) läuft über die VORAB berechnete
    # Gesamtschrittzahl max_steps = Epochen * Schritte-pro-Epoche.
    steps_per_epoch = max(1, math.ceil(len(train_ds) / BATCH_SIZE))
    max_steps = steps_per_epoch * max_epochs
    print(f"Epochen: {max_epochs} | Schritte pro Epoche: ~{steps_per_epoch} "
          f"| geplante Gesamtschritte: {max_steps}")

    step = 0
    first_epoch = 1
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        step = int(state.get("step", 0))
        first_epoch = int(state.get("epoch", 0)) + 1
        print(f"Fortsetzen ab Epoche {first_epoch} (Schritt {step}) von {args.resume}")

    for epoch in range(first_epoch, max_epochs + 1):
        it = iter(train_loader)
        epoch_batches = 0
        epoch_loss_sum = 0.0
        for xs, ys in it:
            lr = get_lr(step, WARMUP_STEPS, max_steps, LEARNING_RATE, MIN_LR)
            for g in optimizer.param_groups:
                g["lr"] = lr

            xs, ys = xs.to(device), ys.to(device)
            if (ys != -100).sum().item() == 0:
                continue

            logits, _ = model(xs)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), ys.view(-1),
                                   ignore_index=-100) / GRAD_ACCUM
            loss.backward()

            if (step + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            epoch_loss_sum += loss.item() * GRAD_ACCUM
            epoch_batches += 1
            step += 1

        if epoch_batches:
            train_avg = epoch_loss_sum / epoch_batches
            print(f"== Epoche {epoch}/{max_epochs} abgeschlossen | "
                  f"durchschnittlicher Trainings-Loss: {train_avg:.4f} | "
                  f"{time.time() - start:.1f}s")

            if torch.cuda.is_available():
                # Asynchrone CUDA-Fehler (z. B. illegal memory access) hier
                # synchron fangen: Der Stacktrace zeigt dann auf die Trainings-
                # phase und nicht tief auf einen zufaelligen Aufruf im Eval.
                torch.cuda.synchronize()

            bad_params = [n for n, p in model.named_parameters()
                          if p.is_floating_point() and not torch.isfinite(p).all().item()]
            if bad_params:
                print("  !! Nicht-finite Gewichte (NaN/Inf) nach Epoche "
                      f"{epoch}: {bad_params}")
                raise RuntimeError(f"Training gestoppt: NaN/Inf-Gewichte bei Epoche {epoch}")

            # Eval + best.pt-Selektion einmal pro Epoche
            val_loss = mean_loss(model, val_loader, device)
            val_em = exact_match(model, tokenizer, val_rows, device)
            print(f"  == eval @ Epoche {epoch}/{max_epochs}: "
                  f"val loss {val_loss:.4f} | "
                  f"val exact-match {val_em * 100:.2f}%")
            if val_em > best_val_em:
                best_val_em = val_em
                torch.save({"model": model.state_dict(), "step": step,
                            "epoch": epoch},
                           os.path.join(MODEL_DIR, "best.pt"))
                print(f"  => saved best.pt (new best val exact-match "
                      f"{best_val_em * 100:.2f}%)")

            # Checkpoint einmal pro Epoche speichern
            torch.save({"model": model.state_dict(), "step": step, "epoch": epoch},
                       os.path.join(MODEL_DIR, f"checkpoint_epoch_{epoch:02d}.pt"))
            print(f"  => saved checkpoint_epoch_{epoch:02d}.pt")

    torch.save({"model": model.state_dict(), "step": step, "epoch": max_epochs},
               os.path.join(MODEL_DIR, "final.pt"))
    print(f"Training done in {time.time() - start:.1f}s ({max_epochs} Epochen)")

    # ---- Final evaluation with the best (highest val exact-match) checkpoint ----
    best_path = os.path.join(MODEL_DIR, "best.pt")
    if os.path.exists(best_path):
        state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        print(f"Loaded best.pt (step {state['step']}) for final evaluation")

    train_loss = mean_loss(model, train_loader, device)
    val_loss = mean_loss(model, val_loader, device)
    train_em = exact_match(model, tokenizer, train_rows, device)
    val_em = exact_match(model, tokenizer, val_rows, device)

    print("\n" + "=" * 55)
    print("FINAL RESULTS (best.pt)")
    print("=" * 55)
    print(f"Train loss:                {train_loss:.4f}")
    print(f"Val loss:                  {val_loss:.4f}")
    print(f"Train exact-match output:  {train_em * 100:.2f}%")
    print(f"Val exact-match output:    {val_em * 100:.2f}%")
    print(f"Perplexity (val):          {math.exp(val_loss):.2f}")
    print("=" * 55)


if __name__ == "__main__":
    main()


