"""Trainiert den 32k Byte-Level-BPE Tokenizer auf einem FineWeb-Edu-Slice.

- Special-Tokens belegen fix die IDs 0-5: <pad> <bos> <eos> <user> <assistant> <nl>
- Byte-Level-Alphabet (256 Tokens) folgt direkt danach -> die Byte-Tokens
  liegen garantiert unter 8.192 und sind damit Teil des Output-Vokabulars
  (jedes Zeichen ist emitierbar, auch wenn der LM-Head nur 8k Output hat)
- Die restlichen ~31.7k IDs sind nach Merge-Haeufigkeit sortiert -> haeufige
  (frequente) BPE-Tokens liegen ebenfalls unter 8.192

Aufruf:
  python tokenizer_train.py --max-docs 30000
"""

from __future__ import annotations

import argparse
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "checkpoints")

SPECIALS = ["<pad>", "<bos>", "<eos>", "<user>", "<assistant>", "<nl>"]


def main() -> None:
    p = argparse.ArgumentParser(description="32k BPE-Tokenizer auf FineWeb-Edu trainieren")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--max-docs", type=int, default=30000,
                   help="Anzahl FineWeb-Dokumente fuer das Tokenizer-Training")
    p.add_argument("--config", default="sample-10BT")
    p.add_argument("--out", default=os.path.join(OUT_DIR, "tokenizer.json"))
    args = p.parse_args()

    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    print(f"Streame {args.max_docs} Dokumente aus {args.config} ...")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", args.config, split="train",
                      streaming=True).take(args.max_docs)

    def texts():
        for i, doc in enumerate(ds):
            if i % 5000 == 0 and i:
                print(f"  {i} Dokumente gelesen ...")
            yield doc["text"]

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    # Specials VOR dem Training hinzufuegen -> feste IDs 0-5
    tok.add_special_tokens(SPECIALS)

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIALS,
        show_progress=True,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # alle 256 Bytes garantieren
    )
    tok.train_from_iterator(texts(), trainer)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tok.save(args.out)

    # Verifikation
    check = Tokenizer.from_file(args.out)
    vocab = check.get_vocab()
    print(f"Gespeichert: {args.out}  (Vokabular: {len(vocab)})")
    for i, s in enumerate(SPECIALS):
        assert vocab[s] == i, f"Special {s} hat ID {vocab[s]}, erwartet {i}"
    # ByteLevel-Alphabet (256 Zeichen; Leerzeichen = 'Ġ' etc.)
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    missing = [ch for ch in alphabet if ch not in vocab]
    assert not missing, f"Byte-Zeichen fehlen im Vokabular: {missing[:5]}"
    max_byte_id = max(vocab[ch] for ch in alphabet)
    print(f"IDs des ByteLevel-Alphabets (256 Zeichen): max {max_byte_id} "
          f"(muss < Output-Vokabular 8192 sein)")
    assert max_byte_id < 8192, "Byte-Tokens liegen NICHT im Output-Vokabular!"
    print("OK: Specials auf 0-5, alle Byte-Tokens < 8192 -> "
          "Output-Subset (0-8191) ist verlustfrei emitierbar.")


if __name__ == "__main__":
    main()
