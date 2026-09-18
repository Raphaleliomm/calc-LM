"""Deterministic packed FineWeb stream; resume replays consumed batches.

Blocks overlap by one token so every next-token transition is supervised.
Local JSONL input provides offline fixtures and reproducible small benchmarks.
"""
from __future__ import annotations

import json
import random
from typing import Iterator, Optional

import torch
from torch.utils.data import IterableDataset
from tokenizer import load_output_tokenizer

DATASET_NAME = "HuggingFaceFW/fineweb-edu"


class FineWebPacked(IterableDataset):
    def __init__(self, tokenizer_path: str, seq_len: int = 2048,
                 config: str = "sample-10BT", max_docs: Optional[int] = None,
                 buffer_docs: int = 2000, seed: int = 42,
                 bos_id: int = 1, eos_id: int = 2,
                 local_jsonl: Optional[str] = None, output_vocab_size: int = 8192):
        super().__init__()
        if seq_len < 2:
            raise ValueError('seq_len must be at least 2')
        self.seq_len, self.config, self.max_docs = seq_len, config, max_docs
        self.buffer_docs, self.seed, self.eos = buffer_docs, seed, eos_id
        self.local_jsonl = local_jsonl
        self.tokenizer = load_output_tokenizer(tokenizer_path, output_vocab_size)

    def _docs(self, rank: int, world: int) -> Iterator[dict]:
        if self.local_jsonl:
            def source():
                with open(self.local_jsonl, encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            yield json.loads(line)
            docs = source()
        else:
            from datasets import load_dataset
            docs = iter(load_dataset(DATASET_NAME, self.config, split='train',
                                     streaming=True))
        # Explicit modulo sharding avoids combining HF's implicit DataLoader
        # sharding with manual sharding. HF iteration is handled in main only.
        for i, doc in enumerate(docs):
            if self.max_docs is not None and i >= self.max_docs:
                break
            if i % world == rank:
                yield doc

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rank, world = (info.id, info.num_workers) if info else (0, 1)
        if info and not self.local_jsonl:
            raise ValueError('FineWeb streaming requires --workers 0 for deterministic replay')
        rng = random.Random(self.seed + rank)
        def shuffled():
            pool = []
            for doc in self._docs(rank, world):
                if len(pool) < max(self.buffer_docs, 1):
                    pool.append(doc)
                else:
                    i = rng.randrange(len(pool))
                    yield pool[i]
                    pool[i] = doc
            rng.shuffle(pool)
            yield from pool
        buf = []
        for doc in shuffled():
            buf.extend(self.tokenizer.encode(doc['text']).ids)
            buf.append(self.eos)
            while len(buf) >= self.seq_len:
                yield torch.tensor(buf[:self.seq_len], dtype=torch.long)
                del buf[:self.seq_len - 1]
        # Only a final incomplete block is discarded (documented in README).
