"""Pre-tokenize FineWeb-Edu once into uint16 shards with a verified manifest.

The initial 256 documents are reserved for held-out validation. Training reads
map-style blocks with one-token overlap and resumes by direct sample offset.
"""
from __future__ import annotations
import argparse
import bisect
import glob
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from tokenizer import load_output_tokenizer


class PackedTokenDataset(torch.utils.data.Dataset):
    def __init__(self, pattern, seq_len=2048, tokenizer_sha256=None):
        self.paths = sorted(glob.glob(pattern))
        if not self.paths:
            raise ValueError(f'No packed shards: {pattern}')
        self.seq_len = seq_len
        self.ends, total = [], 0
        manifests = {}
        for name in self.paths:
            folder = str(Path(name).parent)
            if folder not in manifests:
                manifests[folder] = json.loads(Path(folder, 'manifest.json').read_text())
            meta = manifests[folder]
            if tokenizer_sha256 and meta['tokenizer_sha256'] != tokenizer_sha256:
                raise ValueError('Packed tokenizer mismatch')
            entry = meta['shards'][Path(name).name]
            if os.path.getsize(name) != entry['tokens'] * 2:
                raise ValueError(f'Truncated shard: {name}')
            h = hashlib.sha256()
            with open(name, 'rb') as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                    h.update(chunk)
            if h.hexdigest() != entry['sha256']:
                raise ValueError(f'Corrupt shard: {name}')
            total += (entry['tokens'] - 1) // (seq_len - 1)
            self.ends.append(total)
        self.fingerprint = hashlib.sha256(json.dumps(
            [manifests[key] for key in sorted(manifests)], sort_keys=True).encode()).hexdigest()
        self.maps = {}

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard = bisect.bisect_right(self.ends, index)
        offset = (index - (self.ends[shard - 1] if shard else 0)) * (self.seq_len - 1)
        if shard not in self.maps:
            self.maps[shard] = np.memmap(self.paths[shard], dtype='<u2', mode='r')
        return torch.from_numpy(self.maps[shard][offset:offset + self.seq_len].astype(np.int64))


def prepare(tokenizer, out_dir, tokens, config='sample-10BT', local_jsonl=None,
            validation_docs=256, shard_targets=16_000_000):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = load_output_tokenizer(tokenizer)
    fingerprint = hashlib.sha256(tok.to_str().encode()).hexdigest()
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        meta = json.loads(manifest_path.read_text())
        if (meta['tokenizer_sha256'] != fingerprint or meta['requested_targets'] != tokens
                or meta['config'] != config or meta['validation_docs'] != validation_docs):
            raise ValueError('Existing token cache has different settings')
        print(f'PRETOKENIZE OK: cached corpus reused ({meta["requested_targets"]:,} targets, '
              f'{len(meta["shards"])} shards)', flush=True)
        return
    if local_jsonl:
        def documents():
            with open(local_jsonl, encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        source = documents()
    else:
        from datasets import load_dataset
        source = iter(load_dataset('HuggingFaceFW/fineweb-edu', config,
                                   split='train', streaming=True))
    meta = dict(tokenizer_sha256=fingerprint, requested_targets=tokens,
                config=config, validation_docs=validation_docs, shards={})
    pending, written, shard = [], 0, 0

    def flush(values):
        nonlocal shard
        name = f'train-{shard:05d}.bin'
        data = np.asarray(values, dtype='<u2').tobytes()
        temporary = out / (name + '.tmp')
        temporary.write_bytes(data)
        temporary.replace(out / name)
        meta['shards'][name] = dict(tokens=len(values), sha256=hashlib.sha256(data).hexdigest())
        shard += 1
        print(f'Packed {written:,}/{tokens:,} targets', flush=True)

    with (out / 'validation.jsonl').open('w', encoding='utf-8') as val:
        for i, doc in enumerate(source):
            if i < validation_docs:
                val.write(json.dumps({'text': doc['text']}, ensure_ascii=False) + '\n')
                continue
            pending.extend(tok.encode(doc['text']).ids)
            pending.append(2)
            while written < tokens:
                take = min(shard_targets, tokens - written)
                if len(pending) < take + 1:
                    break
                written += take
                flush(pending[:take + 1])
                del pending[:take]
            if written == tokens:
                break
    if written != tokens:
        raise ValueError(f'Source ended before requested budget: {written}/{tokens}')
    manifest_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'PRETOKENIZE OK: {written:,} targets in {len(meta["shards"])} shards at {out}',
          flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--tokens', type=int, default=4_000_000_000)
    p.add_argument('--config', default='sample-10BT')
    p.add_argument('--local-jsonl')
    p.add_argument('--validation-docs', type=int, default=256)
    a = p.parse_args()
    prepare(a.tokenizer, a.out_dir, a.tokens, a.config, a.local_jsonl, a.validation_docs)
    # `datasets` streaming keeps background threads alive; releasing the GIL
    # during interpreter finalization aborts the process ("Fatal Python error:
    # PyGILState_Release ... must be current when releasing" -> SIGABRT) even
    # though every shard and the manifest are already complete. Leaving via
    # os._exit skips that unsafe teardown; the manifest is the source of truth
    # and is verified independently by the caller (kaggle_entry.packed_stats).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
