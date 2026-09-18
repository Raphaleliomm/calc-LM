"""Parität: trainiertes v2-Export (NPZ + model_config.json + Embedding-Datei)
in Torch und NumPy laden; verglichen wird der Logit-Vektor NACH dem letzten
Token. Schwelle 5e-2 max|diff| (float32-Rauschen über mehrere Tokens).

Aufruf: python test_parity.py [--ckpt checkpoints/selfcheck_v2/chat_agent_state.npz]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import torch_model as tm  # noqa: E402
import inference  # noqa: E402

TOL = 5e-2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default=os.path.join(
        BASE, 'checkpoints', 'selfcheck_v2', 'chat_agent_state.npz'))
    parser.add_argument('--seq', default='7,42,100,5,300,1000,9,77,13')
    args = parser.parse_args()

    folder = os.path.dirname(os.path.abspath(args.ckpt))
    for path in (args.ckpt, os.path.join(folder, 'model_config.json'),
                 os.path.join(folder, 'embedding_offloaded_ternary.bin')):
        if not os.path.isfile(path):
            print(f'fehlt: {path}')
            return 1
    with open(os.path.join(folder, 'model_config.json'), encoding='utf-8') as f:
        meta = json.load(f)
    allowed = {field.name for field in fields(tm.ModelConfig)}
    cfg = tm.ModelConfig(**{k: v for k, v in meta.items() if k in allowed})

    np_model, np_emb = inference.load_model_and_embedding(SimpleNamespace(
        ckpt=args.ckpt, max_loops=None, no_kv_freeze=False, seed=42))
    with np.load(args.ckpt, allow_pickle=False) as state:
        data = {k: state[k] for k in state.files}

    pt = tm.ChatAgentLM(cfg)
    pt.eval()
    for name, mod in pt.named_modules():
        if isinstance(mod, tm.TernaryLinear):
            mod.act_only = True
            mod.weight.data = torch.tensor(
                data[name + '.codes'] * data[name + '.alpha'], dtype=torch.float32)
        elif isinstance(mod, tm.RMSNorm):
            mod.weight.data = torch.tensor(data[name + '.weight'], dtype=torch.float32)
    remap = {'router.net.0.weight': data['router.w1'],
             'router.net.0.bias': data['router.b1'],
             'router.net.2.weight': data['router.w2'],
             'router.net.2.bias': data['router.b2']}
    for ci in (0, 1):
        for i in range(cfg.max_loops):
            for pn in ('a_q', 'b_q', 'a_d', 'b_d'):
                remap[f'core_{"ab"[ci]}.loras.{i}.{pn}'] = data[f'core.{ci}.lora.{i}.{pn}']
    pt.load_state_dict(
        {k: torch.tensor(v, dtype=torch.float32) for k, v in remap.items()},
        strict=False)
    pt.embedding.weight.data = torch.tensor(
        np.stack([np_emb.lookup(i) for i in range(np_emb.vocab_size)]),
        dtype=torch.float32)

    seq = [int(t) for t in args.seq.split(',')]
    np_model.reset_caches()
    x = None
    for t in seq:
        x, _ = np_model.step(t)
    logits_np = np_model.head(x).astype(np.float64)

    with torch.no_grad():
        logits_pt = pt(torch.tensor([seq]), return_logits=True)['logits'][0, -1]
    logits_pt = logits_pt.numpy().astype(np.float64)

    diff = np.abs(logits_np - logits_pt)
    print(f'seq: {seq}')
    print(f"max|diff|={diff.max():.3e} mean|diff|={diff.mean():.3e} "
          f"argmax torch={int(logits_pt.argmax())} numpy={int(logits_np.argmax())}")
    print('PARITY PASS' if diff.max() < TOL else 'PARITY FAIL')
    return 0 if diff.max() < TOL else 1


if __name__ == '__main__':
    raise SystemExit(main())