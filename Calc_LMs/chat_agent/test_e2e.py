"""Offline end-to-end regression: training -> QAT -> export -> inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import shutil
import numpy as np
import torch
from torch_model import ChatAgentLM, ModelConfig, _RowQuant, TernaryLinear
from train import export_npz
from inference import load_model_and_embedding


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cfg = ModelConfig(max_seq_len=32)
    model = ChatAgentLM(cfg)
    model.grad_ckpt = True
    ids = torch.tensor([[7, 42, 100, 5, 300, 1000, 9, 77, 13],
                        [8, 43, 101, 6, 301, 1001, 10, 78, 14]])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for qat in (False, True):
        model.train()
        model.set_qat(qat)
        opt.zero_grad(set_to_none=True)
        out = model(ids)
        assert torch.isfinite(out['loss'])
        out['loss'].backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        for core in (model.core_a, model.core_b):
            assert core.loras[-1].b_d.grad.abs().sum() > 0, 'Last loop receives no gradient'
        assert model.embedding.weight.grad.abs().sum() > 0
        opt.step()
        print(f'TRAIN qat={qat} loss={out["loss"].item():.6f} last-loop gradients OK')
    model.eval()
    with TemporaryDirectory(prefix='calclm-e2e-') as folder:
        shutil.copyfile(Path(__file__).parent / 'checkpoints' / 'tokenizer.json',
                        Path(folder) / 'tokenizer.json')
        path = export_npz(model, folder)
        actual, emb = load_model_and_embedding(SimpleNamespace(
            ckpt=path, max_loops=None, no_kv_freeze=False, seed=42))
        with torch.no_grad():
            expected = model(ids[:1], return_logits=True)['logits'][0].numpy()
            expected_emb = _RowQuant.apply(model.embedding.weight).numpy()
        actual_emb = emb.lookup_batch(range(cfg.vocab_size))
        print('EMBED', expected_emb.shape, expected_emb.dtype, actual_emb.shape,
              actual_emb.dtype, 'maxdiff', np.abs(expected_emb - actual_emb).max())
        np.testing.assert_allclose(actual_emb, expected_emb, atol=1e-7, rtol=1e-6)
        with np.load(path) as exported:
            for name, module in model.named_modules():
                if isinstance(module, TernaryLinear):
                    c, a = exported[name + '.codes'], exported[name + '.alpha']
                    if name == 'lm_head':
                        print('HEAD codes/scale', c.shape, c.dtype, a.shape, a.dtype)
                        np.testing.assert_allclose(c * a, expected_emb, atol=1e-7, rtol=1e-6)
        actual.reset_caches()
        results = []
        for token in ids[0].tolist():
            x, _ = actual.step(token)
            results.append(actual.head(x))
        got = np.stack(results)
        print('LOGITS', expected.shape, expected.dtype, got.shape, got.dtype,
              'maxdiff', np.abs(expected - got).max())
        np.testing.assert_allclose(got, expected, atol=0.05, rtol=0.01)
        emb.close()
    print('END-TO-END PASS')


if __name__ == '__main__':
    main()
