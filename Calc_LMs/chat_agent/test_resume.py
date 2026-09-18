"""Offline CLI regression: packed data, exact budget, deterministic resume."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import torch
from pretokenize_fineweb import prepare, PackedTokenDataset


def main():
    base = Path(__file__).parent
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    with TemporaryDirectory(prefix='calclm-resume-') as temp:
        root = Path(temp)
        fixture = root / 'fixture.jsonl'
        fixture.write_text('\n'.join(json.dumps({'text': ('Sample number %d. Arithmetic and science. ' % i) * 300})
                                     for i in range(8)), encoding='utf-8')
        tokenizer = base / 'checkpoints' / 'tokenizer.json'
        prepare(str(tokenizer), str(root / 'packed'), 256, local_jsonl=str(fixture),
                validation_docs=1, shard_targets=64)
        pattern = str(root / 'packed' / '*.bin')
        ds = PackedTokenDataset(pattern, 17)
        assert len(ds) == 16
        assert torch.equal(ds[0][-1:], ds[1][:1])
        for mm in ds.maps.values():
            mm._mmap.close()
        del ds
        gc.collect()
        common = [sys.executable, str(base / 'train.py'), '--tokenizer', str(tokenizer),
                  '--packed-glob', pattern, '--tokens', '128', '--seq-len', '17',
                  '--batch-size', '2', '--grad-accum', '2', '--workers', '0',
                  '--qat-start-step', '1', '--log-every', '1', '--save-every', '1',
                  '--val-jsonl', str(root / 'packed' / 'validation.jsonl'),
                  '--eval-every', '1', '--eval-batches', '1']
        def run(folder, extra):
            subprocess.run(common + ['--out-dir', str(root / folder)] + extra,
                           check=True, env=env)
        run('full', ['--export-npz'])
        run('resumed', ['--steps', '1'])
        run('resumed', ['--resume', str(root / 'resumed' / 'model.pt'), '--export-npz'])
        full = torch.load(root / 'full' / 'model.pt', weights_only=False)
        resumed = torch.load(root / 'resumed' / 'model.pt', weights_only=False)
        assert full['tokens_seen'] == resumed['tokens_seen'] == 128
        assert full['step'] == resumed['step'] == 2
        assert full['batches_seen'] == resumed['batches_seen'] == 4
        for key, value in full['model'].items():
            assert torch.equal(value, resumed['model'][key]), key
        subprocess.run([sys.executable, str(base / 'test_parity.py'), '--ckpt',
                        str(root / 'full' / 'chat_agent_state.npz')], check=True, env=env)
        print('PACKED BUDGET + BIT-EXACT RESUME PASS')


if __name__ == '__main__':
    main()
