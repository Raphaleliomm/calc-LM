"""Kaggle entry point, bundled with audited source files by package_kaggle.py."""
from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import time


def packed_ok(folder, tokens):
    """True if the pre-tokenized cache is complete and self-consistent.

    The manifest is written last, so its presence plus matching shard sizes
    proves the packing loop finished. PackedTokenDataset re-hashes every shard
    on load, so a corrupt cache still fails loudly during training.
    """
    manifest = Path(folder) / 'manifest.json'
    if not manifest.is_file():
        return False
    meta = json.loads(manifest.read_text(encoding='utf-8'))
    if meta.get('requested_targets') != tokens or not meta.get('shards'):
        return False
    for name, entry in meta['shards'].items():
        shard = Path(folder) / name
        if not shard.is_file() or shard.stat().st_size != entry['tokens'] * 2:
            return False
    return True


def is_abort(returncode):
    """True for an abnormal abort: -6 (POSIX SIGABRT) or 3 (Windows abort())."""
    return returncode in (-signal.SIGABRT, signal.SIGABRT, 3)


def run_script(source, script, *args, tolerate_abort=None):
    """Run a bundled script. An abort is tolerated *only* when the artifact it
    was producing verifies independently (tolerate_abort() returns True), which
    is the case for the known pyarrow/`datasets` interpreter-shutdown SIGABRT.
    """
    proc = subprocess.run([sys.executable, '-u', str(source / script), *map(str, args)],
                          check=False)
    if proc.returncode == 0:
        return
    if tolerate_abort is not None and is_abort(proc.returncode) and tolerate_abort():
        print(f'WARNING: {script} aborted (code {proc.returncode}) after writing a '
              f'complete, verifiable artifact; continuing.', flush=True)
        return
    raise subprocess.CalledProcessError(proc.returncode, proc.args)


INPUT_ROOT = Path('/kaggle/input')


def find_packed(root=INPUT_ROOT, fallback=None):
    """Packed corpus to train from.

    A read-only `packed/` tree mounted from a previous session (kernel_sources
    or an attached dataset) wins; otherwise fall back to the writable working
    directory, which the packing step fills. A manifest is required, so a
    half-copied mount is ignored and the corpus gets re-packed instead.
    """
    root = Path(root)
    if root.is_dir():
        for manifest in sorted(root.rglob('manifest.json')):
            if manifest.parent.name == 'packed':
                return manifest.parent
    return Path(fallback) if fallback is not None else None


def find_checkpoint(root=INPUT_ROOT):
    """Newest resumable training checkpoint mounted from a previous session.

    Ordered by modification time so that chaining several sessions
    (base -> -r2 -> -r3) always resumes from the most recent one; ties break on
    the path to stay deterministic.
    """
    root = Path(root)
    if not root.is_dir():
        return None
    found = [p for p in root.rglob('model.pt') if p.parent.name == 'training']
    if not found:
        return None
    return max(found, key=lambda p: (p.stat().st_mtime, str(p)))


def main():
    start = time.monotonic()
    work = Path('/kaggle/working')
    source = work / 'chat_agent'
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'true')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'datasets>=3,<6', 'tokenizers>=0.20,<0.24'], check=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required: refusing a silent CPU training run')
    print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    tokenizer = source / 'checkpoints' / 'tokenizer.json'

    def run(script, *args, tolerate_abort=None):
        return run_script(source, script, *args, tolerate_abort=tolerate_abort)

    # Check the real multi-GPU AMP/QAT path before investing in token preparation.
    run('train.py', '--tokenizer', tokenizer, '--out-dir', work / 'gpu_smoke',
        '--steps', 2, '--batch-size', 4, '--seq-len', 65, '--max-docs', 32,
        '--qat-start-step', 1, '--log-every', 1, '--export-npz')
    run('test_parity.py', '--ckpt', work / 'gpu_smoke' / 'chat_agent_state.npz')

    # Reuse a packed cache from an attached notebook/dataset output (read-only)
    # instead of re-packing 4B tokens (~2.4h of the session) every time.
    total_tokens = 4_000_000_000
    packed = find_packed(INPUT_ROOT, fallback=work / 'packed')
    print(f'Packed corpus: {packed}', flush=True)
    run('pretokenize_fineweb.py', '--tokenizer', tokenizer, '--out-dir', packed,
        '--tokens', total_tokens,
        tolerate_abort=lambda: packed_ok(packed, total_tokens))
    if not packed_ok(packed, total_tokens):
        raise RuntimeError(f'Packed cache incomplete after preparation: {packed}')

    remaining = 10.5 - (time.monotonic() - start) / 3600
    if remaining <= 0:
        print('Preparation finished; attach this output to a continuation session.', flush=True)
        return
    checkpoint = find_checkpoint(INPUT_ROOT)
    resume = ['--resume', str(checkpoint)] if checkpoint else []
    print(f'Resume source: {checkpoint or "none (fresh run)"}', flush=True)
    # Keep the cosine schedule tied to the real budget instead of a fixed guess.
    batch_size, grad_accum, seq_len = 4, 8, 1001
    per_step = grad_accum * batch_size * (seq_len - 1)
    print(f'Budget: {total_tokens:,} targets, {per_step:,} targets/step -> '
          f'{total_tokens // per_step:,} optimizer steps', flush=True)
    run('train.py', '--tokenizer', tokenizer, '--out-dir', work / 'training',
        '--packed-glob', packed / 'train-*.bin', '--val-jsonl', packed / 'validation.jsonl',
        '--tokens', total_tokens, '--seq-len', seq_len, '--batch-size', batch_size,
        '--grad-accum', grad_accum, '--workers', 0, '--train-loop-cap', 12,
        '--qat-start-step', 4000, '--warmup', 2000,
        '--decay-steps', total_tokens // per_step,
        '--save-every', 100, '--log-every', 10, '--eval-every', 500,
        '--eval-batches', 4, '--session-hours', remaining, '--export-npz', *resume)
    print('SESSION COMPLETE; training/model.pt holds the cumulative token count.', flush=True)


if __name__ == '__main__':
    main()
