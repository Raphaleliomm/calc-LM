"""Build a self-contained private Kaggle script from an explicit file allowlist.

Usage:
  python package_kaggle.py                                    # standalone
  python package_kaggle.py --id <slug> --source <prev> --out <folder>

Kaggle rejects a kernel that lists *itself* in kernel_sources, so a resumable
run is expressed as a chain: run2 sources run1, run3 sources run2, and so on.
Each link mounts its predecessor's output read-only at /kaggle/input/<prev>/,
where the entry point finds the packed corpus (packed/) and the resumable
checkpoint (training/model.pt).
"""
import argparse
import base64
import hashlib
import io
import json
import re
from pathlib import Path
import zipfile

DEFAULT_ID = 'raphbre/calclm-12loop-4b-pretraining'


def link_number(slug):
    """Trailing chain index of a slug (-r2 -> 2); 1 for the bare base name."""
    match = re.search(r'-r(\d+)$', slug)
    return int(match.group(1)) if match else 1


def next_slug(slug):
    """Slug of the follow-up link; never equal to the input slug."""
    return re.sub(r'-r\d+$', '', slug) + f'-r{link_number(slug) + 1}'


def main():
    parser = argparse.ArgumentParser(description='Build the Kaggle script link')
    parser.add_argument('--id', default=DEFAULT_ID)
    parser.add_argument('--source', action='append', default=[],
                        help='Kernel slug to mount read-only (repeatable)')
    parser.add_argument('--out', default='kaggle_push')
    args = parser.parse_args()
    if args.id in args.source:
        raise ValueError('A kernel cannot list itself in kernel_sources')
    base = Path(__file__).parent
    target = base / args.out
    target.mkdir(exist_ok=True)
    names = ['torch_model.py', 'train.py', 'data_v2.py', 'tokenizer.py',
             'model.py', 'embedding_store.py', 'resident_embedding.py',
             'inference.py', 'calculator_sim.py', 'pretokenize_fineweb.py',
             'test_parity.py', 'test_e2e.py', 'test_resume.py',
             'checkpoints/tokenizer.json']
    archive = io.BytesIO()
    hashes = {}
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in names:
            data = (base / name).read_bytes()
            z.writestr(name, data)
            hashes[name] = hashlib.sha256(data).hexdigest()
    payload = base64.b64encode(archive.getvalue()).decode('ascii')
    bootstrap = ('import base64, io, zipfile\nfrom pathlib import Path\n'
                 '_dst = Path("/kaggle/working/chat_agent")\n_dst.mkdir(parents=True, exist_ok=True)\n'
                 f'with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as _z:\n'
                 '    _z.extractall(_dst)\n\n')
    (target / 'main.py').write_text(bootstrap + (base / 'kaggle_entry.py').read_text(), encoding='utf-8')
    title = args.id.split('/')[-1].replace('-', ' ').title()
    metadata = dict(id=args.id,
                    title=title, code_file='main.py',
                    language='python', kernel_type='script', is_private=True,
                    enable_gpu=True, enable_internet=True, machine_shape='NvidiaTeslaT4',
                    dataset_sources=[], competition_sources=[],
                    # The predecessor link carries the packed corpus (~8 GB) and
                    # the resumable checkpoint. Self-reference is impossible, so
                    # each session is a new kernel that sources the previous one.
                    kernel_sources=list(args.source),
                    model_sources=[])
    (target / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (target / 'source_hashes.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    compile((target / 'main.py').read_text(encoding='utf-8'), str(target / 'main.py'), 'exec')
    print(f'Packaged {len(names)} files for {args.id}; '
          f'{len(archive.getvalue()):,} compressed bytes; '
          f'sources={args.source or "none"}. No credentials/checkpoints included.')


if __name__ == '__main__':
    main()
