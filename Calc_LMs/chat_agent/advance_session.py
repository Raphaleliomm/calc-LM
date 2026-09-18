"""Session advance helper for the Kaggle 4B run.

The 4B-token budget does not fit in one 12h session, so the run is continued
across sessions. Kaggle rejects a kernel that lists *itself* in kernel_sources,
so continuation is expressed as a chain of distinct kernel slugs:

    base -> base-r2 -> base-r3 -> ...

Each link mounts its predecessor's output read-only at /kaggle/input/<prev>/
and therefore reuses the packed corpus (packed/) and the resumable checkpoint
(training/model.pt) instead of re-packing 4B tokens (~2.4h) every session.
The chain state is kept in kaggle_chain.json next to this file.

The one hard rule: never push while a version is RUNNING or QUEUED - that would
replace the live run and throw away its progress. `decide()` encodes that rule
as a pure function so it can be tested without touching Kaggle.

Usage:
  python advance_session.py                 # report status only (safe)
  python advance_session.py --wait          # poll until the run reaches an end state
  python advance_session.py --wait --push   # then push the next link in the chain
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

SLUG = 'raphbre/calclm-12loop-4b-pretraining'
STATE_FILE = 'kaggle_chain.json'
RUNNING = ('KernelWorkerStatus.RUNNING', 'KernelWorkerStatus.QUEUED')
DONE_OK = ('KernelWorkerStatus.COMPLETE', 'KernelWorkerStatus.SUCCESS')
DONE_BAD = ('KernelWorkerStatus.ERROR', 'KernelWorkerStatus.CANCELLED')


def decide(status, push_requested):
    """Pure decision table. Returns 'wait' | 'push' | 'report' | 'unknown'."""
    if status in RUNNING:
        return 'wait'
    if status in DONE_OK:
        return 'push' if push_requested else 'report'
    if status in DONE_BAD:
        return 'push' if push_requested else 'report'
    return 'unknown'


def status_of(slug=SLUG):
    proc = subprocess.run(['kaggle', 'kernels', 'status', slug],
                          capture_output=True, text=True, check=False)
    match = re.search(r'status "([^"]+)"', proc.stdout)
    if not match:
        raise RuntimeError(f'Cannot parse status for {slug}: {proc.stdout!r} {proc.stderr!r}')
    return match.group(1)


def wait_for_end(timeout, poll=120, slug=SLUG):
    """Poll until the run leaves RUNNING/QUEUED (packing takes ~2.4h)."""
    deadline = time.monotonic() + timeout
    while True:
        status = status_of(slug)
        print(f'[{time.strftime("%H:%M:%S")}] {status}', flush=True)
        if status not in RUNNING:
            return status
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Still {status} after {timeout}s')
        time.sleep(poll)


def push_next():
    """Package the audited sources and push a new version."""
    here = __import__('pathlib').Path(__file__).parent
    subprocess.run([sys.executable, str(here / 'package_kaggle.py')], check=True)
    subprocess.run(['kaggle', 'kernels', 'push', '-p', str(here / 'kaggle_push')],
                   check=True)


def self_test():
    cases = [
        (('KernelWorkerStatus.RUNNING', True), 'wait'),
        (('KernelWorkerStatus.RUNNING', False), 'wait'),
        (('KernelWorkerStatus.QUEUED', True), 'wait'),
        (('KernelWorkerStatus.COMPLETE', True), 'push'),
        (('KernelWorkerStatus.COMPLETE', False), 'report'),
        (('KernelWorkerStatus.ERROR', True), 'push'),
        (('KernelWorkerStatus.ERROR', False), 'report'),
        (('KernelWorkerStatus.SOMETHING_NEW', True), 'unknown'),
    ]
    for (status, push), expected in cases:
        got = decide(status, push)
        assert got == expected, f'{status} push={push}: {got} != {expected}'
    # The invariant that protects a live session:
    for status in RUNNING:
        assert decide(status, True) == 'wait', 'must never push over a running version'
    print('SESSION GUARD PASS: running/queued never overwritten; '
          'terminal states handled')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--wait', action='store_true', help='Poll until the run ends')
    p.add_argument('--push', action='store_true', help='Push the next session when idle')
    p.add_argument('--timeout', type=int, default=12 * 3600)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    status = wait_for_end(a.timeout) if a.wait else status_of()
    action = decide(status, a.push)
    print(f'status={status} action={action}')
    if action == 'push':
        push_next()
        print('Next session pushed.')
    elif action == 'wait':
        print('A version is live; not pushing (progress preserved).')


if __name__ == '__main__':
    main()
