"""Offloaded embedding store.

The 32.000 x 192 embedding matrix (~6.14M parameters) does NOT live in device
RAM. It is stored on "disk" (flash) as packed ternary codes: 5 trits per byte
(base-3 packing), 192 trits per row -> 39 bytes per row -> ~1.21 MB total,
matching the architecture README.

At inference the calculator memory-maps the file and only reads the rows it
needs (np.memmap = real offloading on the host, too). I/O volume and number of
fetches are tracked so the calculator simulator can add flash-read latency.
"""

from __future__ import annotations

import os
import struct

import numpy as np

MAGIC = b"CALCEMB2"   # v2: pro-Zeile Alpha (fp16-Tabelle nach dem Header)
HEADER_SIZE = 64          # rows start at a page-friendly offset
TRITS_PER_BYTE = 5
TRIT_OFFSET = 1           # code -1,0,+1 -> trit 0,1,2


def bytes_per_row(dim: int) -> int:
    return (dim + TRITS_PER_BYTE - 1) // TRITS_PER_BYTE


def _pack_row(codes: np.ndarray) -> np.ndarray:
    """codes: (dim,) int in {-1,0,+1} -> (bytes_per_row,) uint8."""
    trits = (codes + TRIT_OFFSET).astype(np.uint8)
    pad = (-len(trits)) % TRITS_PER_BYTE
    if pad:
        trits = np.concatenate([trits, np.zeros(pad, dtype=np.uint8)])
    trits = trits.reshape(-1, TRITS_PER_BYTE)
    powers = (3 ** np.arange(TRITS_PER_BYTE)).astype(np.uint16)
    return (trits * powers).sum(axis=1).astype(np.uint8)


def _unpack_row(raw: np.ndarray, dim: int) -> np.ndarray:
    trits = np.zeros((len(raw), TRITS_PER_BYTE), dtype=np.uint8)
    for j in range(TRITS_PER_BYTE):
        trits[:, j] = (raw // (3 ** j)) % 3
    codes = trits.reshape(-1)[:dim].astype(np.int8) - TRIT_OFFSET
    return codes


def build_embedding_file(path: str, vocab_size: int, dim: int, seed: int = 0,
                         float_weights: np.ndarray | None = None,
                         std: float = 0.02) -> float:
    """Create the packed ternary embedding file (v2, per-row alpha).

    Jede Zeile bekommt ihren eigenen absmean-Scale (fp16-Tabelle nach dem
    Header) -> seltene Tokens werden nicht vom globalen Mittelwert verarmt.
    Returns the mean alpha (diagnostic only)."""
    rng = np.random.default_rng(seed)
    if float_weights is None:
        float_weights = rng.normal(0.0, std, size=(vocab_size, dim)).astype(np.float32)
    float_weights = float_weights.astype(np.float32)
    alpha = np.maximum(np.abs(float_weights).mean(axis=1), 1e-6).astype(np.float32)
    codes = np.clip(np.round(float_weights / alpha[:, None]), -1, 1).astype(np.int8)

    return write_embedding_file(path, codes, alpha)


def write_embedding_file(path: str, codes: np.ndarray, alpha: np.ndarray) -> float:
    """Pack prequantized rows without recalculating QAT thresholds in NumPy."""
    vocab_size, dim = codes.shape
    alpha = alpha.reshape(vocab_size)
    rows = np.empty((vocab_size, bytes_per_row(dim)), dtype=np.uint8)
    for i in range(vocab_size):
        rows[i] = _pack_row(codes[i])

    scales = alpha.astype(np.float16).view(np.uint8)
    pad = (-len(scales)) % 8
    if pad:
        scales = np.concatenate([scales, np.zeros(pad, dtype=np.uint8)])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        header = struct.pack("<8sIHf", MAGIC, vocab_size, dim, float(alpha.mean()))
        f.write(header + b"\x00" * (HEADER_SIZE - len(header)))
        f.write(scales)
        f.write(rows)
    return float(alpha.mean())


class OffloadedEmbedding:
    """Memory-mapped, row-level lookup into an offloaded ternary embedding."""

    def __init__(self, path: str):
        with open(path, "rb") as f:
            header = f.read(HEADER_SIZE)
        magic, vocab_size, dim, _alpha = struct.unpack("<8sIHf", header[:18])
        if magic != MAGIC:
            raise ValueError(f"Bad embedding file magic in {path} (v2 erwartet)")
        self.vocab_size = vocab_size
        self.dim = dim
        self._row_bytes = bytes_per_row(dim)
        # Ganze Datei ab Offset 0 mappen (Windows: Offset muss 64KB-aligned sein)
        # und Header/Scales als Views abschneiden - bleibt echtes Memory-Mapping.
        whole = np.memmap(path, dtype=np.uint8, mode="r")
        self._whole = whole
        n_scale_bytes = ((vocab_size * 2) + 7) // 8 * 8
        self._scales = whole[HEADER_SIZE:HEADER_SIZE + vocab_size * 2] \
            .view(np.float16)
        rows_start = HEADER_SIZE + n_scale_bytes
        self._mm = whole[rows_start:].reshape(vocab_size, self._row_bytes)
        # I/O statistics (consumed by the calculator simulator)
        self.lookups = 0
        self.bytes_read = 0

    def lookup(self, token_id: int) -> np.ndarray:
        """Fetch one embedding row from 'disk'. Returns float32 (dim,)."""
        self.lookups += 1
        self.bytes_read += self._row_bytes + 2   # Zeile + ihr Alpha
        codes = _unpack_row(self._mm[int(token_id)], self.dim)
        return (codes.astype(np.float32)) * float(self._scales[int(token_id)])

    def close(self):
        self._whole._mmap.close()

    def lookup_batch(self, ids) -> np.ndarray:
        return np.stack([self.lookup(int(i)) for i in ids])

    @property
    def file_size_bytes(self) -> int:
        return self._whole.nbytes
