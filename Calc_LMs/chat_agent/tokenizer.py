"""Demo tokenizer for the chat agent (NOT the final 32k BPE tokenizer).

The final model uses a 32.000-token BPE input vocabulary and a ~1.500-token
output vocabulary. No BPE tokenizer is trained yet, so this module provides a
deterministic placeholder:

- Special tokens occupy the low ids (0-5) so they are inside the small
  output vocabulary (identity mapping: output_id -> input_id).
- Ids 6..31999 map to deterministic synthetic words (seeded syllable combos),
  so every id can be decoded.
- Encoding uses the synthetic word if it exists, otherwise a stable FNV-1a
  hash of the word. Decoding always works (synthetic vocabulary is complete).

Replace with a real 32k BPE tokenizer once trained (see Calc_LMs/*/train_tokenizer.py).
"""

from __future__ import annotations

import random
from typing import List, Sequence

PAD = 0
BOS = 1
EOS = 2
USER = 3
ASSISTANT = 4
NL = 5
WORD_START = 6

SPECIAL_STRINGS = {
    PAD: "<pad>",
    BOS: "<bos>",
    EOS: "<eos>",
    USER: "<user>",
    ASSISTANT: "<assistant>",
    NL: "<nl>",
}

SPECIAL_PRINT = {
    BOS: "",
    EOS: "",
    USER: "",
    ASSISTANT: "",
    NL: "\n",
}


def _fnv1a(text: str) -> int:
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


_SYLLABLES = [
    "ba", "be", "bi", "bo", "bu", "da", "de", "do", "du", "fa", "fe", "fi",
    "fo", "ga", "ge", "gi", "go", "gu", "ka", "ke", "ki", "ko", "ku", "la",
    "le", "li", "lo", "lu", "ma", "me", "mi", "mo", "mu", "na", "ne", "ni",
    "no", "nu", "pa", "pe", "pi", "po", "pu", "ra", "re", "ri", "ro", "ru",
    "sa", "se", "si", "so", "su", "ta", "te", "ti", "to", "tu", "va", "ve",
    "vi", "vo", "vu", "za", "ze", "zi", "zo", "zu",
]


def build_synthetic_vocab(vocab_size: int) -> List[str]:
    """Deterministic list of (vocab_size - WORD_START) synthetic words."""
    need = vocab_size - WORD_START
    rng = random.Random(42)
    words = set()
    while len(words) < need:
        words.add("".join(rng.choice(_SYLLABLES) for _ in range(rng.randint(1, 3))))
    return sorted(words)


class ChatTokenizer:
    """Deterministic demo tokenizer. 32k input vocab, output vocab is a
    prefix subset of the input vocab (identity id mapping)."""

    def __init__(self, vocab_size: int = 32000):
        self.vocab_size = vocab_size
        self.id_to_word = build_synthetic_vocab(vocab_size)
        self.word_to_id = {w: WORD_START + i for i, w in enumerate(self.id_to_word)}

    # -- encoding -----------------------------------------------------------
    def encode_word(self, word: str) -> int:
        word = word.lower()
        wid = self.word_to_id.get(word)
        if wid is not None:
            return wid
        return WORD_START + _fnv1a(word) % (self.vocab_size - WORD_START)

    def encode_chat(self, user_text: str, max_len: int = 512) -> List[int]:
        ids = [BOS, USER]
        for raw in user_text.split():
            w = "".join(ch for ch in raw.lower() if ch.isalnum() or ch in ".,?!-")
            if w:
                ids.append(self.encode_word(w))
        ids += [NL, ASSISTANT]
        return ids[-max_len:]

    # -- decoding -----------------------------------------------------------
    def decode(self, ids: Sequence[int]) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i in SPECIAL_PRINT:
                out.append(SPECIAL_PRINT[i])
            elif WORD_START <= i < self.vocab_size:
                out.append(self.id_to_word[i - WORD_START])
        return "".join(out) if out else ""

    @staticmethod
    def is_eos(token_id: int) -> bool:
        return token_id == EOS


def load_output_tokenizer(path: str, output_vocab_size: int = 8192):
    """Restrict BPE merges, not text: every training target remains emit-able.

    IDs in the prefix are unchanged. The unused input embedding rows remain
    available for a future explicitly trained asymmetric tokenization scheme.
    """
    import json
    from tokenizers import Tokenizer, pre_tokenizers
    tok = Tokenizer.from_file(path)
    spec = json.loads(tok.to_str())
    model = spec['model']
    if model['type'] != 'BPE':
        raise ValueError('Output-compatible tokenization requires ByteLevel BPE')
    vocab = {s: i for s, i in model['vocab'].items() if i < output_vocab_size}
    if any(ch not in vocab for ch in pre_tokenizers.ByteLevel.alphabet()):
        raise ValueError('All 256 byte tokens must fit the output vocabulary')
    for i, s in SPECIAL_STRINGS.items():
        if vocab.get(s) != i:
            raise ValueError(f'Invalid special token ID: {s}')
    merges = []
    for merge in model['merges']:
        a, b = merge.split(' ') if isinstance(merge, str) else merge
        if a in vocab and b in vocab and a + b in vocab:
            merges.append(merge)
    model['vocab'], model['merges'] = vocab, merges
    spec['added_tokens'] = [t for t in spec['added_tokens'] if t['id'] < output_vocab_size]
    return Tokenizer.from_str(json.dumps(spec))


class BPETokenizer:
    """32k BPE-Tokenizer (trainiert via tokenizer_train.py, HF `tokenizers`).
    Gleiche Schnittstelle wie ChatTokenizer: encode_chat / decode / is_eos.
    Specials: <pad>=0 <bos>=1 <eos>=2 <user>=3 <assistant>=4 <nl>=5."""

    def __init__(self, path: str, output_vocab_size: int = 8192):
        self.tok = load_output_tokenizer(path, output_vocab_size)
        self.vocab_size = self.tok.get_vocab_size()

    def encode_chat(self, user_text: str, max_len: int = 512):
        ids = self.tok.encode(user_text).ids
        out = [BOS, USER] + ids + [NL, ASSISTANT]
        return out[-max_len:]

    def decode(self, ids) -> str:
        parts, run = [], []
        for value in ids:
            i = int(value)
            if i == NL:
                parts.append(self.tok.decode(run))
                run = []
                parts.append('\n')
            elif i not in (PAD, BOS, EOS, USER, ASSISTANT):
                run.append(i)
        parts.append(self.tok.decode(run))
        return ''.join(parts)

    @staticmethod
    def is_eos(token_id: int) -> bool:
        return token_id == EOS
