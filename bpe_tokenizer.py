"""Provided byte-level BPE tokenizer for the HW8 instructor release.

No external tokenizer dependency. IDs 0..255 are bytes; subsequent IDs are
learned merges. The simple byte regex is fixed (not GPT-2's exact pretokenizer).
"""
from collections import Counter
from functools import lru_cache
import re

VOCAB_SIZE = 512
ENCODING = "hw8-byte-bpe-ascii-chunks-v1"
_CHUNKS = re.compile(rb" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def _merge(ids, pair, new_id):
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return tuple(result)


def train_bpe(raw: bytes, vocab_size: int = VOCAB_SIZE) -> dict:
    """Learn the most frequent adjacent pair repeatedly, from train bytes only."""
    if vocab_size < 256:
        raise ValueError("BPE needs all 256 base bytes.")
    frequencies = Counter(match.group() for match in _CHUNKS.finditer(raw))
    words = Counter({tuple(chunk): count for chunk, count in frequencies.items()})
    merges = []
    for new_id in range(256, vocab_size):
        counts = Counter()
        for word, freq in words.items():
            for pair in zip(word, word[1:]):
                counts[pair] += freq
        if not counts:
            raise ValueError("Not enough distinct merge steps for the requested vocabulary.")
        # Explicit deterministic tie-break, independent of hash iteration order.
        pair = min(counts, key=lambda p: (-counts[p], p))
        merged_words = Counter()
        for word, freq in words.items():
            merged_words[_merge(word, pair, new_id)] += freq
        words = merged_words
        merges.append(list(pair))
    return {"name": "bpe", "encoding": ENCODING, "vocab_size": vocab_size,
            "merges": merges, "unit": "subword"}


@lru_cache(maxsize=8)
def _tables(merges):
    vocab = [bytes([i]) for i in range(256)]
    ranks = {}
    for pair in merges:
        if len(pair) != 2 or any(type(x) is not int or not 0 <= x < len(vocab) for x in pair):
            raise ValueError("Invalid BPE merge.")
        if pair in ranks:
            raise ValueError("Duplicate BPE merge.")
        ranks[pair] = len(vocab)
        vocab.append(vocab[pair[0]] + vocab[pair[1]])
    return ranks, tuple(vocab)


def _checked_tables(tokenizer):
    if tokenizer.get("name") != "bpe" or tokenizer.get("encoding") != ENCODING:
        raise ValueError("Unsupported BPE tokenizer.")
    merges = tuple(tuple(pair) for pair in tokenizer["merges"])
    if tokenizer["vocab_size"] != 256 + len(merges):
        raise ValueError("Vocabulary size and merge count do not match.")
    return _tables(merges)


def encode_bytes(raw: bytes, tokenizer: dict) -> list[int]:
    ranks, _ = _checked_tables(tokenizer)

    @lru_cache(maxsize=65536)
    def encode_chunk(chunk):
        ids = tuple(chunk)
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: ranks.get(p, float("inf")))
            if pair not in ranks:
                break
            ids = _merge(ids, pair, ranks[pair])
        return ids

    result = []
    for match in _CHUNKS.finditer(raw):
        result.extend(encode_chunk(match.group()))
    return result


def token_bytes(token_id: int, tokenizer: dict) -> bytes:
    _, vocab = _checked_tables(tokenizer)
    if not 0 <= token_id < len(vocab):
        raise ValueError("Token ID outside vocabulary.")
    return vocab[token_id]


def decode_bytes(ids: list[int], tokenizer: dict) -> bytes:
    _, vocab = _checked_tables(tokenizer)
    if any(not 0 <= i < len(vocab) for i in ids):
        raise ValueError("Token ID outside vocabulary.")
    return b"".join(vocab[i] for i in ids)
