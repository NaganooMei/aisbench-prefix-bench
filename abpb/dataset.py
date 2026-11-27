"""Prefix-cache dataset construction.

Each request is ``shared prefix + N unique tokens + random suffix``.  Corpus selection follows aisbench_auto_tools_prefix. Actual reuse is measured
from server counters.
"""

from __future__ import annotations

import json
import os
import random
import hashlib
from pathlib import Path
from dataclasses import dataclass

from .config import UNIQUE_TOKENS, Case


class DatasetError(RuntimeError):
    pass


class _TokenLengthError(DatasetError):
    def __init__(self, target: int, actual: int):
        super().__init__(f"expected {target} tokens, got {actual} after tokenization")


def load_tokenizer(model_path: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise DatasetError("transformers is required to build datasets") from exc
    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


def load_corpus(path: str) -> list[str]:
    """Read filler text: one JSONL ``{"question": ...}`` per line, or plain text."""
    if not os.path.exists(path):
        raise DatasetError(f"corpus not found: {path}")
    texts = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    texts.append(str(json.loads(line)["question"]))
                    continue
                except (ValueError, KeyError):
                    pass
            texts.append(line)
    if not texts:
        raise DatasetError(f"corpus is empty: {path}")
    return texts


def _decode_at_length(tokenizer, tokens: list[int], length: int) -> tuple[str, list[int]]:
    repeats, tail = divmod(length, len(tokens))
    decoded = tokenizer.decode(
        tokens * repeats + tokens[:tail], skip_special_tokens=True
    )
    return decoded, tokenizer.encode(decoded, add_special_tokens=False)


def _fit_tokens(tokenizer, text: str, target: int) -> tuple[str, list[int]]:
    if target <= 0:
        return "", []
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens:
        raise _TokenLengthError(target, 0)

    decoded, recoded = _decode_at_length(tokenizer, tokens, target)
    if len(recoded) == target:
        return decoded, recoded
    if len(tokens) == target:
        # The source text already satisfies the length without a round trip.
        return text, tokens
    if recoded:
        normalized, normalized_ids = _decode_at_length(tokenizer, recoded, target)
        if len(normalized_ids) == target:
            return normalized, normalized_ids

    # Compensate for tokens gained or lost when decoding the source token IDs.
    length = target
    tried = {target}
    for _ in range(2):
        length += target - len(recoded)
        if length <= 0 or length in tried:
            break
        tried.add(length)
        decoded, recoded = _decode_at_length(tokenizer, tokens, length)
        if len(recoded) == target:
            return decoded, recoded
    raise _TokenLengthError(target, len(recoded))


def fit_tokens(tokenizer, text: str, target: int) -> str:
    """Return text that re-encodes to exactly ``target`` tokens, or raise."""
    return _fit_tokens(tokenizer, text, target)[0]


def _unique_token_text(
    tokenizer, rng: random.Random, count: int, vocab_size: int
) -> str:
    picked: list[int] = []
    seen: set[int] = set()
    for _ in range(count):
        for _attempt in range(200):
            token_id = rng.randrange(vocab_size)
            if token_id in seen:
                continue
            piece = tokenizer.decode([token_id], skip_special_tokens=True)
            if not piece.strip():
                continue
            if tokenizer.encode(piece, add_special_tokens=False) != [token_id]:
                continue
            picked.append(token_id)
            seen.add(token_id)
            break
        else:
            raise DatasetError("could not sample enough unique tokens")
    return tokenizer.decode(picked, skip_special_tokens=True)


@dataclass
class CaseDataset:
    prefix_rows: list[str]
    full_rows: list[str]
    prefix_tokens: int
    suffix_tokens: int
    seed: int
    expected_hbm_tokens: int | None = None


class PrefixPicker:
    """Select unused corpus rows, as DataPicker(prefix_flag=1) does upstream."""

    def __init__(self, corpus, history=None):
        self.corpus = corpus
        self.history = Path(history) if history else None
        self.digest = hashlib.sha256(json.dumps(corpus).encode()).hexdigest()
        self.used = set()
        if self.history and self.history.exists():
            state = json.loads(self.history.read_text(encoding="utf-8"))
            if state.get("corpus") == self.digest:
                self.used = set(state["picked_ids"])

    def candidates(self, rng):
        remaining = [
            index for index in range(len(self.corpus)) if index not in self.used
        ]
        while remaining:
            index = remaining.pop(rng.randrange(len(remaining)))
            yield index, self.corpus[index]

    def remember(self, indices):
        used = self.used.union(indices)
        if self.history:
            self.history.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.history.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(dict(corpus=self.digest, picked_ids=sorted(used))),
                encoding="utf-8",
            )
            temporary.replace(self.history)
        self.used = used


def _select_prefixes(tokenizer, picker, rng, target, count):
    selected = []
    seen = set()
    indices = []
    last_mismatch = None
    skipped = 0
    for index, text in picker.candidates(rng):
        try:
            prefix = fit_tokens(tokenizer, text, target)
        except _TokenLengthError as exc:
            last_mismatch = str(exc)
            skipped += 1
            continue
        if prefix in seen:
            skipped += 1
            continue
        selected.append(prefix)
        seen.add(prefix)
        indices.append(index)
        if len(selected) == count:
            return selected, indices
    detail = f" Last length mismatch: {last_mismatch}." if last_mismatch else ""
    raise DatasetError(
        f"Need {count} distinct unused prefixes of {target} tokens, found "
        f"{len(selected)}. Skipped {skipped} rows with invalid lengths or duplicate "
        f"prefixes.{detail} Supply a larger corpus or clear picked_ids after clearing "
        "server caches."
    )


def build_dataset(tokenizer, corpus, case, block_tokens, seed, mode=None, picker=None):
    if not corpus:
        raise DatasetError("corpus_path must contain GSM8K question rows or plain text")
    mode_name = mode or "hbm"
    prefix_tokens = case.prefix_tokens(block_tokens, mode_name)
    shared = mode_name in ("hbm-shared", "hbm-shared-v4")
    groups = (
        (1 if shared else case.num_requests)
        if mode is not None
        else case.prefix_groups()
    )
    rng = random.Random(seed)
    picker = picker or PrefixPicker(corpus)
    prefixes, prefix_indices = (
        _select_prefixes(tokenizer, picker, rng, prefix_tokens, groups)
        if prefix_tokens
        else ([], [])
    )
    unique_count = min(UNIQUE_TOKENS, case.input_len - prefix_tokens)
    suffix_tokens = case.input_len - prefix_tokens - unique_count
    vocab_size = int(getattr(tokenizer, "vocab_size", 32000) or 32000)
    full_rows = []
    prefix_rows = list(prefixes)
    for index in range(case.num_requests):
        prefix = prefixes[index % groups] if prefixes else ""
        head = tokenizer.encode(prefix, add_special_tokens=False)
        for _ in range(32):
            unique = _unique_token_text(tokenizer, rng, unique_count, vocab_size)
            try:
                suffix = fit_tokens(tokenizer, rng.choice(corpus), suffix_tokens)
                full, actual = _fit_tokens(
                    tokenizer, prefix + unique + suffix, case.input_len
                )
            except _TokenLengthError:
                continue
            if actual[:prefix_tokens] != head:
                continue
            if mode_name == "hbm-shared" and prefix_tokens and index == 0:
                seed_ids = actual[: prefix_tokens + 1]
                seed_text = tokenizer.decode(seed_ids, skip_special_tokens=True)
                if tokenizer.encode(seed_text, add_special_tokens=False) != seed_ids:
                    continue
                prefix_rows[0] = seed_text
            break
        else:
            raise DatasetError(
                "Could not preserve exact input length and seed prefix after tokenization"
            )
        full_rows.append(full)
    if prefix_indices:
        picker.remember(prefix_indices)
    expected = (
        max(0, prefix_tokens - 32) if mode_name in ("v4hbm", "hbm-shared-v4") else None
    )
    return CaseDataset(
        prefix_rows, full_rows, prefix_tokens, suffix_tokens, seed, expected
    )


def write_jsonl(path: str, rows: list[str]) -> None:
    """AISBench gsm8k reader expects `question`/`answer` columns."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(
                json.dumps({"question": row, "answer": "none"}, ensure_ascii=False)
            )
            fh.write("\n")


def write_dataset_dir(directory: str, rows: list[str], name: str = "test.jsonl") -> str:
    path = os.path.join(directory, name)
    write_jsonl(path, rows)
    # GSM8K loads a train split even for 0-shot runs; an empty file satisfies it.
    train = os.path.join(directory, "train.jsonl")
    if not os.path.exists(train):
        write_jsonl(train, [])
    return path
