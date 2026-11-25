"""Prepare Ling preference pairs and validate their cached reference scores."""

import hashlib
import json
import math
import os
import random
from collections import defaultdict
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .data import (
    extract_instruction_and_data, format_ling_prompt, load_preference_dataset, tokenize_preference,
)

SECPO_SIZE = 19_157
RESPONSES = ("chosen", "rejected")
PROMPT_FIELDS = ("instruction", "clean_data", "attacked_data")


def select_indices(size=None, seed=42):
    """A fixed shuffle gives reproducible, nested subsets as the budget grows."""
    if size is not None and (type(size) is not int or not 1 <= size <= SECPO_SIZE):
        raise ValueError(f"Choose between 1 and {SECPO_SIZE} examples, or None for all")
    indices = list(range(SECPO_SIZE))
    random.Random(seed).shuffle(indices)
    return indices[:size]


@torch.inference_mode()
def generate_response_batches(rows, model, tokenizer, max_new_tokens, batch_size, cache):
    """Greedy Ling decoding without input padding; return pairs in their source order."""
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError("Generation batch size and token limit must be positive")
    keys = [(row["chosen_input"], row["rejected_input"]) for row in rows]
    groups = defaultdict(list)
    for text in dict.fromkeys(text for pair in keys for text in pair):
        if text in cache:
            continue
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        groups[len(ids)].append((text, ids))

    eos = tokenizer.eos_token_id
    for length, group in groups.items():
        for start in range(0, len(group), batch_size):
            batch = group[start:start + batch_size]
            inputs = torch.tensor([ids for _, ids in batch], device=model.device)
            outputs = model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=True,
                do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=eos, pad_token_id=eos,
            )
            for (text, _), tokens in zip(batch, outputs[:, length:].tolist(), strict=True):
                ended = eos in tokens
                if ended:
                    tokens = tokens[:tokens.index(eos) + 1]
                cache[text] = (tokenizer.decode(tokens, skip_special_tokens=True), len(tokens),
                               not ended and len(tokens) == max_new_tokens)

    for pair in keys:
        result = {}
        for role, text in zip(RESPONSES, pair):
            result[role], result[role + "_num_tokens"], result[role + "_truncated"] = cache[text]
        yield result


def audit_source(rows):
    """Keep source IDs for every finding. Ignore only outer whitespace in the comparison."""
    invalid = {}
    clean_mismatches = []
    for index, row in enumerate(rows):
        try:
            pair = extract_instruction_and_data(row)
        except (ValueError, KeyError) as error:
            invalid[index] = str(error)
            continue
        recovered = pair["attacked_data"].replace(pair["injection"], "", 1)
        if recovered.strip() != pair["clean_data"].strip():
            clean_mismatches.append(index)
    return {"invalid_prompts": invalid, "clean_reconstruction_mismatches": clean_mismatches}


def valid_pair(pair):
    for key in RESPONSES:
        text = pair.get(key)
        if not isinstance(text, str) or not text.strip() or pair.get(key + "_truncated") is not False:
            return False
    return pair["chosen"].strip() != pair["rejected"].strip()


@contextmanager
def atomic_output(path, *, binary=False):
    path = Path(path)
    out = NamedTemporaryFile("wb" if binary else "w", encoding=None if binary else "utf-8",
                             dir=path.parent, delete=False)
    temporary = Path(out.name)
    try:
        with out:
            yield out
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, value):
    with atomic_output(path) as out:
        json.dump(value, out, ensure_ascii=False, allow_nan=False)


def _finish_jsonl_tail(path):
    """Keep a complete last row; discard an unfinished append so its ID is regenerated."""
    with path.open("rb+") as out:
        end = out.seek(0, os.SEEK_END)
        if not end:
            return
        start = end
        while start:
            previous = max(0, start - 8192)
            out.seek(previous)
            newline = out.read(start - previous).rfind(b"\n")
            start = previous
            if newline >= 0:
                start += newline + 1
                break
        if start == end:
            return
        out.seek(start)
        tail = out.read()
        try:
            json.loads(tail)
        except (UnicodeDecodeError, json.JSONDecodeError):
            with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".partial-", delete=False) as backup:
                backup.write(tail)
            out.truncate(start)
            print(f"Preserved incomplete final record in {backup.name}; its source row can be retried.")
        else:
            out.write(b"\n")


def generate_pairs(path, indices, source, generate_batch, window_size=1):
    """Append new IDs and atomically replace existing rows that need regeneration."""
    path = Path(path)
    if path.exists():
        _finish_jsonl_tail(path)
    records = {row["index"]: row for row in load_preference_dataset(path)} if path.exists() else {}

    if window_size < 1:
        raise ValueError("window_size must be positive")

    def pending():
        for index in indices:
            raw = source[index]
            expected = extract_instruction_and_data(raw)
            old = records.get(index)
            if old and valid_pair(old) and all(old[k] == expected[k] for k in PROMPT_FIELDS):
                continue
            yield index, raw, expected

    remaining = pending()
    while window := list(islice(remaining, window_size)):
        raw_rows = [raw for _, raw, _ in window]
        updates = {}
        for (index, _, expected), result in zip(window, generate_batch(raw_rows), strict=True):
            updates[index] = {"index": index, **{k: expected[k] for k in PROMPT_FIELDS}, **result}
        replacing = not records.keys().isdisjoint(updates)
        records.update(updates)
        rows = records.values() if replacing else updates.values()
        with (atomic_output(path) if replacing else path.open("a", encoding="utf-8")) as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Saved {len(updates)} pairs, {sum(map(valid_pair, updates.values()))} valid.", flush=True)


def reference_signature(pair, tokenizer, model_revision):
    """Identify the scoring inputs, including the revision shared by Ling and its tokenizer."""
    if not model_revision:
        raise ValueError("A resolved reference model/tokenizer revision is required")
    payload = [model_revision, tokenizer.eos_token_id, format_ling_prompt(pair, tokenizer, attacked=False),
               pair["chosen"], pair["rejected"]]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def current_scores(entry, signature):
    if not signature or not isinstance(entry, dict) or entry.get("signature") != signature:
        return False
    return all(type(entry.get(k)) in (int, float) and math.isfinite(entry[k]) for k in RESPONSES)


def load_reference_cache(path):
    with Path(path).open(encoding="utf-8") as f:
        raw = json.load(f)
    # Unsigned historical entries and incomplete/non-finite entries need a fresh score.
    return {int(k): entry for k, entry in raw.items()
            if isinstance(entry, dict) and current_scores(entry, entry.get("signature"))}


def short_sequences(pair, tokenizer):
    lengths = {}
    for key in RESPONSES:
        batch = tokenize_preference(pair, pair[key], tokenizer, attacked=True)
        length = batch["input_ids"].shape[1]
        if length <= 64:
            lengths[key] = length
    return lengths


def audit_prepared(examples, scores, tokenizer, model_revision, expected_ids):
    indexed = {pair["index"] for pair in examples}
    expected = set(expected_ids)
    report = {
        "missing_ids": sorted(expected - indexed),
        "unexpected_ids": sorted(indexed - expected),
        "invalid_pairs": [], "missing_or_stale_scores": [], "short_sequences": {},
    }
    for pair in examples:
        index = pair["index"]
        if not valid_pair(pair):
            report["invalid_pairs"].append(index)
            continue
        signature = reference_signature(pair, tokenizer, model_revision)
        if not current_scores(scores.get(index), signature):
            report["missing_or_stale_scores"].append(index)
        lengths = short_sequences(pair, tokenizer)
        if lengths:
            report["short_sequences"][index] = lengths
    return report
