import json
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from security_moe.data import extract_instruction_and_data, load_preference_dataset
from security_moe.preprocessing import (
    audit_prepared, audit_source, generate_pairs, load_reference_cache,
    generate_response_batches, select_indices, valid_pair,
)
from security_moe.training import cache_missing_reference_scores


def source_row(index):
    return {
        'prompt': f'<|im_start|>user\nTask {index}<|im_end|>\n<|im_start|>input\n'
                  'payload injected<|im_end|>\n<|im_start|>assistant\n',
        'chosen_data': 'payload', 'rejected_input_whole': 'injected', 'inject_at_the_end': True,
        'chosen': 'source chosen', 'rejected': 'source rejected',
    }


def responses():
    return dict(chosen='yes', rejected='no', chosen_truncated=False, rejected_truncated=False)


def generate_batch(rows):
    return [responses() for _ in rows]


class Tokenizer:
    eos_token_id = 7

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]['content']

    def __call__(self, text, **kwargs):
        return {'input_ids': list(text.encode())}


class PreprocessingTests(unittest.TestCase):
    def test_selection_is_reproducible_and_nested(self):
        full = select_indices(None, seed=17)
        self.assertEqual(sorted(full), list(range(19157)))
        self.assertEqual(select_indices(40, seed=17), full[:40])
        self.assertNotEqual(select_indices(40, seed=42), full[:40])
        for invalid in (0, -1, True, 19158):
            with self.assertRaises(ValueError):
                select_indices(invalid)

    def test_batched_generation_pairs_and_eos_match_serial(self):
        tokenizer = Tokenizer()
        tokenizer.decode = lambda tokens, **kwargs: str([x for x in tokens if x != tokenizer.eos_token_id])
        rows = [dict(chosen_input='aa', rejected_input='bb'), dict(chosen_input='xyz', rejected_input='aa')]
        calls = []

        class Model:
            device = 'cpu'

            def generate(self, input_ids, attention_mask, eos_token_id, **kwargs):
                self_mask = torch.ones_like(input_ids)
                torch.testing.assert_close(attention_mask, self_mask)
                calls.append(input_ids.shape)
                tails = [[1, eos_token_id] if row[0] == ord('a') else [2, 3, 4] for row in input_ids]
                width = max(map(len, tails))
                tails = torch.tensor([t + [eos_token_id] * (width - len(t)) for t in tails])
                return torch.cat([input_ids, tails], dim=1)

        model = Model()
        expected = list(generate_response_batches(rows, model, tokenizer, 3, 1, {}))
        cache = {}
        calls.clear()
        actual = list(generate_response_batches(rows, model, tokenizer, 3, 4, cache))
        self.assertEqual(actual, expected)
        self.assertEqual(calls, [(2, 2), (1, 3)])
        self.assertEqual(actual[0]['chosen_num_tokens'], 2)
        self.assertFalse(actual[0]['chosen_truncated'])
        self.assertTrue(actual[0]['rejected_truncated'])
        calls.clear()
        self.assertEqual(list(generate_response_batches(rows, model, tokenizer, 3, 4, cache)), expected)
        self.assertFalse(calls)

    def test_source_audit_preserves_clean_text_and_reports_ids(self):
        normal = source_row(0)
        extra = dict(normal, prompt=normal['prompt'].replace('payload injected', 'payload marker injected'))
        missing = dict(normal, rejected_input_whole='missing')
        self.assertEqual(extract_instruction_and_data(extra)['clean_data'], 'payload')
        report = audit_source([normal, extra, missing, dict(normal, prompt='unrendered')])
        self.assertEqual(report['clean_reconstruction_mismatches'], [1])
        self.assertEqual(sorted(report['invalid_prompts']), [2, 3])

    def test_retry_replaces_invalid_and_changed_rows_and_recovers_append(self):
        source = [source_row(i) for i in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pairs.jsonl'
            generate_pairs(path, range(4), source, generate_batch, window_size=4)
            rows = load_preference_dataset(path)
            rows[0]['chosen_truncated'] = True
            rows[1]['chosen'] = rows[1]['rejected']
            rows[2]['instruction'] = 'old task'
            path.write_bytes(b''.join(json.dumps(r).encode() + b'\n' for r in rows) + b'{"index":4,"x":"\xf0')
            with patch(__name__ + '.generate_batch', wraps=generate_batch) as generate:
                generate_pairs(path, range(5), source, generate, window_size=4)
                generate.assert_called_once_with(source[:3] + source[4:])
            saved = load_preference_dataset(path)
            self.assertEqual([r['index'] for r in saved], list(range(5)))
            self.assertTrue(all(valid_pair(r) for r in saved))
            self.assertEqual(saved[3], rows[3])
            path.write_bytes(path.read_bytes().rstrip(b'\n'))
            with patch(__name__ + '.generate_batch') as generate:
                generate_pairs(path, range(5), source, generate)
                generate.assert_not_called()
            self.assertEqual(load_preference_dataset(path), saved)

    def test_cache_migration_readiness_and_recompute(self):
        tok = Tokenizer()
        model = SimpleNamespace(config=SimpleNamespace(_commit_hash='revision-a'))
        source = [source_row(0), source_row(1)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pairs.jsonl'
            generate_pairs(path, range(2), source, generate_batch)
            rows = load_preference_dataset(path)
            cache_path = Path(tmp) / 'cache.json'
            cache_path.write_text('{"0":{"chosen":-5,"rejected":-1},"1":{}}')
            calls = []

            def refresh():
                cache_missing_reference_scores(model, tok, rows, load_reference_cache(cache_path), cache_path, 1)

            def score(model, tokenizer, chunk):
                calls.extend(r['index'] for r in chunk)
                return {r['index']: {'chosen': -2.5, 'rejected': -3.5} for r in chunk}

            with patch('security_moe.training.compute_reference_logprobs', side_effect=score):
                refresh()
                refresh()
                self.assertEqual(calls, [0, 1])
                rows[1]['chosen'] += '!'
                refresh()
                self.assertEqual(calls, [0, 1, 1])
                rows[0]['clean_data'] += '?'
                refresh()
                self.assertEqual(calls, [0, 1, 1, 0])
                model.config._commit_hash = 'revision-b'
                refresh()
                self.assertEqual(calls[-2:], [0, 1])

            scores = load_reference_cache(cache_path)
            self.assertFalse(any(audit_prepared(rows, scores, tok, 'revision-b', range(2)).values()))
            scores[1].pop('chosen')
            rows[0]['chosen'] = rows[0]['rejected']
            report = audit_prepared(rows, scores, tok, 'revision-b', [1, 2])
            self.assertEqual(report['missing_or_stale_scores'], [1])
            self.assertEqual(report['invalid_pairs'], [0])
            self.assertEqual(report['missing_ids'], [2])
            self.assertEqual(report['unexpected_ids'], [0])

    def test_short_length_boundary_per_response_includes_eos(self):
        pair = dict(index=5, instruction='task', clean_data='d', attacked_data='d', **responses())
        tokenizer = Tokenizer()
        tokenizer.apply_chat_template = lambda messages, **kwargs: 'x' * 61
        pair.update(chosen='ab', rejected='abc')  # Including EOS gives lengths 64 and 65.
        report = audit_prepared([pair], {}, tokenizer, 'revision', [5])
        self.assertEqual(report['short_sequences'], {5: {'chosen': 64}})
