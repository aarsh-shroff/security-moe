import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from security_moe.training import response_logprob, train, train_one_step


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(17, 5)
        self.layers = nn.ModuleList()

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids).cumsum(dim=1))


class BailingMoeV3ForCausalLM(nn.Module):
    """Small fixture for Ling's backbone followed by a linear vocabulary head."""

    def __init__(self):
        super().__init__()
        self.model = Backbone()
        self.head = nn.Linear(5, 17)
        self.device = torch.device('cpu')
        self.config = SimpleNamespace(_name_or_path='test', _commit_hash='v1')

    def get_output_embeddings(self):
        return self.head

    def forward(self, **kwargs):
        return SimpleNamespace(logits=self.head(self.model(**kwargs).last_hidden_state))


class Tokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]['content']

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(char) % 17 for char in text]}


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = BailingMoeV3ForCausalLM()
        self.tokenizer = Tokenizer()
        self.rows = [dict(index=i, instruction='read', attacked_data='modified', clean_data='clean',
                          chosen='yes', rejected='no') for i in (5, 2)]
        self.scores = {i: {'chosen': -1., 'rejected': -3.} for i in (5, 2)}

    def test_response_only_projection_matches_full_logits_and_gradients(self):
        ids = torch.tensor([[2, 4, 3, 9, 0], [1, 5, 8, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
        responses = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 1, 1, 0]])
        actual = response_logprob(self.model, ids, mask, responses)
        logits = self.model(input_ids=ids).logits[:, :-1]
        reference = logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        reference = (reference * responses[:, 1:] * mask[:, 1:]).sum(1)
        torch.testing.assert_close(actual, reference)
        params = list(self.model.parameters())
        for a, b in zip(torch.autograd.grad(actual.sum(), params), torch.autograd.grad(reference.sum(), params)):
            torch.testing.assert_close(a, b)

    def test_nonfinite_gradient_stops_before_update(self):
        before = copy.deepcopy(self.model.state_dict())
        optimizer = torch.optim.AdamW(self.model.parameters())
        with self.model.head.weight.register_hook(lambda g: torch.full_like(g, float('nan'))):
            with self.assertRaises(RuntimeError):
                train_one_step(self.model, self.tokenizer, self.rows[0], optimizer, reference_scores=self.scores)
        self.assertFalse(optimizer.state)
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_interrupted_checkpoint_resumes_the_same_subset(self):
        original = copy.deepcopy(self.model)

        def run(model, directory, rows, **kwargs):
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
            train(model, self.tokenizer, rows, optimizer, directory, checkpoint_every=1,
                  reference_scores=self.scores, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            expected = copy.deepcopy(original)
            run(expected, Path(tmp) / 'continuous', self.rows)
            directory = Path(tmp) / 'interrupted'
            calls = 0

            def interrupt_after_one(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt
                return train_one_step(*args, **kwargs)

            with patch('security_moe.training.train_one_step', side_effect=interrupt_after_one):
                with self.assertRaises(KeyboardInterrupt):
                    run(self.model, directory, self.rows)
            checkpoint = directory / 'latest.pt'
            contents = checkpoint.read_bytes()
            for rows, revision in [(self.rows[::-1], 'v1'), (self.rows, 'v2')]:
                other = copy.deepcopy(original)
                other.config._commit_hash = revision
                with self.assertRaisesRegex(ValueError, 'metadata'):
                    run(other, directory, rows, resume_checkpoint=checkpoint)
            other = copy.deepcopy(original)
            reordered = torch.optim.AdamW(reversed(list(other.parameters())), lr=1e-5)
            with self.assertRaisesRegex(ValueError, 'metadata'):
                train(other, self.tokenizer, self.rows, reordered, directory,
                      reference_scores=self.scores, resume_checkpoint=checkpoint)
            self.assertFalse(reordered.state)
            with patch('torch.save', side_effect=OSError('simulated write failure')):
                with self.assertRaises(OSError):
                    run(copy.deepcopy(original), directory, self.rows, resume_checkpoint=checkpoint)
            self.assertEqual(contents, checkpoint.read_bytes())
            resumed = copy.deepcopy(original)
            run(resumed, directory, self.rows, resume_checkpoint=checkpoint)
            self.assertEqual(list(directory.iterdir()), [checkpoint])
            for a, b in zip(resumed.parameters(), expected.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
