import unittest
from types import SimpleNamespace

import torch
from torch import nn

from security_moe.model import add_security_experts
from security_moe.routing import SecurityRouter


def make_gate():
    gate = nn.Module()
    gate.num_experts, gate.n_group, gate.topk_group, gate.top_k = 128, 8, 4, 8
    gate.gating_dim, gate.routed_scaling_factor = 2, 2.5
    scores = torch.linspace(0.4, 0.8, 128)
    scores[112:] = 0.01
    scores[127] = 0.99  # The highest-scoring individual is in a losing group.
    reversed_groups = scores.reshape(8, 16).flip(0).flatten()
    gate.weight = nn.Parameter(torch.stack((scores, reversed_groups), dim=1).logit())
    bias = torch.zeros(128)
    bias[26] = 0.43  # Promote this expert's whole group on the first token.
    gate.register_buffer("expert_bias", bias)
    return gate


def make_model():
    model = nn.Module()
    model.model = nn.Module()
    dense, routed = nn.Module(), nn.Module()
    dense.mlp = nn.Linear(2, 2)
    block = routed.mlp = nn.Module()
    block.config = SimpleNamespace(num_shared_experts=1)
    block.gate = make_gate()
    block.experts = nn.ModuleList(nn.Linear(2, 2) for _ in range(128))
    block.shared_experts = nn.Linear(2, 2)
    model.model.layers = nn.ModuleList([dense, routed])
    return model.eval()


class SecurityExpertTests(unittest.TestCase):
    def test_shortlist_and_weights_per_token(self):
        gate = make_gate()
        router = SecurityRouter(gate)
        with torch.no_grad():
            router.security_weight.copy_(torch.tensor([[3., -3.]]))
        ids, weights, logits = router(torch.eye(2), return_logits=True)
        raw = logits.sigmoid().detach()
        corrected = raw[:, :128] + gate.expert_bias
        shortlist = router._shortlist(corrected)

        for token in range(2):
            scores = corrected[token].tolist()
            groups = [list(range(i, i + 16)) for i in range(0, 128, 16)]
            groups.sort(key=lambda g: sum(sorted(scores[i] for i in g)[-2:]), reverse=True)
            eligible = [i for group in groups[:4] for i in group]
            self.assertEqual(sorted(shortlist[token].tolist()), sorted(eligible))
            scores.append(raw[token, 128].item())
            winners = sorted(eligible + [128], key=scores.__getitem__, reverse=True)[:8]
            self.assertEqual(ids[token].tolist(), winners)
            picked = raw[token, winners]
            torch.testing.assert_close(weights[token], picked / picked.sum() * 2.5)
        self.assertNotIn(127, shortlist[0].tolist())
        self.assertIn(16, shortlist[0].tolist())
        self.assertEqual((ids == 128).any(dim=1).tolist(), [True, False])

    def test_reinstall_preserves_trainable_parameters_and_backward(self):
        torch.manual_seed(12)
        model = make_model()
        dense, routed = model.model.layers
        dense_mlp = dense.mlp
        add_security_experts(model)
        block = routed.mlp
        self.assertIs(dense.mlp, dense_mlp)
        self.assertFalse(block.training)
        for new, old in zip(block.security_expert.parameters(), block.original_block.experts[0].parameters()):
            torch.testing.assert_close(new, old)
            self.assertNotEqual(new.data_ptr(), old.data_ptr())

        trainable = [*block.security_expert.parameters(), block.router.security_weight, block.router.security_bias]
        with self.assertRaisesRegex(ValueError, "already installed"):
            add_security_experts(model)
        self.assertEqual({id(p) for p in model.parameters() if p.requires_grad}, set(map(id, trainable)))

        model.train()
        with torch.no_grad():
            block.router.security_weight.copy_(torch.tensor([[3., -3.]]))
        hidden = torch.eye(2).repeat(2, 1).reshape(2, 2, 2).requires_grad_()
        output, (logits, selected) = block(hidden)
        self.assertEqual(logits.shape, (2, 2, 129))
        self.assertEqual(selected.shape, (2, 2, 8))
        output.square().sum().backward()
        for p in trainable:
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.any())
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        self.assertTrue(torch.isfinite(hidden.grad).all() and hidden.grad.any())

    def test_calibration_and_fp32_expert_updates(self):
        model = make_model().to(torch.bfloat16)
        with self.assertRaises(ValueError):
            add_security_experts(model, initial_biases=[])
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        add_security_experts(model, initial_biases=[-3.25])
        block = model.model.layers[1].mlp
        self.assertEqual(block.router.security_bias.item(), -3.25)
        p = next(block.security_expert.parameters())
        self.assertEqual(p.dtype, torch.float32)
        before = p.detach().clone()
        p.grad = torch.ones_like(p)
        torch.optim.AdamW([p], lr=1e-5).step()
        self.assertTrue((p != before).all())

    def test_bfloat16_dispatch_and_shared_expert(self):
        torch.manual_seed(5)
        model = make_model().to(torch.bfloat16)
        add_security_experts(model)
        block = model.model.layers[1].mlp
        hidden = torch.eye(2, dtype=torch.bfloat16).unsqueeze(0)
        with torch.no_grad():
            block.router.security_weight.copy_(torch.tensor([[3., -3.]]))
            output, _ = block(hidden)
            ids, weights = block.router(hidden)
            experts = [*block.original_block.experts, block.security_expert]
            expected = []
            for token, winners, picked in zip(hidden[0], ids, weights):
                slots = torch.stack([experts[i](token.to(experts[i].weight.dtype)).to(token.dtype)
                                     for i in winners.tolist()])
                expected.append((slots.float() * picked[:, None]).sum(0))
            routed = torch.stack(expected).to(hidden.dtype).unsqueeze(0)
            expected_output = routed + block.original_block.shared_experts(hidden)
            torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
