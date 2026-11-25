import torch
import torch.nn.functional as F
from torch import nn


class SecurityRouter(nn.Module):
    """Let the security expert compete after Ling's per-token group selection."""

    def __init__(self, original_gate, initial_bias=1.0):
        super().__init__()
        self.original_gate = original_gate.requires_grad_(False)
        self.num_experts = original_gate.num_experts
        self.top_k = original_gate.top_k
        device = original_gate.weight.device
        self.security_weight = nn.Parameter(
            torch.zeros(1, original_gate.gating_dim, dtype=torch.float32, device=device)
        )
        self.security_bias = nn.Parameter(
            torch.tensor(float(initial_bias), dtype=torch.float32, device=device)
        )

    def _shortlist(self, selection_scores):
        gate = self.original_gate
        group_size = self.num_experts // gate.n_group
        grouped = selection_scores.reshape(-1, gate.n_group, group_size)
        # Ling ranks a group by its two highest bias-corrected scores.
        group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
        groups = group_scores.topk(gate.topk_group, dim=-1, sorted=False).indices
        offsets = torch.arange(group_size, device=groups.device)
        return (groups.unsqueeze(-1) * group_size + offsets).flatten(1)

    def forward(self, hidden_states, *, return_logits=False):
        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        gate = self.original_gate
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            original_logits = F.linear(hidden, gate.weight.float())
            security_logit = F.linear(hidden, self.security_weight.float())
            security_logit = security_logit + self.security_bias.float()

        original_scores = original_logits.sigmoid()
        selection_scores = original_scores + gate.expert_bias
        original_ids = self._shortlist(selection_scores)
        security_score = security_logit.sigmoid()

        # Four groups of 16 original experts plus the ungrouped security expert.
        security_id = torch.full_like(original_ids[:, :1], self.num_experts)
        candidates = torch.cat((original_ids, security_id), dim=1)
        candidate_scores = torch.cat(
            (selection_scores.gather(1, original_ids), security_score), dim=1
        )
        positions = candidate_scores.topk(self.top_k, dim=1).indices
        indices = candidates.gather(1, positions)

        # The pretrained correction biases affect selection only.
        weights = torch.cat((original_scores, security_score), dim=1).gather(1, indices)
        if self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * gate.routed_scaling_factor
        if return_logits:
            return indices, weights, torch.cat((original_logits, security_logit), dim=1)
        return indices, weights
