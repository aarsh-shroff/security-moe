import torch
import torch.nn.functional as F
from torch import nn


class SecurityRouter(nn.Module):
    """Add one trainable security expert to Ling's original router."""

    def __init__(self, original_gate):
        super().__init__()

        self.original_gate = original_gate
        self.num_experts = original_gate.num_experts
        self.top_k = original_gate.top_k

        # Freeze the original router.
        for param in self.original_gate.parameters():
            param.requires_grad_(False)

        # New trainable routing vector for the security expert.
        self.security_weight = nn.Parameter(torch.zeros(1, original_gate.gating_dim))
        self.security_bias = nn.Parameter(torch.tensor(1.0))

    def forward(self, hidden_states):
        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])

        # Original grouped top-8 routing.
        original_indices, _, original_logits = self.original_gate(hidden)

        original_scores = torch.sigmoid(original_logits)

        # Reconstruct the original selection scores, including expert bias.
        original_selection_scores = torch.gather(
            original_scores + self.original_gate.expert_bias,
            dim=1,
            index=original_indices,
        )

        # Score the new security expert.
        security_logits = F.linear(
            hidden.float(),
            self.security_weight.float(),
        )
        security_scores = torch.sigmoid(security_logits + self.security_bias)

        # The security expert is assigned index 128.
        security_indices = torch.full_like(
            original_indices[:, :1],
            self.num_experts,
        )

        candidate_indices = torch.cat([original_indices, security_indices], dim=1)

        candidate_selection_scores = torch.cat(
            [original_selection_scores, security_scores], dim=1
        )

        candidate_weights = torch.cat(
            [
                torch.gather(original_scores, 1, original_indices),
                security_scores,
            ],
            dim=1,
        )

        # Select the best 8 of the 9 candidates.
        _, positions = torch.topk(
            candidate_selection_scores,
            k=self.top_k,
            dim=1,
        )

        selected_indices = torch.gather(candidate_indices, 1, positions)
        selected_weights = torch.gather(candidate_weights, 1, positions)

        selected_weights = selected_weights / (
            selected_weights.sum(dim=-1, keepdim=True) + 1e-20
        )
        selected_weights = selected_weights * self.original_gate.routed_scaling_factor

        return selected_indices, selected_weights
