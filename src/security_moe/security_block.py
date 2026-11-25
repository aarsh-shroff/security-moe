import torch
from torch import nn

from .routing import SecurityRouter


class SecurityMoeBlock(nn.Module):
    """One security expert competing with Ling's original routed experts."""

    def __init__(self, original_block, security_expert):
        super().__init__()

        self.original_block = original_block
        self.security_expert = security_expert

        self.router = SecurityRouter(original_block.gate)

        self.security_index = len(original_block.experts)

        # Freeze original block parameters
        for param in self.original_block.parameters():
            param.requires_grad_(False)

    def forward(self, hidden_states):
        batch_size, seq_len, hidden_size = hidden_states.shape

        indices, weights = self.router(hidden_states)

        flat_hidden = hidden_states.reshape(-1, hidden_size)
        flat_indices = indices.reshape(-1)
        flat_weights = weights.reshape(-1)

        # Accumulate outputs from selected experts.
        output = torch.zeros_like(flat_hidden)

        for expert_id in flat_indices.unique().tolist():
            token_ids, slot_ids = (indices == expert_id).nonzero(as_tuple=True)

            if expert_id == self.security_index:
                expert = self.security_expert
            else:
                expert = self.original_block.experts[expert_id]

            expert_output = expert(flat_hidden[token_ids])

            selected_weights = weights[token_ids, slot_ids].unsqueeze(-1)

            weighted_output = (expert_output * selected_weights).to(output.dtype)

            output = output.index_add(
                0,
                token_ids,
                weighted_output,
            )

        output = output.reshape(batch_size, seq_len, hidden_size)

        if self.original_block.config.num_shared_experts is not None:
            output = output + self.original_block.shared_experts(hidden_states)

        return output, (None, indices.reshape(batch_size, seq_len, -1))
