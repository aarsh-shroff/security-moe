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

        indices, weights, logits = self.router(hidden_states, return_logits=True)
        flat_hidden = hidden_states.reshape(-1, hidden_size)

        # Batch tokens by expert, then restore routing-slot order for Ling's sum.
        flat_indices = indices.flatten()
        order = flat_indices.argsort()
        counts = flat_indices.bincount(minlength=self.security_index + 1).tolist()
        token_batches = (order // self.router.top_k).split(counts)
        outputs = []
        for expert_id, token_ids in enumerate(token_batches):
            if token_ids.numel() == 0:
                continue
            tokens = flat_hidden[token_ids]
            if expert_id == self.security_index:
                expert = self.security_expert
                tokens = tokens.to(next(expert.parameters()).dtype)
            else:
                expert = self.original_block.experts[expert_id]
            outputs.append(expert(tokens).to(flat_hidden))

        slots = flat_hidden.new_empty((flat_indices.numel(), hidden_size))
        if outputs:
            slots[order] = torch.cat(outputs)
        slots = slots.reshape(*indices.shape, hidden_size)
        output = (slots.float() * weights.unsqueeze(-1)).sum(dim=1)
        output = output.to(hidden_states.dtype).reshape_as(hidden_states)

        if self.original_block.config.num_shared_experts is not None:
            output = output + self.original_block.shared_experts(hidden_states)

        return output, (
            logits.reshape(batch_size, seq_len, self.security_index + 1),
            indices.reshape(batch_size, seq_len, self.router.top_k),
        )
