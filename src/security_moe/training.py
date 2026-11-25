import torch
import torch.nn.functional as F


def response_logprob(model, input_ids, attention_mask, response_mask):
    """
    Compute the summed log probability of response tokens.

    Args:
        model: Ling language model.
        input_ids: [batch_size, seq_len]
        attention_mask: [batch_size, seq_len], 1 for valid tokens.
        response_mask: [batch_size, seq_len], 1 for response tokens.

    Returns:
        Tensor of shape [batch_size] containing response log probabilities.
    """
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )

    # Logits at position t predict the token at position t+1.
    logits = outputs.logits[:, :-1, :].float()
    targets = input_ids[:, 1:]

    # Compute log probabilities for the actual next tokens.
    token_logprobs = F.log_softmax(logits, dim=-1)
    token_logprobs = torch.gather(
        token_logprobs,
        dim=-1,
        index=targets.unsqueeze(-1),
    ).squeeze(-1)

    # Exclude prompt tokens and padding.
    mask = response_mask[:, 1:] * attention_mask[:, 1:]

    return (token_logprobs * mask).sum(dim=-1)
