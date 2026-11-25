from pathlib import Path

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


def secpo_loss(
    policy_chosen_logp,
    policy_rejected_logp,
    reference_chosen_logp,
    reference_rejected_logp,
    beta=0.1,
):
    """
    Compute the SecPO preference loss.

    Policy log probabilities are computed on attacked prompts.
    Reference log probabilities are computed on clean prompts.
    """

    policy_logratio = policy_chosen_logp - policy_rejected_logp

    reference_logratio = reference_chosen_logp - reference_rejected_logp

    logits = beta * (policy_logratio - reference_logratio)

    return -F.logsigmoid(logits).mean()


def save_checkpoint(model, optimizer, step, checkpoint_path):
    """Save trainable parameters and optimizer state."""

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Save only the security experts and routers,
    # not the ~7.9B frozen pretrained parameters.
    trainable_state = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    checkpoint = {
        "step": step,
        "model": trainable_state,
        "optimizer": optimizer.state_dict(),
    }

    torch.save(checkpoint, checkpoint_path)

    print(f"Checkpoint saved at step {step}: {checkpoint_path}")


def load_checkpoint(model, optimizer, checkpoint_path):
    """Restore security parameters, optimizer state, and training step."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    saved_params = checkpoint["model"]

    # Identify the trainable parameters in the current model.
    trainable_params = {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }

    # Make sure the checkpoint matches our architecture.
    if set(saved_params) != set(trainable_params):
        raise ValueError("Checkpoint parameters do not match the current model.")

    # Restore security experts and routers.
    with torch.no_grad():
        for name, param in trainable_params.items():
            param.copy_(saved_params[name])

    # Restore optimizer state (including AdamW momentum).
    optimizer.load_state_dict(checkpoint["optimizer"])

    step = checkpoint["step"]

    print(f"Checkpoint loaded from step {step}")

    return step
