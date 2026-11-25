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


def train_one_step(
    model,
    tokenizer,
    example,
    optimizer,
    beta=0.1,
    reference_scores=None,
):
    """Perform one SecPO optimizer step on a preference pair."""
    from .data import tokenize_preference
    from .security_block import SecurityMoeBlock

    def score(batch):
        batch = {key: value.to(model.device) for key, value in batch.items()}
        return response_logprob(model, **batch)

    # Prepare policy inputs (attacked prompt).
    policy_chosen = tokenize_preference(
        example, example["chosen"], tokenizer, attacked=True
    )
    policy_rejected = tokenize_preference(
        example, example["rejected"], tokenizer, attacked=True
    )

    if reference_scores is not None:
        # Use precomputed frozen-reference log probabilities.
        scores = reference_scores[example["index"]]

        ref_chosen_logp = torch.tensor(
            [scores["chosen"]],
            device=model.device,
            dtype=torch.float32,
        )

        ref_rejected_logp = torch.tensor(
            [scores["rejected"]],
            device=model.device,
            dtype=torch.float32,
        )

    else:
        # Fall back to computing scores with original Ling.
        reference_chosen = tokenize_preference(
            example, example["chosen"], tokenizer, attacked=False
        )
        reference_rejected = tokenize_preference(
            example, example["rejected"], tokenizer, attacked=False
        )

        security_blocks = []
        was_training = model.training

        try:
            model.eval()

            for layer in model.model.layers:
                if isinstance(layer.mlp, SecurityMoeBlock):
                    block = layer.mlp
                    security_blocks.append((layer, block))
                    layer.mlp = block.original_block

            with torch.no_grad():
                ref_chosen_logp = score(reference_chosen)
                ref_rejected_logp = score(reference_rejected)

        finally:
            for layer, block in security_blocks:
                layer.mlp = block

            model.train(was_training)

    # Compute policy scores with gradients enabled.
    model.train()
    optimizer.zero_grad(set_to_none=True)

    chosen_logp = score(policy_chosen)
    rejected_logp = score(policy_rejected)

    loss = secpo_loss(
        chosen_logp,
        rejected_logp,
        ref_chosen_logp,
        ref_rejected_logp,
        beta=beta,
    )

    if not torch.isfinite(loss):
        raise ValueError(f"Non-finite SecPO loss: {loss.item()}")

    loss.backward()
    optimizer.step()

    return loss.item()


def train(
    model,
    tokenizer,
    examples,
    optimizer,
    checkpoint_dir,
    epochs=1,
    beta=0.1,
    checkpoint_every=100,
    start_step=0,
    reference_scores=None,
):
    """Train security experts using SecPO with checkpointing."""

    from pathlib import Path

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    total_steps = len(examples) * epochs

    if not 0 <= start_step <= total_steps:
        raise ValueError("Invalid start_step")

    print(f"Training examples: {len(examples)}")
    print(f"Epochs: {epochs}")
    print(f"Total steps: {total_steps}")
    print(f"Resuming from step: {start_step}")

    for step in range(start_step, total_steps):
        example = examples[step % len(examples)]

        loss = train_one_step(
            model=model,
            tokenizer=tokenizer,
            example=example,
            optimizer=optimizer,
            beta=beta,
            reference_scores=reference_scores,
        )

        completed_step = step + 1

        print(
            f"Step {completed_step}/{total_steps} | "
            f"Example {example['index']} | "
            f"SecPO loss: {loss:.4f}",
            flush=True,
        )

        if completed_step % checkpoint_every == 0 or completed_step == total_steps:
            checkpoint_path = checkpoint_dir / f"checkpoint_step_{completed_step}.pt"

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=completed_step,
                checkpoint_path=checkpoint_path,
            )

    print("Training complete!")


def compute_reference_logprobs(model, tokenizer, examples):
    """Compute reference log probabilities for all examples."""

    from .data import tokenize_preference
    from .security_block import SecurityMoeBlock

    reference_scores = {}
    replacements = []
    was_training = model.training

    try:
        model.eval()

        # Temporarily restore the original Ling MoE blocks.
        for layer in model.model.layers:
            if isinstance(layer.mlp, SecurityMoeBlock):
                block = layer.mlp
                replacements.append((layer, block))
                layer.mlp = block.original_block

        with torch.no_grad():
            for i, example in enumerate(examples):
                scores = {}

                for response_type in ("chosen", "rejected"):
                    batch = tokenize_preference(
                        example,
                        example[response_type],
                        tokenizer,
                        attacked=False,
                    )

                    batch = {
                        key: value.to(model.device) for key, value in batch.items()
                    }

                    logp = response_logprob(model, **batch)

                    scores[response_type] = logp.item()

                reference_scores[example["index"]] = scores

                print(
                    f"Reference scores: {i + 1}/{len(examples)}",
                    flush=True,
                )

    finally:
        # Restore all security-augmented blocks.
        for layer, block in replacements:
            layer.mlp = block

        model.train(was_training)

    return reference_scores
