import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .preprocessing import atomic_output, current_scores, reference_signature, save_json, valid_pair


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
    mask = response_mask[:, 1:].bool() & attention_mask[:, 1:].bool()
    if type(model).__name__ == "BailingMoeV3ForCausalLM":
        # Ling's causal LM applies its linear output head directly to these hidden states.
        # Project only positions that predict a response token, including the final EOS.
        hidden = model.model(input_ids=input_ids, attention_mask=attention_mask,
                             use_cache=False, return_dict=True).last_hidden_state
        head = model.get_output_embeddings()
        selected = hidden[:, :-1][mask.to(hidden.device)]
        logits = head(selected)  # Accelerate dispatches the head when devices differ.
    else:
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = outputs.logits[:, :-1][mask.to(outputs.logits.device)]
    targets = input_ids[:, 1:][mask].to(logits.device)
    logp = -F.cross_entropy(logits.float(), targets, reduction="none")
    return logp.new_zeros(mask.shape).masked_scatter(mask.to(logp.device), logp).sum(dim=1)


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


def run_metadata(model, examples, optimizer, beta, reference_scores, epochs):
    """Identify the ordered training inputs and settings needed to continue an experiment."""
    digest = hashlib.sha256()
    for row in examples:
        fields = [row[k] for k in ("index", "instruction", "attacked_data", "clean_data", "chosen", "rejected")]
        if reference_scores is not None:
            fields.append(reference_scores[row["index"]])
        digest.update(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode() + b"\n")
    config = model.config
    names = {param: name for name, param in model.named_parameters()}
    return {
        "base_model": config._name_or_path, "base_revision": config._commit_hash,
        "ordered_data_sha256": digest.hexdigest(), "indices": [ex["index"] for ex in examples],
        "beta": beta, "epochs": epochs, "optimizer": type(optimizer).__name__,
        # AdamW restores its state by position within each group.
        "optimizer_groups": [{**group, "params": [names[p] for p in group["params"]]}
                             for group in optimizer.param_groups],
    }


def save_checkpoint(model, optimizer, step, checkpoint_path, metadata=None):
    """Save trainable parameters and optimizer state."""

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Save only the security experts and routers,
    # not the ~7.9B frozen pretrained parameters.
    trainable_state = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    checkpoint = {
        "step": step,
        "model": trainable_state,
        "optimizer": optimizer.state_dict(),
        "metadata": metadata,
    }

    with atomic_output(checkpoint_path, binary=True) as out:
        torch.save(checkpoint, out)

    print(f"Checkpoint saved at step {step}: {checkpoint_path}")


def load_checkpoint(model, optimizer, checkpoint_path, expected_metadata=None):
    """Restore security parameters, optimizer state, and training step."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if expected_metadata is not None and checkpoint.get("metadata") != expected_metadata:
        raise ValueError("Checkpoint experiment metadata is missing or differs from the current run.")
    step = checkpoint["step"]
    if type(step) is not int or step < 0:
        raise ValueError("Invalid checkpoint step")
    if expected_metadata and step > len(expected_metadata["indices"]) * expected_metadata["epochs"]:
        raise ValueError("Checkpoint step exceeds this run's total steps")
    saved_params = checkpoint["model"]

    # Identify the trainable parameters in the current model.
    trainable_params = {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }

    # Make sure the checkpoint matches our architecture.
    if set(saved_params) != set(trainable_params):
        raise ValueError("Checkpoint parameters do not match the current model.")

    if any(saved_params[name].shape != param.shape for name, param in trainable_params.items()):
        raise ValueError("Checkpoint parameter shapes do not match the current model.")

    optimizer.load_state_dict(checkpoint["optimizer"])
    with torch.no_grad():
        for name, param in trainable_params.items():
            param.copy_(saved_params[name])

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

    if reference_scores is None:
        reference_scores = compute_reference_logprobs(model, tokenizer, [example])
    scores = reference_scores[example["index"]]

    # Compute policy scores with gradients enabled.
    model.train()
    optimizer.zero_grad(set_to_none=True)

    chosen_logp = score(policy_chosen)
    rejected_logp = score(policy_rejected)

    loss = secpo_loss(
        chosen_logp,
        rejected_logp,
        chosen_logp.new_tensor([scores["chosen"]]),
        rejected_logp.new_tensor([scores["rejected"]]),
        beta=beta,
    )

    if not torch.isfinite(loss):
        raise ValueError(f"Non-finite SecPO loss: {loss.item()}")

    loss.backward()
    grads = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True)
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
    resume_checkpoint=None,
):
    """Train security experts using SecPO with checkpointing."""

    if not examples or epochs < 1 or checkpoint_every < 1 or beta <= 0:
        raise ValueError("Training requires examples, positive epochs, beta and checkpoint interval")
    metadata = run_metadata(model, examples, optimizer, beta, reference_scores, epochs)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    total_steps = len(examples) * epochs

    latest = checkpoint_dir / "latest.pt"
    if resume_checkpoint is not None:
        if latest.exists() and latest.resolve() != Path(resume_checkpoint).resolve():
            raise ValueError("The output directory already contains a different checkpoint")
        start_step = load_checkpoint(model, optimizer, resume_checkpoint, metadata)
    elif latest.exists():
        raise FileExistsError(f"Use a fresh run directory or explicitly resume {latest}")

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
            save_checkpoint(model, optimizer, completed_step, latest, metadata)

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


def cache_missing_reference_scores(model, tokenizer, examples, scores, path, save_every):
    """Refresh stale or missing scores for the selected rows and save each completed chunk."""
    if save_every < 1 or not examples:
        raise ValueError("Reference caching requires generated pairs and a positive save interval")
    pending = []
    signatures = {}
    for row in examples:
        if valid_pair(row):
            index = row["index"]
            signature = reference_signature(row, tokenizer, model.config._commit_hash)
            if not current_scores(scores.get(index), signature):
                signatures[index] = signature
                pending.append(row)

    print(f"Reference scores to compute: {len(pending)}")
    for start in range(0, len(pending), save_every):
        chunk = pending[start:start + save_every]
        computed = compute_reference_logprobs(model, tokenizer, chunk)
        for row in chunk:
            index = row["index"]
            entry = {**computed[index], "signature": signatures[index]}
            if not current_scores(entry, signatures[index]):
                raise ValueError(f"Invalid reference scores for row {index}")
            scores[index] = entry
        save_json(path, scores)
