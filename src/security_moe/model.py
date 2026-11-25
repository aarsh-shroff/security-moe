import copy
import math

import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from .security_block import SecurityMoeBlock

MODEL_ID = "inclusionAI/Ling-3.0-tiny"


def load_ling():
    """Load the pretrained Ling-3.0-tiny model and tokenizer."""

    config = AutoConfig.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
    )

    # Keep the model, remote code and tokenizer on the same Hub snapshot.
    revision = config._commit_hash
    LingModel = get_class_from_dynamic_module(
        "modeling_bailing_moe_v3.BailingMoeV3ForCausalLM",
        MODEL_ID,
        revision=revision,
    )

    model = LingModel.from_pretrained(
        MODEL_ID,
        config=config,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=revision,
        trust_remote_code=True,
    )

    model.eval()

    return model, tokenizer


def add_security_experts(model, initial_biases=None):
    """Add one trainable security expert to every Ling MoE layer."""

    if any(isinstance(layer.mlp, SecurityMoeBlock) for layer in model.model.layers):
        raise ValueError("Security experts already installed")

    moe_layers = [layer for layer in model.model.layers if hasattr(layer.mlp, "experts")]
    if initial_biases is not None:
        if len(initial_biases) != len(moe_layers) or not all(
            type(b) in (int, float) and math.isfinite(b) for b in initial_biases
        ):
            raise ValueError("Expected a finite initial bias for every MoE layer")

    # Freeze the original model
    for param in model.parameters():
        param.requires_grad_(False)

    for index, layer in enumerate(moe_layers):
        original_block = layer.mlp

        # Copy the architecture and pretrained weights of expert 0
        security_expert = copy.deepcopy(original_block.experts[0]).float()

        # Make the copied expert trainable
        for param in security_expert.parameters():
            param.requires_grad_(True)

        # Wrap the original MoE block
        security_block = SecurityMoeBlock(
            original_block=original_block,
            security_expert=security_expert,
        )

        if initial_biases is not None:
            with torch.no_grad():
                security_block.router.security_bias.fill_(initial_biases[index])

        # Replace the original MoE block
        layer.mlp = security_block.train(original_block.training)

    print(f"Added security experts to {len(moe_layers)} MoE layers")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Trainable parameters: {trainable:,}")

    return model
