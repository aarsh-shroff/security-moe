import copy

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

    LingModel = get_class_from_dynamic_module(
        "modeling_bailing_moe_v3.BailingMoeV3ForCausalLM",
        MODEL_ID,
    )

    model = LingModel.from_pretrained(
        MODEL_ID,
        config=config,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
    )

    model.eval()

    return model, tokenizer


def add_security_experts(model):
    """Add one trainable security expert to every Ling MoE layer."""

    if any(isinstance(layer.mlp, SecurityMoeBlock) for layer in model.model.layers):
        raise ValueError("Security experts already installed")

    # Freeze the original model
    for param in model.parameters():
        param.requires_grad_(False)

    num_added = 0

    for layer in model.model.layers:
        original_block = layer.mlp

        # Skip the first dense layer
        if not hasattr(original_block, "experts"):
            continue

        # Copy the architecture and pretrained weights of expert 0
        security_expert = copy.deepcopy(original_block.experts[0])

        # Make the copied expert trainable
        for param in security_expert.parameters():
            param.requires_grad_(True)

        # Wrap the original MoE block
        security_block = SecurityMoeBlock(
            original_block=original_block,
            security_expert=security_expert,
        )

        # Replace the original MoE block
        layer.mlp = security_block.train(original_block.training)

        num_added += 1

    print(f"Added security experts to {num_added} MoE layers")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Trainable parameters: {trainable:,}")

    return model
