import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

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
