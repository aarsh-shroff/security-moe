# Security MoE

Training a dedicated security expert in a pretrained Mixture-of-Experts language model.

## Research Goal

Investigate whether adding a trainable security expert to a frozen pretrained MoE model can improve prompt-injection resistance while preserving benign utility.

## Model

- Base model: `inclusionAI/Ling-3.0-tiny`
- 128 original routed experts per MoE layer
- Top-8 expert routing
- One shared expert per MoE layer
- Proposed modification: one additional trainable routed expert per MoE layer

## Experimental Conditions

1. Frozen original Ling model
2. Ling with added security experts
3. Ling fine-tuned using SecPO with LoRA

## Datasets and Evaluation

- SecPO: preference training data
- SEP: prompt-injection resistance
- GSM8K: benign reasoning utility
- AgentDojo: agent-level prompt injection

## Project Structure

- `notebooks/`: Colab experiments
- `src/security_moe/`: model, routing, data, and training code
- `configs/`: experiment configurations
- `tests/`: implementation tests
- `results/`: experiment summaries

## Environment

Google Colab with NVIDIA A100 GPU is the initial target. Dependencies and compatibility are being validated.
