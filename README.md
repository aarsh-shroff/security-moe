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
- AgentDojo: agent-level prompt injection

## Preparing a training run

The experiment can use a reproducible subset of SecPO or the entire corpus. In
`03_data_preprocessing.ipynb`, set `MAX_EXAMPLES` to the desired number of pairs
(`None` selects all 19,157) and keep `SUBSET_SEED` fixed to reuse pairs when
expanding the sample. Enable `GENERATE_PAIRS` and `CACHE_REFERENCE` to prepare
missing outputs. The notebook saves the selected source IDs in training order.

Once the notebook reports `Selected dataset ready: True`, `04_training.ipynb`
uses that selection and the calibrated `security_bias_init_v1.json` in the
Drive artifact folder. Each new run has its own directory. Set
`RESUME_CHECKPOINT` to that run's `latest.pt` to continue it.

## Project Structure

- `notebooks/`: Colab experiments
- `src/security_moe/`: model, routing, data, and training code
- `tests/`: implementation tests
- `results/`: experiment summaries

## Environment

Google Colab with NVIDIA A100 GPU is the initial target. Dependencies and compatibility are being validated.
