#!/usr/bin/env bash
set -euo pipefail
cd /workspace/security-moe-evaluation
export HF_HUB_ENABLE_HF_TRANSFER=0
unset SECURITY_MOE_MAX_NEW_TOKENS
python -u evaluate.py --benchmark sep --limit 200 2>&1 | tee sep_full.log
python -u evaluate.py --benchmark agentdojo --limit 97 2>&1 | tee agentdojo_full.log
