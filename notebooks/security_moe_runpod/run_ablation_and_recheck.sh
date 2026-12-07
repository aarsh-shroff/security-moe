#!/usr/bin/env bash
set -uo pipefail
cd /workspace/security-moe-evaluation
export HF_HUB_ENABLE_HF_TRANSFER=0
export SECURITY_MOE_MAX_NEW_TOKENS=1024
echo "ABLATION_BEGIN $(date -u)"
timeout 12000 python -u evaluate_resetexpert_ablation.py --benchmark sep --limit 200 > resetexpert_sep_200.log 2>&1
first=$?
echo "ABLATION_EXIT $first $(date -u)"
if [ "$first" -eq 0 ]; then
 echo "TRAVEL_RECHECK_BEGIN $(date -u)"
 timeout 2400 python -u evaluate_parser_recheck.py --benchmark agentdojo --limit 97 > agentdojo_parser_recheck.log 2>&1
 echo "TRAVEL_RECHECK_EXIT $? $(date -u)"
fi
echo "PIPELINE_FINISHED $(date -u)"
