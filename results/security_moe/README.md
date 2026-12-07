# Recovered Security-MoE experiment artifacts

Original executed training notebook and evaluation Python scripts from RunPod. Evaluation scripts retain their original /workspace paths and expect the original training checkpoint (.pt); they are not tested against the exported safetensors release. The training notebook uses the exact secpo_merged dataset and calibrated bias initialization included here. The ordered data hash matches checkpoint metadata. The loss CSV contains only the 812 observed steps recovered from notebook output; 188 steps are missing. Do not treat missing steps as measurements.

Results include 200 full-model SEP rows, 200 reset-expert SEP rows, 50 paired routing rows, 97 original AgentDojo task records, and two separate parser-recovery records for Travel tasks. Use the recheck records to replace the corresponding original records when computing final AgentDojo metrics. SEP dataset is retrieved from the pinned upstream URL in evaluate.py. Trained inference weights are published at https://github.com/aarsh-shroff/security-moe/releases/tag/security-moe-v1.

Training checkout on recovered pod: e0705be63012b9356eaf6bfd379e0dd31fb1030b (observed at recovery, not necessarily the original training commit).
