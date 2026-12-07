from pathlib import Path
base=Path('/workspace/security-moe-evaluation/evaluate.py').read_text()
# Restrict the new script to SEP (the alternate AgentDojo path is not reached).
base=base.replace('model.eval()\nprint("TRAINED SECURITY-MOE CHECKPOINT LOADED;', '''
# Ablation: reset ONLY security-expert MLP weights to their pretrained
# expert-0 initialization. Keep the learned security router fixed so
# security expert selection and routing competition remain unchanged.
from security_moe.security_block import SecurityMoeBlock
with torch.no_grad():
    ablated_layers = 0
    for layer in model.model.layers:
        block = layer.mlp
        if not isinstance(block, SecurityMoeBlock):
            continue
        pretrained = block.original_block.experts[0]
        block.security_expert.load_state_dict(pretrained.state_dict())
        ablated_layers += 1
    assert ablated_layers == 23
print(f"ABLATION: reset security-expert MLP weights in {ablated_layers} layers; retained trained routing",flush=True)
model.eval()
print("TRAINED SECURITY-MOE CHECKPOINT LOADED;''')
assert 'ABLATION: reset security-expert MLP' in base
base=base.replace('sep_security_moe_200.jsonl','sep_security_moe_resetexpert_200.jsonl')
base=base.replace('"model":"security_moe"','"model":"security_moe_resetexpert_ablation"')
out=Path('/workspace/security-moe-evaluation/evaluate_resetexpert_ablation.py')
out.write_text(base)
import py_compile
py_compile.compile(str(out),doraise=True)
print('READY',out,'size',out.stat().st_size)
