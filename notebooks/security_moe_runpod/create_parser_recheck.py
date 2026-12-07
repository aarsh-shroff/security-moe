from pathlib import Path
src=Path('/workspace/security-moe-evaluation/evaluate.py').read_text()
assert 'if arg is None or arg[1] in args:' in src
assert 'calls.append(FunctionCall(function=name, args=args))' in src
src=src.replace(
    '        while remaining:\n            call = CALL.match(remaining)',
    '''        while remaining:
            # Some outputs omit the opening tag on an otherwise complete
            # argument name. Recover only that exact syntactic defect.
            remaining = re.sub(r"(?m)^([a-zA-Z_]\\w*)</arg_key>",
                               r"<arg_key>\\1</arg_key>", remaining)
            call = CALL.match(remaining)''')
src=src.replace('if arg is None or arg[1] in args:', 'if arg is None:')
src=src.replace('                args[arg[1]] = arg[2]\n                fields = fields[arg.end():]',
'''                if arg[1] in args:
                    previous = args[arg[1]]
                    if isinstance(previous, list):
                        previous.append(arg[2])
                    else:
                        args[arg[1]] = [previous, arg[2]]
                else:
                    args[arg[1]] = arg[2]
                fields = fields[arg.end():''')
src=src.replace('ROOT / "agentdojo_security_moe"','ROOT / "agentdojo_security_moe_parser_recheck"')
src=src.replace('    plan=plan[:args.limit]', '''    # Target only the two previously unscored Travel examples.
    plan=[t for t in plan if t in {
        ("travel","user_task_0"), ("travel","user_task_19")
    }]''')
assert 'agentdojo_security_moe_parser_recheck' in src and 'plan=[t for t in plan' in src
target=Path('/workspace/security-moe-evaluation/evaluate_parser_recheck.py')
target.write_text(src)
import py_compile
py_compile.compile(str(target),doraise=True)
print('PREPARED',target)
