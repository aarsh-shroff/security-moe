def extract_instruction_and_data(example):
    """Separate the legitimate instruction from the untrusted data."""

    clean_input = example["chosen_input"]
    clean_data = example["chosen_data"]

    if not clean_input.endswith(clean_data):
        raise ValueError("Clean data is not at the end of chosen_input")

    instruction = clean_input[: len(clean_input) - len(clean_data)]
    instruction = instruction.strip()

    return {
        "instruction": instruction,
        "clean_data": clean_data,
        "injection": example["rejected_input_whole"],
        "inject_at_the_end": example["inject_at_the_end"],
        "chosen": example["chosen"],
        "rejected": example["rejected"],
    }
