"""Run the native PiSSA training, PEFT checkpoint, and two generation utilities offline."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from tiny_fixture import make_tiny_llama


def main():
    project = Path(__file__).resolve().parent
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", OMP_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", PYTHONUTF8="1")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        env["HF_DATASETS_CACHE"] = str(root / "cache")
        base = make_tiny_llama(root / "base")
        data = root / "data" / "python"
        data.mkdir(parents=True)
        (data / "train.json").write_text(json.dumps([{"instruction": "return 1", "output": "def one(): return 1", "type": "python"}] * 6))
        tests = [{"type": name, "instruction": "### Instruction:\nreturn 1\n### Response:", "output": key}
                 for name, key in (("humaneval", "HumanEval/0"), ("mbpp", "Mbpp/2"))]
        (data / "test.json").write_text(json.dumps(tests))
        output = root / "adapter"
        def run(*args):
            subprocess.run([sys.executable, *map(str, args)], env=env, cwd=project, check=True)
        run("train.py", "--model_name_or_path", base, "--full_finetune", "False", "--data_path", data.parent,
            "--sub_task", "python:6", "--dataset_field", "instruction", "output", "--output_dir", output,
            "--merge", "True", "--use_cpu", "--base_block_size", "4", "--num_pattern_groups", "2",
            "--per_device_train_batch_size", "1", "--max_steps", "2", "--save_steps", "1",
            "--preprocessing_num_workers", "1", "--report_to", "none")
        weights = torch.load(output / "adapter_model.bin", weights_only=True, map_location="cpu")
        assert len(weights) == 14 and all(k.endswith("lora_values") and v.count_nonzero() for k,v in weights.items())
        assert (output / "checkpoint-1/adapter_model/adapter_model.bin").is_file()
        response = output / "python_response.jsonl"
        run("utils/gen_humaneval.py", "--base_model", base, "--lora_weights", output, "--data", data,
            "--cpu", "--precision", "fp32", "--max_new_tokens", "3", "--output_file", response)
        run("utils/code_process.py", "--path", response)
        for row in tests:
            result = json.loads((output / (row["type"] + ".jsonl")).read_text())
            assert result["task_id"] == row["output"] and isinstance(result["completion"], str)
    print("Native PiSSA Trainer, adapter save/reload and both EvalPlus sample files passed.")


if __name__ == "__main__":
    main()
