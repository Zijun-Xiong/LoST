"""Exercise the original finetune.py and both evaluators on a local CPU fixture."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from fixtures import make_tiny_llama


def main():
    project = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=".") as folder:
        root = Path(folder).resolve()
        make_tiny_llama(root.relative_to(Path.cwd()) / "base")
        base = "base"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ACCELERATE_USE_CPU="true",
                   HF_HUB_OFFLINE="1", HF_HOME=str(root / "hf"), DATA_DIR=str(root),
                   OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true")

        def run(file, *args):
            subprocess.run([sys.executable, str(project / file), *map(str, args)],
                           cwd=root, env=env, check=True)

        for task, gold, evaluator in (("boolq", "true", "commonsense_evaluate.py"),
                                      ("gsm8k", "4", "evaluate.py")):
            row = dict(instruction="Give the answer.", input="", output=f"The answer is {gold}.", answer=gold)
            adapter = root / task
            data = root / "dataset" / task / "test.json"
            data.parent.mkdir(parents=True)
            data.write_text(json.dumps([row, row, row, row]), encoding="utf-8")
            run("finetune.py", "--base_model", base, "--data_path", data, "--output_dir", adapter,
                "--batch_size", 1, "--micro_batch_size", 1, "--val_set_size", int(task == "boolq"),
                "--eval_step", 1, "--save_step", 1, "--max_steps", 1, "--warmup_steps", 0,
                "--target_modules", '["q_proj","k_proj","v_proj","up_proj","down_proj"]',
                "--adapter_name", "lora", "--lost_block_size", 4, "--lost_num_pattern_groups", 2,
                "--train_on_inputs", "False", "--use_gradient_checkpointing", "--precision", "fp32")
            state = torch.load(adapter / "adapter_model.bin", map_location="cpu", weights_only=True)
            assert len(state) == 10 and all(t.count_nonzero().item() for t in state.values())
            extra = ["--batch_size", 1] if task == "boolq" else []
            run(evaluator, "--model", "LLaMA-7B", "--base_model", base, "--adapter", "LoRA",
                "--dataset", task, "--lora_weights", adapter, "--max_new_tokens", 2, *extra)
            path = root / "experiment/LLaMA-7B-LoRA-boolq.json" if task == "boolq" else adapter / "LLaMA-7B-gsm8k.json"
            rows = json.loads(path.read_text(encoding="utf-8"))
            assert len(rows) == 4 and all("output_pred" in result for result in rows)
    print("Both original reasoning training and evaluation paths passed.")


if __name__ == "__main__":
    main()
