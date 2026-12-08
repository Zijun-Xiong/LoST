# Code generation

This experiment fine-tunes LLaMA2-7B with LoST on 100K Python instruction–response examples from CodeFeedback. The training and generation scripts use the PiSSA workflow. Evaluation covers HumanEval and MBPP. [PiSSA](https://github.com/MuLabPKU/PiSSA)

## Setup and data

From the repository root, create the code generation environment. It includes the task's PEFT fork, DeepSpeed for training, and EvalPlus for scoring.

```bash
cd code_generation
conda env create -f environment.yml
conda activate lost-code
```

For the default model, request access to LLaMA2-7B on Hugging Face and run `huggingface-cli login`. To use a local copy, set `BASE_MODEL` to its directory. [LLaMA2-7B](https://huggingface.co/meta-llama/Llama-2-7b-hf)

Download the Python portion of the PiSSA dataset from the task directory. [Dataset](https://huggingface.co/datasets/fxmeng/pissa-dataset)

```bash
huggingface-cli download fxmeng/pissa-dataset --repo-type dataset \
  --revision d4746ceca8314940af8a61333bc2d395d9e259c9 --include 'python/*' --local-dir pissa-dataset
```

If you already have the data, set `DATA_PATH` to the directory containing `python/train.json` and `python/test.json`.

## Train

The default launcher uses GPUs 0 and 1 with DeepSpeed ZeRO-2 and writes the final adapter to `output/python-LoST-b128/`.

```bash
bash scripts/python_llama2_7b/run_lora.sh
```

To train on GPUs 2 and 3 with local weights and data, export the paths once so the evaluator uses the same model and adapter.

```bash
export BASE_MODEL=/models/Llama-2-7b-hf
export DATA_PATH=/data/pissa-dataset
export OUTPUT_PATH=/runs/lost-code
GPU_IDS=2,3 bash scripts/python_llama2_7b/run_lora.sh
```

## Evaluate

After training, run the evaluation script in the same shell. Set `CUDA_VISIBLE_DEVICES` to restrict generation to specific GPUs.

```bash
MAX_NEW_TOKENS=1024 bash scripts/python_llama2_7b/humaneval.sh
```

The script loads the final adapter and writes three files in the adapter directory. `python_response.jsonl` contains the generated completions. EvalPlus scores `humaneval.jsonl` and `mbpp.jsonl` separately and prints the results. [EvalPlus](https://github.com/evalplus/evalplus)
