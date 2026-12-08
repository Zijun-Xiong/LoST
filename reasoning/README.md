# Commonsense and arithmetic reasoning

Both experiments use the DoRA reasoning framework with its bundled PEFT package. The training scripts call `finetune.py`, and each task has its own evaluator.

| Task | Backbone and training data | Evaluation |
| --- | --- | --- |
| Commonsense | LLaMA3-8B on Commonsense-170K | BoolQ, PIQA, SocialIQA, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, OpenBookQA |
| Arithmetic | LLaMA-7B on Math10K | GSM8K, SVAMP, AddSub, MultiArith, SingleEq |

## Setup

From the repository root, create the shared reasoning environment. Run the remaining commands from `reasoning/`.

```bash
cd reasoning
conda env create -f environment.yml
conda activate lost-reasoning
```

For commonsense reasoning, obtain access to LLaMA3-8B and sign in with `huggingface-cli login`. To use weights you have already downloaded, set `BASE_MODEL` to the same local directory for training and evaluation. [LLaMA3-8B weights](https://huggingface.co/meta-llama/Meta-Llama-3-8B)

## Data

Run the preparation command for the task you want. It downloads the training set into `ft-training_set/` and each benchmark into `dataset/<benchmark>/test.json`. To reuse an existing copy, set `DATA_DIR` to the directory containing both folders. [LLM-Adapters data](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/816657208af4db747803f87ba40a4c71383fed7a)

```bash
python prepare.py --task commonsense
python prepare.py --task arithmetic
```

## Commonsense reasoning

```bash
bash llama3_8B_LoST.sh
bash llama3_8B_LoST_eval.sh
```

Training saves the adapter under `trained_models/llama3_8b_lost_b64/`. Evaluation writes predictions to `experiment/` and a text log for each benchmark in the adapter directory.

## Arithmetic reasoning

The `llama3_8B_DoRA` filenames are historical. Both scripts default to `huggyllama/llama-7b`.

```bash
bash llama3_8B_DoRA_math.sh
bash llama3_8B_DoRA_eval_math.sh
```

The adapter and the five benchmark prediction files are saved under `trained_models/math_llama_lost_b64/`.

## Multi-GPU example

Both training scripts default to one GPU. This example trains the commonsense model on two GPUs and evaluates the saved adapter on GPU 0.

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 OUTPUT_DIR=./runs/commonsense bash llama3_8B_LoST.sh
CUDA_VISIBLE_DEVICES=0 MODEL_PATH=./runs/commonsense bash llama3_8B_LoST_eval.sh
```
