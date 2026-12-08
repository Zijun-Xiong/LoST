# LoST: Localized Sparse Fine-Tuning for Large-Scale Pre-Trained Models

Official implementation of **Localized Sparse Fine-Tuning (LoST)**. LoST freezes the pretrained weights and learns a structured sparse update in each adapted layer. Its Regularized Sparsity Pattern connects each input segment to every output dimension. The Pattern Sliding Mechanism shifts those segments across groups of layers.

| Experiment | Backbone | Training data | Evaluation |
| --- | --- | --- | --- |
| [Commonsense reasoning](reasoning/README.md) | LLaMA3-8B | Commonsense-170K | BoolQ, PIQA, SocialIQA, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, OpenBookQA |
| [Arithmetic reasoning](reasoning/README.md) | LLaMA-7B | Math10K | GSM8K, SVAMP, AddSub, MultiArith, SingleEq |
| [Image classification](image_classification/README.md) | CLIP ViT-B/32 | Training split of each dataset | Cars, DTD, EuroSAT, GTSRB, RESISC45, SVHN |
| [Code generation](code_generation/README.md) | LLaMA2-7B | 100K Code-Feedback examples | HumanEval, MBPP |

## Repository layout

```text
reasoning/              DoRA framework for commonsense and arithmetic reasoning
image_classification/   GOAT framework for CLIP image classification
code_generation/        PiSSA framework for code generation
```

Each directory contains its own training and evaluation scripts and an `environment.yml` for its framework.

## Environments

The launchers target Linux x86-64 with NVIDIA GPUs and a driver compatible with CUDA 12.1. Create the environment for the task you plan to run. Commonsense and arithmetic share `lost-reasoning`.

| Environment | Python | PyTorch | Transformers |
| --- | --- | --- | --- |
| `lost-reasoning` | 3.10.16 | 2.4.1 | 4.36.0 |
| `lost-vision` | 3.9 | 2.4.0 | 4.44.0 |
| `lost-code` | 3.10 | 2.4.0 | 4.45.1 |

The task guides give the installation commands. The environment notes describe the PEFT and distributed training setup for each framework. [Environment notes](ENVIRONMENT.md)

## Getting started

The following commands train LLaMA3-8B on Commonsense-170K and evaluate the adapter on all eight benchmarks. Start in the cloned repository with a Hugging Face account that has access to the base model.

```bash
cd reasoning
conda env create -f environment.yml
conda activate lost-reasoning
huggingface-cli login
python prepare.py --task commonsense
bash llama3_8B_LoST.sh
bash llama3_8B_LoST_eval.sh
```

To use model weights already on disk, set `BASE_MODEL` for the reasoning and code generation scripts, or `MODEL` for the vision launcher. Each task guide lists its data directories and evaluation outputs.

## Acknowledgements and licenses

The experiments build on LLM-Adapters and DoRA, GOAT, and PiSSA. License texts for the components used in each task are included in its directory. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
