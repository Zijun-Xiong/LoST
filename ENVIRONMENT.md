# Environments

The training scripts use Bash on Linux x86-64 with NVIDIA GPUs. All three environments use PyTorch builds for CUDA 12.1. Run `conda env create -f environment.yml` **from the task directory** so that Conda can resolve its local requirements and PEFT package paths.

## Commonsense and arithmetic reasoning

Both tasks use the environment exported from the commonsense experiments, including Transformers 4.36.0, Accelerate 0.25.0 and Datasets 3.4.0. The environment installs the reasoning directory's bundled PEFT fork. Multi-GPU runs use PyTorch distributed training. [Reasoning environment](reasoning/environment.yml) · [DoRA reasoning framework](https://github.com/NVlabs/DoRA/tree/main/commonsense_reasoning)

## Image classification

The GOAT vision trainer uses Torchvision 0.19.0, PEFT 0.14.0 and Accelerate 0.33.0. Multi-GPU runs use DeepSpeed 0.15.4 with the ZeRO-2 configuration in the vision directory. [Vision environment](image_classification/environment.yml) · [GOAT](https://github.com/Facico/GOAT-PEFT)

## Code generation

The PiSSA trainer uses Accelerate 1.2.1, DeepSpeed 0.15.4 and the PEFT fork bundled in `code_generation/peft/`. Install this environment separately from reasoning because the two projects supply different PEFT implementations. The evaluation script generates solutions with Transformers and scores them with EvalPlus. [Code generation environment](code_generation/environment.yml) · [PiSSA](https://github.com/MuLabPKU/PiSSA)
