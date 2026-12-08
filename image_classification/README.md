# Image classification

This experiment fine-tunes CLIP ViT-B/32 on Stanford Cars, DTD, EuroSAT, GTSRB, RESISC45 and SVHN. The GOAT vision trainer learns a separate LoST adapter and classifier for each dataset.

## Setup

```bash
cd image_classification
conda env create -f environment.yml
conda activate lost-vision
```

The environment uses Python 3.9, PyTorch 2.4.0 and PEFT 0.14.0. The launcher loads `openai/clip-vit-base-patch32` by default. Set `MODEL` to an absolute local checkpoint path to use an existing copy. [Base model](https://huggingface.co/openai/clip-vit-base-patch32)

## Data

The launcher downloads DTD, EuroSAT, GTSRB and SVHN into `dataset/~data/` as needed. For Cars, place the images and labeled annotations in the directories below. For RESISC45, extract the image archive under `resisc45/`. The launcher retrieves the train and test split lists. [Stanford Cars](https://ai.stanford.edu/~jkrause/cars/car_dataset.html) · [RESISC45 archive](https://huggingface.co/datasets/isaaccorley/resisc45/tree/main)

```text
dataset/~data/
  stanford_cars/{cars_train/,cars_test/,cars_test_annos_withlabels.mat}
  stanford_cars/devkit/{cars_train_annos.mat,cars_meta.mat}
  resisc45/NWPU-RESISC45/<class>/*.jpg
```

## Train and evaluate

Run the six datasets in sequence on four GPUs from `image_classification/`. Set `DATA_ROOT` to the absolute path of an existing data directory if needed.

```bash
bash vit.sh
```

The trainer evaluates the test split after each epoch and appends top-1 accuracy to `runs/vision/results.csv`. The following example trains on EuroSAT with one GPU, saves the adapter and classifier, and reloads them for evaluation.

```bash
SAVE_ADAPTER=1 CUDA_NUM=1 bash vit.sh EuroSAT
python -m goat.evaluate_vit --adapter runs/vision/EuroSAT
```

If training used a custom `DATA_ROOT`, pass the same directory to the evaluator with `--data-root`.
