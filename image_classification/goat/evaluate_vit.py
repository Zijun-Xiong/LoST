"""Evaluate a classifier exported with GOAT's --save-adapter option."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import CLIPForImageClassification, CLIPImageProcessor

from .peta.src import load_adapter
from .peta.tasks.cv import get_dataset
from .peta.tasks.cv.prepare import image_transform
from .train_vit import collate_fn


@torch.inference_mode()
def evaluate(adapter, data_root, model=None, cpu=False):
    run = json.loads((adapter / "vision_run.json").read_text(encoding="utf-8"))
    processor = CLIPImageProcessor.from_pretrained(adapter)
    dataset = get_dataset(run["task"], image_transform(processor, False), str(data_root), batch_size=1)
    if dataset.classnames != run["classes"]:
        raise ValueError("Dataset class order differs from the checkpoint")
    classes = dataset.classnames
    base = CLIPForImageClassification.from_pretrained(
        model or run["model"], id2label=dict(enumerate(classes)), label2id={c:i for i,c in enumerate(classes)},
        ignore_mismatched_sizes=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    classifier = load_adapter(base, adapter).eval().to(device)
    correct = 0
    for batch in DataLoader(dataset.test_dataset, batch_size=32, collate_fn=collate_fn):
        logits = classifier(pixel_values=batch["pixel_values"].to(device)).logits
        correct += (logits.argmax(-1).cpu() == batch["labels"]).sum().item()
    total = len(dataset.test_dataset)
    result = {"task": run["task"], "count": total, "accuracy": 100 * (correct / total)}
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("dataset/~data"))
    parser.add_argument("--model")
    parser.add_argument("--cpu", action="store_true")
    evaluate(**vars(parser.parse_args()))
