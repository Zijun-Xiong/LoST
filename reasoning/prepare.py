"""Download the LLM-Adapters data into its original directory layout."""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

DATA_REVISION = "816657208af4db747803f87ba40a4c71383fed7a"
DATA_URL = f"https://raw.githubusercontent.com/AGI-Edgerunners/LLM-Adapters/{DATA_REVISION}"
TASKS = {
    "commonsense": ("commonsense_170k.json", ["openbookqa", "ARC-Easy", "social_i_qa", "ARC-Challenge", "winogrande", "piqa", "boolq", "hellaswag"]),
    "arithmetic": ("math_10k.json", ["gsm8k", "SVAMP", "AddSub", "MultiArith", "SingleEq", "AQuA"]),
}


def prepare(data_dir, task):
    train_file, datasets = TASKS[task]
    files = [f"ft-training_set/{train_file}", "DATA_LICENSE"]
    files.extend(f"dataset/{dataset}/test.json" for dataset in datasets)
    for name in files:
        destination = data_dir / name
        if destination.is_file():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name}", flush=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            partial = Path(handle.name)
        try:
            with urlopen(f"{DATA_URL}/{name}", timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            if name.endswith(".json"):
                read_examples(partial)
            os.replace(partial, destination)
        finally:
            partial.unlink(missing_ok=True)


def read_examples(path):
    with path.open(encoding="utf-8-sig") as stream:
        examples = json.load(stream)
    if not isinstance(examples, list) or not examples:
        raise ValueError(f"{path} must contain a nonempty JSON array of LLM-Adapters examples")
    return examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    prepare(args.data_dir, args.task)
