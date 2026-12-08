"""Prepare the requested GOAT datasets once before launching distributed workers."""

import argparse
from pathlib import Path

from peta.tasks.cv.prepare import TASKS, load_split


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=Path("../dataset/~data"), type=Path)
    parser.add_argument("tasks", nargs="*")
    args = parser.parse_args()
    for task in args.tasks or TASKS:
        if task not in TASKS:
            parser.error(f"Unknown task: {task}")
        for split in ("train", "test"):
            dataset, names = load_split(task, args.data_root, split, download=True)
            print(f"{task} {split}: {len(dataset)} images, {len(names)} classes")
