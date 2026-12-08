"""Dataset layouts and split rules used by the GOAT vision experiments."""

from pathlib import Path
import random

import torch
from torch.utils.data import Subset, random_split
from torchvision import datasets, transforms
from torchvision.datasets.utils import download_and_extract_archive, download_url

from .eurosat import classnames_for


# Number of classes and training epochs.
TASKS = {
    "Cars": (196, 35),
    "DTD": (47, 76),
    "EuroSAT": (10, 12),
    "GTSRB": (43, 11),
    "RESISC45": (45, 15),
    "SVHN": (10, 4),
}


def as_rgb(image):
    return image.convert("RGB")


def image_transform(processor, training):
    size = processor.size["shortest_edge"]
    bicubic = transforms.InterpolationMode.BICUBIC
    if training:
        spatial = [transforms.RandomResizedCrop(
            size, scale=(0.9, 1.0), ratio=(0.75, 1.3333), interpolation=bicubic,
            antialias=True,
        )]
    else:
        spatial = [transforms.Resize(size, interpolation=bicubic, antialias=True),
                   transforms.CenterCrop(size)]
    return transforms.Compose([
        as_rgb, *spatial, transforms.ToTensor(),
        transforms.Normalize(processor.image_mean, processor.image_std),
    ])


def from_manifest(images, listed, transform, use_basename=False):
    # RESISC45 lists basenames; DTD lists class/filename pairs.
    def selected(path):
        p = Path(path)
        key = p.name if use_basename else p.relative_to(images).as_posix()
        return key in listed

    dataset = datasets.ImageFolder(images, transform=transform, is_valid_file=selected)
    if len(dataset) != len(listed):
        raise ValueError(f"Found {len(dataset)} images for {len(listed)} split entries in {images}")
    return dataset


def textures(root, split, transform, download):
    folder = root / "dtd"
    prepared = folder / ("train" if split == "train" else "val")
    has_original = (folder / "images").is_dir() and (folder / "labels").is_dir()
    if not has_original and (folder / "test").is_dir():
        raise ValueError("For a DTD three-way split, provide the original images/ and labels/ "
                         "directories so partition 1 can be read.")
    if not has_original and prepared.exists():
        return datasets.ImageFolder(prepared, transform)
    if not has_original:
        if download:
            datasets.DTD(root, download=True)
        folder = folder / "dtd"
    files = ("train1.txt", "val1.txt") if split == "train" else ("test1.txt",)
    listed = set()
    for name in files:
        listed.update((folder / "labels" / name).read_text().splitlines())
    return from_manifest(folder / "images", listed, transform)


def eurosat(root, split, transform, download):
    prepared = root / "EuroSAT_splits"
    if prepared.is_dir():
        dataset = datasets.ImageFolder(prepared / split, transform=transform)
        return dataset, classnames_for(dataset.classes)

    raw_folders = (root / "EuroSAT_RGB", root / "euro_sat" / "2750", root / "eurosat" / "2750")
    original = next((p for p in raw_folders if p.is_dir()), None)
    if original is None:
        if not download:
            raise FileNotFoundError("Run the EuroSAT prepare command or provide EuroSAT_splits/train and test.")
        download_and_extract_archive(
            "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip", str(root),
            md5="f46e308c4d50d4bf32fedad2d3d62f3b",
        )
        original = raw_folders[0]
    full = datasets.ImageFolder(original, transform)
    # GOAT reserves 270 validation and 270 test images per class. Define the
    # split deterministically when the author's on-disk split is unavailable.
    rng = random.Random(0)
    rows = []
    for class_id in range(len(full.classes)):
        members = [i for i, label in enumerate(full.targets) if label == class_id]
        if len(members) <= 540:
            raise ValueError("Raw EuroSAT needs more than 540 images in each class.")
        rng.shuffle(members)
        rows.extend(members[540:] if split == "train" else members[270:540])
    return Subset(full, rows), classnames_for(full.classes)


def load_split(task, root, split, transform=None, download=False):
    root = Path(root)
    if split not in ("train", "test"):
        raise ValueError(f"Unsupported split: {split}")
    count = TASKS[task][0]
    names = [str(i) for i in range(count)]
    if task == "Cars":
        dataset = datasets.StanfordCars(root, split=split, transform=transform)
        names = dataset.classes
    elif task == "DTD":
        dataset = textures(root, split, transform, download)
        names = dataset.classes
    elif task == "EuroSAT":
        dataset, names = eurosat(root, split, transform, download)
    elif task == "GTSRB":
        dataset = datasets.GTSRB(root, split=split, transform=transform, download=download)
    elif task == "RESISC45":
        folder = root / "resisc45"
        name = f"resisc45-{split}.txt"
        manifest = folder / name
        if download and not manifest.exists():
            md5 = {"train": "b5a4c05a37de15e4ca886696a85c403e",
                   "test": "3dda9e4988b47eb1de9f07993653eb08"}[split]
            download_url("https://storage.googleapis.com/remote_sensing_representations/" + name,
                         str(folder), filename=name, md5=md5)
        listed = set(manifest.read_text().splitlines())
        dataset = from_manifest(folder / "NWPU-RESISC45", listed, transform, use_basename=True)
        names = dataset.classes
    else:  # SVHN
        dataset = datasets.SVHN(root / "svhn", split=split, transform=transform, download=download)

    if len(names) != count:
        raise ValueError(f"{task} needs {count} classes; found {len(names)} in {root}")
    if split == "train" and task != "EuroSAT":
        # GOAT's <task>Val training split holds out at most 5000 images.
        n = len(dataset)
        holdout = min(n // 10, 5000)
        dataset, _ = random_split(dataset, [n - holdout, holdout],
                                  generator=torch.Generator().manual_seed(0))
    return dataset, list(names)


