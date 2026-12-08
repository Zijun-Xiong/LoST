import os
import torch
import torchvision.datasets as datasets
import re


def pretify_classname(classname):
    l = re.findall(r"[A-Z](?:[a-z]+|[A-Z]*(?=[A-Z]|$))", classname)
    l = [i.lower() for i in l]
    out = " ".join(l)
    if out.endswith("al"):
        return out + " area"
    return out


def classnames_for(folders):
    descriptions = {
        "annual crop": "annual crop land",
        "forest": "forest",
        "herbaceous vegetation": "brushland or shrubland",
        "highway": "highway or road",
        "industrial area": "industrial buildings or commercial buildings",
        "pasture": "pasture land",
        "permanent crop": "permanent crop land",
        "residential area": "residential buildings or homes or apartments",
        "river": "river",
        "sea lake": "lake or sea",
    }
    return [descriptions.get(pretify_classname(folder.replace("_", " ")), folder) for folder in folders]


class EuroSATBase:
    def __init__(
        self,
        preprocess,
        test_split,
        location="~/datasets",
        batch_size=32,
        num_workers=16,
    ):
        # Data loading code
        traindir = os.path.join(location, "EuroSAT_splits", "train")
        testdir = os.path.join(location, "EuroSAT_splits", test_split)

        self.train_dataset = datasets.ImageFolder(traindir, transform=preprocess)
        self.train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            shuffle=True,
            batch_size=batch_size,
            num_workers=num_workers,
        )

        self.test_dataset = datasets.ImageFolder(testdir, transform=preprocess)
        self.test_loader = torch.utils.data.DataLoader(
            self.test_dataset, batch_size=batch_size, num_workers=num_workers
        )
        self.classnames = classnames_for(self.train_dataset.classes)


class EuroSAT(EuroSATBase):
    def __init__(self, preprocess, location="~/datasets", batch_size=32, num_workers=16):
        super().__init__(preprocess, "test", location, batch_size, num_workers)


class EuroSATVal(EuroSATBase):
    def __init__(self, preprocess, location="~/datasets", batch_size=32, num_workers=16):
        super().__init__(preprocess, "val", location, batch_size, num_workers)
