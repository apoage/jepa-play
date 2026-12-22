"""Minimal stand-in for the three torchvision.datasets classes that jepax imports.

Why it exists: jepax only uses `torchvision.datasets.{CIFAR10, CIFAR100, ImageFolder}` to *read images* (jepax/data/dataset.py),
and the owner does not want PyTorch installed. These classes return (PIL.Image, int) exactly like torchvision's with no transform,
which is the only way jepax calls them. Nothing else of torchvision is provided: any other import will fail loudly.

Not a copy of torchvision code. CIFAR layout and URLs are the public ones (python version of the dataset).
"""
import hashlib
import os
import pickle
import tarfile
import urllib.request

import numpy as np
from PIL import Image

_CIFAR = {
    "CIFAR10": dict(
        url="https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        md5="c58f30108f718f92721af3b95e74349a",
        folder="cifar-10-batches-py",
        train=[f"data_batch_{i}" for i in range(1, 6)],
        test=["test_batch"],
        label_key="labels",
    ),
    "CIFAR100": dict(
        url="https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
        md5="eb9058c3a382ffc7106e4002c42a8d85",
        folder="cifar-100-python",
        train=["train"],
        test=["test"],
        label_key="fine_labels",
    ),
}


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _Cifar:
    _name = None

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        if transform is not None or target_transform is not None:
            raise NotImplementedError("shim: transforms are not supported (jepax passes none)")
        spec = _CIFAR[self._name]
        root = os.path.expanduser(root)
        folder = os.path.join(root, spec["folder"])
        if not os.path.isdir(folder):
            if not download:
                raise RuntimeError(f"{folder} not found and download=False")
            os.makedirs(root, exist_ok=True)
            tgz = os.path.join(root, os.path.basename(spec["url"]))
            if not os.path.exists(tgz):
                urllib.request.urlretrieve(spec["url"], tgz)
            got = _md5(tgz)
            if got != spec["md5"]:
                raise RuntimeError(f"md5 mismatch for {tgz}: got {got}, expected {spec['md5']}")
            with tarfile.open(tgz) as t:
                t.extractall(root, filter="data")
        data, labels = [], []
        for name in spec["train" if train else "test"]:
            with open(os.path.join(folder, name), "rb") as f:
                d = pickle.load(f, encoding="latin1")
            data.append(d["data"])
            labels.extend(d[spec["label_key"]])
        self.data = np.concatenate(data).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # N, H, W, C uint8
        self.targets = labels

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return Image.fromarray(self.data[i]), int(self.targets[i])


class CIFAR10(_Cifar):
    _name = "CIFAR10"


class CIFAR100(_Cifar):
    _name = "CIFAR100"


class ImageFolder:
    _EXT = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")

    def __init__(self, root, transform=None, target_transform=None):
        if transform is not None or target_transform is not None:
            raise NotImplementedError("shim: transforms are not supported (jepax passes none)")
        root = os.path.expanduser(root)
        self.classes = sorted(d.name for d in os.scandir(root) if d.is_dir())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = []
        for c in self.classes:
            for dp, _, fs in sorted(os.walk(os.path.join(root, c))):
                for fn in sorted(fs):
                    if fn.lower().endswith(self._EXT):
                        self.samples.append((os.path.join(dp, fn), self.class_to_idx[c]))
        self.targets = [t for _, t in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, t = self.samples[i]
        with open(p, "rb") as f:
            return Image.open(f).convert("RGB"), t
