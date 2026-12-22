"""Shim package: see datasets.py. Provides only `torchvision.datasets` (CIFAR10, CIFAR100, ImageFolder)."""
from . import datasets  # noqa: F401

__version__ = "0.0-shim"
