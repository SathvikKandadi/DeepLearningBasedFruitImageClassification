from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from torchvision import datasets, transforms

from .modeling import PreprocessConfig


@dataclass(frozen=True)
class DataConfig:
    data_dir: Path
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 2


def build_transforms(cfg: PreprocessConfig, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((cfg.img_size, cfg.img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=cfg.mean, std=cfg.std),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((cfg.img_size, cfg.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.mean, std=cfg.std),
        ]
    )


def build_imagefolder_datasets(data_dir: Path, preprocess: PreprocessConfig):
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Expected dataset layout:\n{train_dir}/<class_name>/*.jpg\n{val_dir}/<class_name>/*.jpg\n"
            f"Missing: {'train' if not train_dir.exists() else 'val'}"
        )

    train_ds = datasets.ImageFolder(str(train_dir), transform=build_transforms(preprocess, train=True))
    val_ds = datasets.ImageFolder(str(val_dir), transform=build_transforms(preprocess, train=False))
    return train_ds, val_ds

