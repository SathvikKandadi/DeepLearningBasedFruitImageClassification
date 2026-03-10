from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import build_imagefolder_datasets
from .modeling import PreprocessConfig, build_resnet18_classifier, device_from_arg


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def train_one_epoch(model: nn.Module, loader: DataLoader, optim: torch.optim.Optimizer, criterion: nn.Module, device: torch.device) -> dict:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)
        optim.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optim.step()
        bsz = x.size(0)
        total_loss += loss.item() * bsz
        total_acc += accuracy_from_logits(logits, y) * bsz
        n += bsz
    return {"loss": total_loss / max(1, n), "acc": total_acc / max(1, n)}


@torch.no_grad()
def eval_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x, y in tqdm(loader, desc="val", leave=False):
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        bsz = x.size(0)
        total_loss += loss.item() * bsz
        total_acc += accuracy_from_logits(logits, y) * bsz
        n += bsz
    return {"loss": total_loss / max(1, n), "acc": total_acc / max(1, n)}


def save_artifact(out_dir: Path, model: nn.Module, class_names: list[str], preprocess: PreprocessConfig) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": class_names,
            "preprocess": asdict(preprocess),
            "arch": "resnet18",
        },
        path,
    )
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data", help="Folder containing train/ and val/")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", type=str, default=None, help="e.g. cpu, cuda, mps")
    p.add_argument("--out_dir", type=str, default="artifacts")
    args = p.parse_args()

    device = device_from_arg(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    preprocess = PreprocessConfig(img_size=args.img_size)

    train_ds, val_ds = build_imagefolder_datasets(data_dir, preprocess)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_resnet18_classifier(num_classes=len(train_ds.classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    metrics = {"epochs": [], "device": str(device), "classes": train_ds.classes}
    best_val_acc = -1.0

    start = time()
    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch(model, train_loader, optim, criterion, device)
        va = eval_one_epoch(model, val_loader, criterion, device)
        row = {"epoch": epoch, "train": tr, "val": va}
        metrics["epochs"].append(row)
        print(json.dumps(row))

        if va["acc"] > best_val_acc:
            best_val_acc = va["acc"]
            save_artifact(out_dir, model, train_ds.classes, preprocess)

    metrics["elapsed_sec"] = time() - start
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved best model to: {out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()

