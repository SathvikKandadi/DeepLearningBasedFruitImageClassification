from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from .modeling import PreprocessConfig, build_resnet18_classifier, device_from_arg
from .nutrition import lookup_nutrition


def build_infer_transform(cfg: PreprocessConfig) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((cfg.img_size, cfg.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.mean, std=cfg.std),
        ]
    )


@torch.no_grad()
def predict_one(model: torch.nn.Module, image: Image.Image, tfm: transforms.Compose, device: torch.device, class_names: list[str]):
    x = tfm(image).unsqueeze(0).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    conf, idx = torch.max(probs, dim=0)
    fruit = class_names[int(idx.item())]
    return fruit, float(conf.item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--image_path", type=str, required=True)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    device = device_from_arg(args.device)
    ckpt = torch.load(args.model_path, map_location="cpu")
    preprocess = PreprocessConfig(**ckpt["preprocess"])
    class_names = list(ckpt["class_names"])

    model = build_resnet18_classifier(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    img = Image.open(Path(args.image_path)).convert("RGB")
    tfm = build_infer_transform(preprocess)
    fruit, conf = predict_one(model, img, tfm, device, class_names)

    nutrition = lookup_nutrition(fruit)
    out = {
        "fruit_name": fruit,
        "confidence": conf,
        "calories_kcal_per_100g": nutrition.calories_kcal_per_100g if nutrition else None,
        "nutrition_per_100g": {
            "carbs_g": nutrition.carbs_g_per_100g if nutrition else None,
            "protein_g": nutrition.protein_g_per_100g if nutrition else None,
            "fat_g": nutrition.fat_g_per_100g if nutrition else None,
            "fiber_g": nutrition.fiber_g_per_100g if nutrition else None,
        }
        if nutrition
        else None,
    }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

