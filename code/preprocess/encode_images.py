import argparse
import json
from pathlib import Path
import re
from typing import Optional

import numpy as np
from PIL import Image, ImageFile
import torch
from torch import nn
from tqdm import tqdm


def item_order(path: Path) -> list[str]:
    """从物品映射文件读取连续的特征行顺序。"""
    indexed = json.loads(path.read_text(encoding="utf-8"))
    ordered = sorted(indexed, key=indexed.__getitem__)
    if not ordered or [indexed[asin] for asin in ordered] != list(range(len(ordered))):
        raise ValueError("i2id.json must map items to contiguous zero-based IDs")
    if any(not re.fullmatch(r"[A-Za-z0-9]+", asin) for asin in ordered):
        raise ValueError("Unexpected ASIN in item mapping")
    return ordered


def read_image(path: Path) -> Optional[Image.Image]:
    """读取 RGB 图片，无法解码时保留该物品的空特征行。"""
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, ValueError):
        return None


def image_logits(
    names: list[str], images_dir: Path, weights_file: Optional[Path], device: torch.device,
) -> np.ndarray:
    """提取原始流程使用的 ResNet-50 分类层输出。"""
    from torchvision import models, transforms

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if weights_file is None else None
    model = models.resnet50(weights=weights)
    if weights_file is not None:
        state = torch.load(weights_file, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    model.to(device)
    model.eval()
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    features = np.zeros((len(names), 1000), dtype=np.float32)
    with torch.no_grad():
        for index, asin in enumerate(tqdm(names, unit="item")):
            image = read_image(images_dir / f"{asin}.jpg")
            if image is None:
                continue
            tensor = preprocess(image).unsqueeze(0).to(device)
            features[index] = model(tensor).cpu().numpy()[0]
    return features


def compress_image_logits(logits: np.ndarray, seed: int, device: torch.device) -> np.ndarray:
    """以历史流程中的自编码器将图像特征压缩到 128 维。"""
    torch.manual_seed(seed)
    encoder = nn.Sequential(nn.Linear(1000, 128), nn.Sigmoid())
    autoencoder = nn.Sequential(encoder, nn.Linear(128, 1000)).to(device)
    data = torch.as_tensor(logits, dtype=torch.float32, device=device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=0.001)
    best_loss = float("inf")
    no_improvement = 0
    for epoch in range(1000):
        total = torch.zeros((), device=device)
        for batch in data.split(256):
            prediction = autoencoder(batch)
            loss = criterion(prediction, batch)
            total += loss.detach()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 10:
            continue
        current = total.item()
        if current < best_loss:
            best_loss = current
            no_improvement = 0
        else:
            no_improvement += 1
        if no_improvement == 3:
            break
    with torch.no_grad():
        return encoder(data).cpu().numpy()


def main() -> None:
    """生成 MACO 训练使用的 128 维图像向量。"""
    parser = argparse.ArgumentParser(description="Encode Beauty images with ResNet-50 and an autoencoder")
    parser.add_argument("--item-map", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images-dir", type=Path)
    inputs.add_argument("--resnet-logits", type=Path)
    parser.add_argument("--weights-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    target = args.output_dir / "img_features_AE_128.npy"
    if target.exists():
        raise FileExistsError(target)

    ordered = item_order(args.item_map)
    device = torch.device(args.device)
    if args.resnet_logits is not None:
        logits = np.load(args.resnet_logits, allow_pickle=False)
    else:
        logits = image_logits(ordered, args.images_dir, args.weights_file, device)
    if logits.shape != (len(ordered), 1000):
        raise ValueError("Expected one row of 1000 ResNet-50 logits per item")
    features = compress_image_logits(logits, args.seed, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(target, features, allow_pickle=False)


if __name__ == "__main__":
    main()
