import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def read_titles(path: Path) -> list[str]:
    """读取按物品行号对齐的标题，并保留原来的小写转换。"""
    frame = pd.read_csv(path).sort_values("sid")
    if not len(frame) or frame["sid"].tolist() != list(range(len(frame))):
        raise ValueError("titles.csv must have one row for each zero-based item ID")
    titles = []
    for title in frame["title"]:
        titles.append(title.lower() if isinstance(title, str) else " ")
    return titles


def encode_titles(titles: list[str], model_dir: Path, device: torch.device) -> np.ndarray:
    """使用冻结的 T5-base 编码器生成逐物品平均池化向量。"""
    from transformers import AutoTokenizer, T5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = T5EncoderModel.from_pretrained(model_dir, local_files_only=True)
    model.to(device)
    model.eval()
    embeddings = []
    with torch.no_grad():
        for title in tqdm(titles, unit="item"):
            tokens = tokenizer(
                title, add_special_tokens=True, return_attention_mask=True,
                return_tensors="pt", max_length=200, truncation=True,
            )
            output = model(
                input_ids=tokens.input_ids.to(device),
                attention_mask=tokens.attention_mask.to(device),
            )
            embeddings.append(output.last_hidden_state.mean(dim=1).cpu().numpy())
    features = np.concatenate(embeddings, axis=0)
    if features.shape[1] != 768:
        raise ValueError("Expected the 768-dimensional output of T5-base")
    return features


def main() -> None:
    """将标题编码为 MACO 训练使用的文本特征文件。"""
    parser = argparse.ArgumentParser(description="Encode Beauty titles with T5-base")
    parser.add_argument("--titles", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    target = args.output_dir / "text_features.npy"
    if target.exists():
        raise FileExistsError(target)
    titles = read_titles(args.titles)
    features = encode_titles(titles, args.model_dir, torch.device(args.device))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(target, features, allow_pickle=False)


if __name__ == "__main__":
    main()
