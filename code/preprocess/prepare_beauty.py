import argparse
from ast import literal_eval
from collections.abc import Iterator
import gzip
import json
from pathlib import Path
import pickle

import pandas as pd


Split = tuple[list[list[int]], list[list[float]]]
INTERACTION_COLUMNS = ["uid", "sid", "timestamp"]


def records(path: Path) -> Iterator[dict]:
    """逐行读取 Amazon 评论或物品元数据。"""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                value = literal_eval(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected a record in {path}")
            yield value


def interactions(reviews: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """按首次出现顺序映射用户和物品，再按时间排序。"""
    users = {}
    items = {}
    rows = []
    for review in records(reviews):
        user = users.setdefault(review["reviewerID"], len(users))
        item = items.setdefault(review["asin"], len(items))
        rows.append((user, item, review["unixReviewTime"]))
    if not rows:
        raise ValueError("No reviews found")
    frame = pd.DataFrame(rows, columns=INTERACTION_COLUMNS)
    return frame.sort_values("timestamp", kind="quicksort"), items


def preserve_reference_order(frame: pd.DataFrame, reference: Path) -> pd.DataFrame:
    """核对交互记录后保留同一时间戳内的归档顺序。"""
    published = pd.read_csv(reference)[INTERACTION_COLUMNS]
    if not published["timestamp"].is_monotonic_increasing:
        raise ValueError("The reference interactions must be in chronological order")
    actual = frame.sort_values(INTERACTION_COLUMNS, ignore_index=True)
    expected = published.sort_values(INTERACTION_COLUMNS, ignore_index=True)
    if not actual.equals(expected):
        raise ValueError("Raw reviews do not map to the same interactions as the reference")
    return published


def sequence_splits(interactions: pd.DataFrame) -> tuple[Split, Split, Split]:
    """按每名用户的倒数第二项和最后一项生成验证集与测试集。"""
    frame = interactions.copy()
    elapsed = frame["timestamp"] - frame["timestamp"].min()
    frame["timestamp"] = elapsed / (10 * 3600)
    train: Split = ([], [])
    valid: Split = ([], [])
    test: Split = ([], [])
    destinations = (train, valid, test)
    ranges = (slice(None, -2), slice(-2, -1), slice(-1, None))
    for user, group in frame.groupby("uid", sort=True):
        if len(group) < 3:
            raise ValueError(f"At least three interactions are required for user {user}")
        items = (group["sid"] + 1).tolist()
        times = group["timestamp"].tolist()
        for (ids, stamps), part in zip(destinations, ranges):
            ids.append(items[part])
            stamps.append(times[part])
    return destinations


def item_titles(metadata: Path, items: dict[str, int]) -> pd.DataFrame:
    """按训练向量的物品行号排列标题。"""
    titles = {}
    for record in records(metadata):
        asin = record["asin"]
        if asin in items:
            titles[asin] = record.get("title", "")
    ordered = [""] * len(items)
    for asin, index in items.items():
        ordered[index] = titles.get(asin, "")
    return pd.DataFrame({"sid": range(len(items)), "title": ordered})


def main() -> None:
    """从原始 Beauty 文件生成训练数据和编码所需的物品索引。"""
    parser = argparse.ArgumentParser(description="Prepare Amazon Beauty interactions and item IDs")
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--reference-order", type=Path,
                        help="preserve the archived order of timestamp ties after checking all mapped interactions")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output = args.output_dir
    names = ("data.csv", "seq_processed.pkl", "i2id.json", "titles.csv")
    for name in names:
        if (output / name).exists():
            raise FileExistsError(output / name)

    frame, items = interactions(args.reviews)
    if args.reference_order is not None:
        frame = preserve_reference_order(frame, args.reference_order)
    splits = sequence_splits(frame)
    titles = item_titles(args.metadata, items)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "data.csv", index=False, lineterminator="\n")
    titles.to_csv(output / "titles.csv", index=False, lineterminator="\n")
    (output / "i2id.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    with (output / "seq_processed.pkl").open("wb") as stream:
        for split in splits:
            pickle.dump(split, stream, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
