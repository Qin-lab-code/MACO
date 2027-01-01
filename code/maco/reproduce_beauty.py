import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean, stdev
import subprocess
import sys


def verify_inputs(dataset: Path, hashes: dict[str, str]) -> None:
    """校验五次实验使用的 Beauty 输入文件。"""
    for name, expected in hashes.items():
        path = dataset / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            if path.suffix == ".csv":
                for line in stream:
                    digest.update(line.replace(b"\r\n", b"\n"))
            else:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Input does not match the Beauty release: {path}")


def run_seed(entry: Path, output: Path, seed: int, gpu: str, *, deterministic: bool = False) -> dict:
    """运行一个种子并读取验证集选定轮次的测试指标。"""
    output.mkdir()
    metrics_file = output / "metrics.json"
    command = [
        sys.executable, "-B", "-u", str(entry), "--seed", str(seed),
        "--gpu", gpu, "--metrics-json", str(metrics_file),
    ]
    if deterministic:
        command.append("--deterministic")
    print(f"正在训练种子 {seed}", flush=True)
    with (output / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=output, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads(metrics_file.read_text(encoding="utf-8"))


def summarize(rows: list[list[str]]) -> tuple[list[str], list[str]]:
    """按论文主表口径计算五个种子的均值与样本标准差。"""
    means, deviations = [], []
    for column in zip(*rows):
        values = list(map(float, column))
        means.append(f"{fmean(values):.4f}")
        deviations.append(f"{stdev(values):.4f}")
    return means, deviations


def write_report(output: Path, rows: dict[str, list[str]], reference: dict) -> bool:
    """输出每个种子的结果并对照论文主表。"""
    means, deviations = summarize(list(rows.values()))
    metrics = reference["metric_order"]
    with (output / "per_seed.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Seed", *metrics])
        for seed, row in rows.items():
            writer.writerow([seed, *row])

    summary = {
        "metric_order": metrics,
        "mean": means,
        "sample_sd": deviations,
        "paper_mean": reference["paper_mean"],
        "paper_sample_sd": reference["paper_sample_sd"],
        "per_seed_matches": {seed: row == reference["per_seed"][seed] for seed, row in rows.items()},
    }
    matches = means == reference["paper_mean"] and deviations == reference["paper_sample_sd"]
    summary["paper_table_matches"] = matches
    report = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return matches


def main() -> None:
    """顺序复跑 Beauty 的五个随机种子并比较论文结果。"""
    parser = argparse.ArgumentParser(description="Reproduce the five-seed MACO Beauty result")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/beauty"))
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    reference_file = code / "beauty_reference.json"
    reference = json.loads(reference_file.read_text(encoding="utf-8"))
    data = code.parents[1] / "dataset" / reference["dataset"]
    verify_inputs(data, reference["inputs_sha256"])
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    rows = {}
    for seed in sorted(reference["per_seed"]):
        report = run_seed(code / "main.py", output / seed, int(seed), args.gpu,
                          deterministic=args.deterministic)
        expected_identity = (reference["dataset"], int(seed))
        if (report["dataset"], report["seed"]) != expected_identity:
            raise ValueError(f"Unexpected run identity for seed {seed}")
        rows[seed] = [f"{report['metrics'][name]:.4f}" for name in reference["metric_order"]]
    if not write_report(output, rows, reference):
        raise SystemExit("复跑统计未逐项匹配主表，详情见 summary.json")


if __name__ == "__main__":
    main()
