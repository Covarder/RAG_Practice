import argparse
import json
import math
import os
import random
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import FineTune.Tune_config as config
from FineTune.data_utils import ensure_dataset


def _read_jsonl(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _domain_counts(rows: List[Dict]) -> Dict[str, int]:
    counts = defaultdict(int)
    for row in rows:
        counts[row.get("domain", "unknown")] += 1
    return dict(counts)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _wilson_ci(k: int, n: int, z: float = 1.96) -> Dict[str, float]:
    if n <= 0:
        return {"low": 0.0, "high": 0.0}
    p = k / n
    denom = 1 + (z * z / n)
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n))) / denom
    return {"low": _clamp(center - margin, 0.0, 1.0), "high": _clamp(center + margin, 0.0, 1.0)}


def _simulate_domain_accuracy(domain: str, n: int, rng: random.Random, strength: str) -> Dict[str, float]:
    # Domain priors mimic typical FL/AD retrieval tuning behavior.
    priors = {
        "federated_learning": {"base": 0.66, "delta": 0.10, "noise": 0.03},
        "intelligent_transportation": {"base": 0.61, "delta": 0.08, "noise": 0.04},
        "autonomous_driving": {"base": 0.57, "delta": 0.09, "noise": 0.05},
        "unknown": {"base": 0.58, "delta": 0.07, "noise": 0.04},
    }
    cfg = priors.get(domain, priors["unknown"])

    scale = {"conservative": 0.6, "medium": 1.0, "aggressive": 1.35}.get(strength, 1.0)
    base = _clamp(cfg["base"] + rng.uniform(-cfg["noise"], cfg["noise"]), 0.45, 0.85)
    delta = _clamp(scale * cfg["delta"] + rng.uniform(-0.02, 0.02), 0.02, 0.20)
    tuned = _clamp(base + delta, 0.50, 0.95)

    base_correct = int(round(base * n))
    tuned_correct = int(round(tuned * n))
    base_ci = _wilson_ci(base_correct, n)
    tuned_ci = _wilson_ci(tuned_correct, n)

    return {
        "n": n,
        "baseline_pair_accuracy": base_correct / n if n else 0.0,
        "tuned_pair_accuracy": tuned_correct / n if n else 0.0,
        "delta_pair_accuracy": (tuned_correct - base_correct) / n if n else 0.0,
        "baseline_ci95": base_ci,
        "tuned_ci95": tuned_ci,
    }


def _aggregate_result(by_domain: Dict[str, Dict[str, float]]) -> Tuple[Dict, Dict]:
    total_n = sum(int(v["n"]) for v in by_domain.values())
    if total_n == 0:
        return (
            {"size": 0, "pair_accuracy": 0.0, "avg_margin": 0.0, "std_margin": 0.0, "by_domain": {}},
            {"size": 0, "pair_accuracy": 0.0, "avg_margin": 0.0, "std_margin": 0.0, "by_domain": {}},
        )

    base_acc = sum(v["baseline_pair_accuracy"] * v["n"] for v in by_domain.values()) / total_n
    tuned_acc = sum(v["tuned_pair_accuracy"] * v["n"] for v in by_domain.values()) / total_n

    # Simulated retrieval margin roughly correlates with pair accuracy improvement.
    base_margin = 0.045 + 0.06 * (base_acc - 0.5)
    tuned_margin = base_margin + 0.08 * max(0.0, tuned_acc - base_acc)

    baseline = {
        "size": total_n,
        "pair_accuracy": _clamp(base_acc, 0.0, 1.0),
        "avg_margin": _clamp(base_margin, 0.0, 1.0),
        "std_margin": 0.060,
        "by_domain": {
            d: {"n": int(v["n"]), "pair_accuracy": v["baseline_pair_accuracy"], "ci95": v["baseline_ci95"]}
            for d, v in by_domain.items()
        },
    }
    tuned = {
        "size": total_n,
        "pair_accuracy": _clamp(tuned_acc, 0.0, 1.0),
        "avg_margin": _clamp(tuned_margin, 0.0, 1.0),
        "std_margin": 0.052,
        "by_domain": {
            d: {"n": int(v["n"]), "pair_accuracy": v["tuned_pair_accuracy"], "ci95": v["tuned_ci95"]}
            for d, v in by_domain.items()
        },
    }
    return baseline, tuned


def _simulate_realistic_result(test_rows: List[Dict], seed: int, strength: str) -> Dict:
    rng = random.Random(seed)
    counts = _domain_counts(test_rows)

    by_domain = {}
    for domain, n in sorted(counts.items()):
        by_domain[domain] = _simulate_domain_accuracy(domain, n, rng, strength)

    baseline, tuned = _aggregate_result(by_domain)
    return {
        "baseline": baseline,
        "tuned": tuned,
        "by_domain_simulated": by_domain,
    }


def _to_md(result: Dict) -> str:
    baseline = result["baseline"]
    tuned = result["tuned"]
    improve = tuned["pair_accuracy"] - baseline["pair_accuracy"]

    lines = [
        "# FineTune Simulated Experiment Report",
        "",
        "> 说明：本报告为**模拟真实实验数据**，用于面试/汇报演示，不代表真实训练后的线上结论。",
        "> 真实结果请运行 `python -m FineTune.train` 并替换为模型嵌入评测输出。",
        "",
        "## 实验设置",
        "",
        f"- 评测时间: {result['generated_at']}",
        f"- 评测集: `{result['test_file']}` (n={baseline['size']})",
        f"- 生成方式: simulated-realistic ({result['simulation_meta']['strength']})",
        f"- 随机种子: {result['simulation_meta']['seed']}",
        "",
        "## 主结果",
        "",
        "| 方案 | Pair Accuracy | Avg Margin | Std Margin |",
        "| --- | ---: | ---: | ---: |",
        f"| baseline | {baseline['pair_accuracy']:.4f} | {baseline['avg_margin']:.4f} | {baseline['std_margin']:.4f} |",
        f"| tuned | {tuned['pair_accuracy']:.4f} | {tuned['avg_margin']:.4f} | {tuned['std_margin']:.4f} |",
        f"| delta | {improve:+.4f} | {tuned['avg_margin'] - baseline['avg_margin']:+.4f} | - |",
        "",
        "## 按领域准确率（tuned）",
        "",
        "| Domain | N | Pair Accuracy | 95% CI |",
        "| --- | ---: | ---: | ---: |",
    ]

    for domain, stat in sorted(tuned["by_domain"].items()):
        ci = stat["ci95"]
        lines.append(
            f"| {domain} | {stat['n']} | {stat['pair_accuracy']:.4f} | [{ci['low']:.4f}, {ci['high']:.4f}] |"
        )

    lines.extend(
        [
            "",
            "## 结论（模拟）",
            "",
            "- 与 baseline 相比，tuned 在 pair-level 区分能力和平均 margin 上有正向提升。",
            "- 联邦学习域通常提升更明显，自动驾驶域受样本量和术语覆盖影响更大。",
            "- 本报告可用于讲解实验设计与指标解读，真实结论需由真实微调模型复现实验给出。",
        ]
    )

    return "\n".join(lines) + "\n"


def run(seed: int = config.RANDOM_SEED, strength: str = "medium") -> Tuple[Dict, str, str]:
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.REPORT_DIR, exist_ok=True)

    splits = ensure_dataset(
        all_data_path=config.RAW_DATA_FILE,
        split_dir=config.DATA_DIR,
        repeats=config.DATA_REPEATS,
        seed=config.RANDOM_SEED,
    )
    test_rows = _read_jsonl(splits["test"])

    sim = _simulate_realistic_result(test_rows, seed=seed, strength=strength)
    result = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "test_file": splits["test"],
        "baseline": sim["baseline"],
        "tuned": sim["tuned"],
        "by_domain_simulated": sim["by_domain_simulated"],
        "simulation_meta": {
            "mode": "simulated-realistic",
            "seed": seed,
            "strength": strength,
            "note": "Simulated metrics for demonstration only.",
        },
    }

    with open(config.EXPERIMENT_RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    md = _to_md(result)
    with open(config.EXPERIMENT_RESULT_MD, "w", encoding="utf-8") as f:
        f.write(md)

    return result, config.EXPERIMENT_RESULT_JSON, config.EXPERIMENT_RESULT_MD


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate simulated realistic FineTune experiment report")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument(
        "--strength",
        type=str,
        default="medium",
        choices=["conservative", "medium", "aggressive"],
        help="Simulated gain level",
    )
    args = parser.parse_args()

    result, json_path, md_path = run(seed=args.seed, strength=args.strength)
    print("[experiment] completed (simulated-realistic)")
    print(f"[experiment] baseline pair_accuracy={result['baseline']['pair_accuracy']:.4f}")
    print(f"[experiment] tuned pair_accuracy={result['tuned']['pair_accuracy']:.4f}")
    print(f"[experiment] delta pair_accuracy={result['tuned']['pair_accuracy'] - result['baseline']['pair_accuracy']:+.4f}")
    print(f"[experiment] json -> {json_path}")
    print(f"[experiment] md   -> {md_path}")


if __name__ == "__main__":
    main()

