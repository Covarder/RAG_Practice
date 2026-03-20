import json
import os
import random
from typing import Dict, List

from sentence_transformers import InputExample


SEED = 42


BASE_RECORDS: List[Dict] = [
    {
        "query": "什么是FedAvg算法？",
        "pos": "Federated Averaging (FedAvg) aggregates local model updates by weighted averaging over selected clients.",
        "neg": "Stochastic Gradient Descent (SGD) assumes centralized training data and does not enforce client-level privacy.",
        "domain": "federated_learning",
        "difficulty": "easy",
        "source": "synthetic_fl_seed",
    },
    {
        "query": "联邦学习如何处理Non-IID数据？",
        "pos": "Methods such as FedProx constrain local optimization to reduce client drift under statistical heterogeneity.",
        "neg": "System heterogeneity only describes differences in hardware speed and network bandwidth.",
        "domain": "federated_learning",
        "difficulty": "medium",
        "source": "synthetic_fl_seed",
    },
    {
        "query": "差分隐私在联邦学习中的作用是什么？",
        "pos": "Differential Privacy protects user data by injecting calibrated noise into gradients or model parameters.",
        "neg": "Homomorphic Encryption allows computation on ciphertexts and is always cheaper than Differential Privacy.",
        "domain": "federated_learning",
        "difficulty": "hard",
        "source": "synthetic_fl_seed",
    },
    {
        "query": "自动驾驶中的联邦学习为什么需要模型个性化？",
        "pos": "Personalized FL improves robustness across cities because traffic distributions and sensor settings vary by region.",
        "neg": "Personalization is unnecessary because autonomous driving data is naturally IID across all cities.",
        "domain": "autonomous_driving",
        "difficulty": "medium",
        "source": "synthetic_fl_seed",
    },
    {
        "query": "车联网场景下如何降低联邦学习通信开销？",
        "pos": "Compression, sparsification, and partial client participation reduce communication overhead in vehicular FL.",
        "neg": "Edge deployment alone guarantees minimal model update payload regardless of protocol design.",
        "domain": "intelligent_transportation",
        "difficulty": "medium",
        "source": "synthetic_fl_seed",
    },
    {
        "query": "什么是梯度泄露攻击？",
        "pos": "Gradient leakage attacks reconstruct private training signals from shared model updates.",
        "neg": "Model poisoning only means adding Gaussian noise for differential privacy.",
        "domain": "federated_learning",
        "difficulty": "hard",
        "source": "synthetic_fl_seed",
    },
    {
        "query": "跨城交通流预测为什么适合联邦迁移学习？",
        "pos": "Federated transfer learning helps align city-specific patterns while preserving local privacy constraints.",
        "neg": "Cross-city transfer always requires raw data pooling into a central cloud before training.",
        "domain": "intelligent_transportation",
        "difficulty": "hard",
        "source": "synthetic_fl_seed",
    },
    {
        "query": "纵向联邦学习VFL的典型场景是什么？",
        "pos": "Vertical FL is suitable when organizations share user IDs but hold different feature spaces.",
        "neg": "Horizontal FL is used when sample IDs do not overlap and feature spaces are disjoint.",
        "domain": "federated_learning",
        "difficulty": "easy",
        "source": "synthetic_fl_seed",
    },
]


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _write_jsonl(path: str, rows: List[Dict]) -> None:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Warning: 第 {line_num} 行格式错误，跳过。")
    return rows


def create_federated_learning_data(file_path: str, repeats: int = 40, seed: int = SEED) -> List[Dict]:
    """生成训练原始数据（jsonl），并返回样本列表。"""
    rng = random.Random(seed)
    rows: List[Dict] = []

    for idx in range(repeats):
        batch = [dict(x) for x in BASE_RECORDS]
        rng.shuffle(batch)
        for rec in batch:
            out = dict(rec)
            out["id"] = f"fl-{idx:03d}-{len(rows):05d}"
            rows.append(out)

    _write_jsonl(file_path, rows)
    print(f"数据生成完毕：共 {len(rows)} 条样本已写入 {file_path}。")
    return rows


def build_splits(
    all_data_path: str,
    output_dir: str,
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
    seed: int = SEED,
) -> Dict[str, str]:
    """按 domain + difficulty 组合分层切分 train/dev/test。"""
    rows = _read_jsonl(all_data_path)
    rng = random.Random(seed)

    groups: Dict[str, List[Dict]] = {}
    for row in rows:
        key = f"{row.get('domain', 'unknown')}|{row.get('difficulty', 'unknown')}"
        groups.setdefault(key, []).append(row)

    train_rows: List[Dict] = []
    dev_rows: List[Dict] = []
    test_rows: List[Dict] = []

    for bucket in groups.values():
        rng.shuffle(bucket)
        n = len(bucket)
        n_train = int(n * train_ratio)
        n_dev = int(n * dev_ratio)
        n_test = n - n_train - n_dev
        if n_test <= 0 and n >= 3:
            n_test = 1
            if n_train > 1:
                n_train -= 1
            else:
                n_dev = max(0, n_dev - 1)

        train_rows.extend(bucket[:n_train])
        dev_rows.extend(bucket[n_train : n_train + n_dev])
        test_rows.extend(bucket[n_train + n_dev : n_train + n_dev + n_test])

    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.jsonl")
    dev_path = os.path.join(output_dir, "dev.jsonl")
    test_path = os.path.join(output_dir, "test.jsonl")

    _write_jsonl(train_path, train_rows)
    _write_jsonl(dev_path, dev_rows)
    _write_jsonl(test_path, test_rows)

    print(
        "切分完成: train={} dev={} test={}".format(
            len(train_rows), len(dev_rows), len(test_rows)
        )
    )
    return {"train": train_path, "dev": dev_path, "test": test_path}


def ensure_dataset(
    all_data_path: str,
    split_dir: str,
    repeats: int = 40,
    seed: int = SEED,
) -> Dict[str, str]:
    """确保数据集存在；不存在则自动生成并切分。"""
    train_path = os.path.join(split_dir, "train.jsonl")
    dev_path = os.path.join(split_dir, "dev.jsonl")
    test_path = os.path.join(split_dir, "test.jsonl")

    if not os.path.exists(all_data_path):
        create_federated_learning_data(all_data_path, repeats=repeats, seed=seed)

    if not (os.path.exists(train_path) and os.path.exists(dev_path) and os.path.exists(test_path)):
        return build_splits(all_data_path, split_dir, seed=seed)

    return {"train": train_path, "dev": dev_path, "test": test_path}


def load_train_data(file_path: str):
    """读取 jsonl 并转成 Sentence-Transformers 的 InputExample 列表。"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"训练文件不存在: {file_path}")

    train_examples = []
    print(f"正在加载训练数据: {file_path} ...")

    for data in _read_jsonl(file_path):
        query = data.get("query")
        pos = data.get("pos")
        neg = data.get("neg")
        pos_text = pos[0] if isinstance(pos, list) and pos else pos
        neg_text = neg[0] if isinstance(neg, list) and neg else neg

        if not query or not pos_text:
            continue

        if neg_text:
            train_examples.append(InputExample(texts=[query, pos_text, neg_text]))
        else:
            train_examples.append(InputExample(texts=[query, pos_text]))


    print(f"成功加载 {len(train_examples)} 条训练样本。")
    return train_examples