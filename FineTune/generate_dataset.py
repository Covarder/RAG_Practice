import argparse
import json
import os

import FineTune.Tune_config as config
from FineTune.data_utils import ensure_dataset


def _count_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FineTune triplet dataset and train/dev/test splits")
    parser.add_argument("--repeats", type=int, default=config.DATA_REPEATS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    os.makedirs(config.DATA_DIR, exist_ok=True)
    splits = ensure_dataset(
        all_data_path=config.RAW_DATA_FILE,
        split_dir=config.DATA_DIR,
        repeats=args.repeats,
        seed=args.seed,
    )

    summary = {
        "raw": _count_lines(config.RAW_DATA_FILE),
        "train": _count_lines(splits["train"]),
        "dev": _count_lines(splits["dev"]),
        "test": _count_lines(splits["test"]),
        "raw_file": config.RAW_DATA_FILE,
        "train_file": splits["train"],
        "dev_file": splits["dev"],
        "test_file": splits["test"],
    }

    print("[dataset] generated summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

