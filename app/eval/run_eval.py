import json
from pathlib import Path
import requests
from app.core.config import Config
from app.eval.metrics import hit_rate, evidence_consistency, refusal_quality


BASE_DIR = Path(__file__).resolve().parent


class EvalRunner:
    """离线评测执行器。"""

    @staticmethod
    def _resolve_from_file(relative_or_abs_path: str) -> Path:
        path_obj = Path(relative_or_abs_path)
        if path_obj.is_absolute():
            return path_obj
        return (BASE_DIR / path_obj).resolve()

    def load_dataset(self) -> list[dict]:
        dataset_path = self._resolve_from_file(Config.EVAL_DATASET_PATH)
        rows = []
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows

    def evaluate(self) -> dict:
        dataset = self.load_dataset()
        detailed = []
        for idx, sample in enumerate(dataset, start=1):
            payload = {
                "session_id": f"eval_{idx}",
                "query": sample["query"],
            }
            resp = requests.post(
                Config.EVAL_API_URL,
                json=payload,
                timeout=Config.EVAL_TIMEOUT_SECONDS,
            )
            resp.raise_for_status()
            data = resp.json()

            pred_sources = [item.get("filename", "") for item in data.get("citations", [])]
            evidence_quotes = [item.get("quote", "") for item in data.get("evidence", [])]
            detailed.append(
                {
                    "id": sample.get("id", idx),
                    "query": sample["query"],
                    "expected_sources": sample.get("expected_sources", []),
                    "should_refuse": sample.get("should_refuse", False),
                    "pred_sources": pred_sources,
                    "evidence_quotes": evidence_quotes,
                    "answer": data.get("answer", ""),
                    "confidence": data.get("confidence", 0.0),
                }
            )

        return {
            "samples": len(detailed),
            "hit_rate": hit_rate(detailed),
            "evidence_consistency": evidence_consistency(detailed),
            "refusal_quality": refusal_quality(detailed),
            "details": detailed,
        }


_EVAL_RUNNER = EvalRunner()


def load_dataset() -> list[dict]:
    return _EVAL_RUNNER.load_dataset()


def evaluate() -> dict:
    return _EVAL_RUNNER.evaluate()


def main() -> None:
    result = evaluate()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

