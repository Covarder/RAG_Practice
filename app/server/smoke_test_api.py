import json
import uuid
import requests


class ApiSmokeTester:
    """API 冒烟测试器。"""

    def __init__(self, api_url: str = "http://localhost:8080/analyze") -> None:
        self.api_url = api_url

    def run(self):
        session_id = str(uuid.uuid4())
        payload = {
            "session_id": session_id,
            "query": "联邦学习在跨城交通预测中的核心挑战有哪些？",
        }

        resp = requests.post(self.api_url, json=payload, timeout=60)
        print(f"status={resp.status_code}")

        data = resp.json()
        print(
            json.dumps(
                {
                    "answer_preview": (data.get("answer", "") or "")[:160],
                    "citations_count": len(data.get("citations", [])),
                    "evidence_count": len(data.get("evidence", [])),
                    "confidence": data.get("confidence"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )


def main():
    ApiSmokeTester().run()


if __name__ == "__main__":
    main()

