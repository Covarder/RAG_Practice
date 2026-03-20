import os
import sys
import tempfile
from pathlib import Path

# Allow running this script directly from repository root.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.crawler.paper_crawler import deduplicate_records, enrich_records, export_ingest_markdown_docs


class CrawlerSmokeTester:
    """Crawler 数据处理冒烟测试。"""

    def __init__(self) -> None:
        # 冒烟测试类无实例状态。
        pass

    @staticmethod
    def run() -> None:
        records = [
            {
                "source": "arxiv",
                "query": "federated learning",
                "paper_id": "1234.5678",
                "title": "Federated Learning for Traffic Prediction",
                "abstract": "a",
                "year": 2024,
                "venue": "arXiv",
                "doi": "",
                "url": "u1",
                "pdf_url": "p1",
                "authors": ["Alice", "Bob"],
            },
            {
                "source": "semanticscholar",
                "query": "federated learning",
                "paper_id": "abc",
                "title": "Federated Learning for Traffic Prediction",
                "abstract": "b",
                "year": 2024,
                "venue": "TITS",
                "doi": "",
                "url": "u2",
                "pdf_url": "p2",
                "authors": ["Charlie"],
            },
        ]

        deduped, stats = deduplicate_records(records, ["doi", "title_norm", "url"])
        enriched = enrich_records(deduped)

        assert len(deduped) == 1, "dedup by normalized title should keep one record"
        assert stats["raw_count"] == 2, "raw count should be tracked"
        assert stats["removed_count"] == 1, "removed count should be tracked"
        assert stats["removed_by_type"].get("title_norm", 0) == 1, "removed_by_type should count title dedup"
        assert "title_norm" in enriched[0], "title_norm should be added"
        assert "topic_tags" in enriched[0], "topic_tags should be added"
        assert enriched[0]["dedup_key_type"] == "title_norm", "dedup key type should be stored"
        assert "collected_at" in enriched[0], "collected_at should be added"
        assert isinstance(enriched[0]["authors"], str), "authors should be joined as string"

        with tempfile.TemporaryDirectory(prefix="crawler_smoke_") as tmpdir:
            exported = export_ingest_markdown_docs(tmpdir, enriched)
            files = list(Path(tmpdir).glob("*.md"))
            assert exported == 1, "should export one markdown doc"
            assert len(files) == 1, "markdown file should be created"
            assert "Federated Learning" in files[0].read_text(encoding="utf-8"), "doc should contain title"

        print("crawler smoke test passed")


def main() -> None:
    CrawlerSmokeTester.run()


if __name__ == "__main__":
    main()
