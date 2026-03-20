import json
import re
from pathlib import Path
from app.core.config import Config


BASE_DIR = Path(__file__).resolve().parent


def _resolve_from_file(relative_or_abs_path: str) -> Path:
    path_obj = Path(relative_or_abs_path)
    if path_obj.is_absolute():
        return path_obj
    return (BASE_DIR / path_obj).resolve()


def _load_lexicon() -> dict:
    lexicon_path = _resolve_from_file(Config.FL_LEXICON_PATH)
    if not lexicon_path.exists():
        return {"aliases": {}, "cn_expansions": {}, "domain_terms": []}
    with open(lexicon_path, "r", encoding="utf-8") as f:
        return json.load(f)


class QueryRewriteService:
    """基于术语词表的轻量查询重写服务。"""

    def __init__(self, lexicon: dict | None = None) -> None:
        self.lexicon = lexicon or _load_lexicon()

    def rewrite_query(self, query: str) -> tuple[str, dict]:
        raw = (query or "").strip()
        if not raw or not Config.QUERY_REWRITE_ENABLED:
            return raw, {"rewritten": False, "added_terms": []}

        rewritten = raw
        added_terms = []

        aliases = self.lexicon.get("aliases", {})
        for short, full in aliases.items():
            pattern = r"(?<![A-Za-z0-9])" + re.escape(short) + r"(?![A-Za-z0-9])"
            if re.search(pattern, rewritten, flags=re.IGNORECASE):
                rewritten = re.sub(pattern, full, rewritten, flags=re.IGNORECASE)
                added_terms.append(full)

        cn_expansions = self.lexicon.get("cn_expansions", {})
        for key, full in cn_expansions.items():
            if key in rewritten and full not in rewritten:
                rewritten = rewritten + f"；{full}"
                added_terms.append(full)

        normalized = rewritten.lower()
        for term in self.lexicon.get("domain_terms", []):
            if term in normalized:
                continue
            if ("联邦" in raw and "federated learning" not in normalized) or (
                "traffic" in normalized and "cross-city traffic prediction" not in normalized
            ):
                rewritten = rewritten + f"; {term}"
                normalized = rewritten.lower()
                added_terms.append(term)
                if len(added_terms) >= 3:
                    break

        return rewritten, {"rewritten": rewritten != raw, "added_terms": added_terms}


REWRITE_SERVICE = QueryRewriteService()


def rewrite_query(query: str) -> tuple[str, dict]:
    return REWRITE_SERVICE.rewrite_query(query)


