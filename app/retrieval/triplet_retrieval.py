import re
from collections import defaultdict
from copy import deepcopy
from langchain_core.documents import Document
from app.core.config import Config


_TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_\-]+|[\u4e00-\u9fff]{2,}")
_RELATION_HINTS = {
    "challenges": "challenge",
    "挑战": "challenge",
    "improve": "improve",
    "提升": "improve",
    "privacy": "privacy",
    "隐私": "privacy",
    "communication": "communication",
    "通信": "communication",
    "non-iid": "non_iid",
    "异构": "heterogeneity",
}


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_PATTERN.findall(text or "")]


def extract_triplets(text: str, min_entity_len: int | None = None) -> list[tuple[str, str, str]]:
    """从文本中抽取轻量三元组 (head, relation, tail)。"""
    min_len = min_entity_len or Config.GRAPH_TRIPLET_MIN_ENTITY_LEN
    tokens = _tokenize(text)
    if len(tokens) < 3:
        return []

    triplets = []
    for idx in range(len(tokens) - 2):
        head = tokens[idx]
        mid = tokens[idx + 1]
        tail = tokens[idx + 2]
        if len(head) < min_len or len(tail) < min_len:
            continue
        relation = _RELATION_HINTS.get(mid, "related_to")
        triplets.append((head, relation, tail))

    # 去重并保序
    unique = []
    seen = set()
    for triplet in triplets:
        if triplet in seen:
            continue
        seen.add(triplet)
        unique.append(triplet)
    return unique


class TripletGraphRetriever:
    """基于三元组的本地图检索器，可补充 hybrid 检索证据。"""

    def __init__(self, documents: list[Document], top_k: int = 2, min_score: float = 1.0):
        self.documents = documents
        self.top_k = max(1, int(top_k))
        self.min_score = float(min_score)
        self.entity_to_doc_ids: dict[str, set[int]] = defaultdict(set)
        self.doc_triplets: dict[int, list[tuple[str, str, str]]] = {}
        self.source_to_doc_ids: dict[str, list[int]] = defaultdict(list)
        self._build()

    def _build(self) -> None:
        for idx, doc in enumerate(self.documents):
            metadata = dict(doc.metadata or {})
            source = str(metadata.get("source") or metadata.get("filename") or "unknown_source")
            self.source_to_doc_ids[source].append(idx)

            content = getattr(doc, "page_content", "") or ""
            triplets = extract_triplets(content)
            self.doc_triplets[idx] = triplets
            for head, _, tail in triplets:
                self.entity_to_doc_ids[head].add(idx)
                self.entity_to_doc_ids[tail].add(idx)

    def query(self, query_text: str) -> list[Document]:
        query_tokens = _tokenize(query_text)
        if not query_tokens:
            return []

        scores: dict[int, float] = defaultdict(float)
        for token in query_tokens:
            for doc_id in self.entity_to_doc_ids.get(token, set()):
                scores[doc_id] += 1.0

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        result = []
        for doc_id, score in ranked:
            if score < self.min_score:
                continue
            cloned = deepcopy(self.documents[doc_id])
            metadata = dict(cloned.metadata or {})
            metadata["graph_score"] = float(score)
            metadata["retrieval_channel"] = "graph_triplet"
            metadata["triplet_hits"] = [
                {"h": h, "r": r, "t": t} for (h, r, t) in self.doc_triplets.get(doc_id, [])[:5]
            ]
            cloned.metadata = metadata
            result.append(cloned)
            if len(result) >= self.top_k:
                break
        return result

    def get_docs_by_source(self, source: str, top_k: int = 1) -> list[Document]:
        doc_ids = self.source_to_doc_ids.get(source, [])
        return [deepcopy(self.documents[idx]) for idx in doc_ids[:top_k]]

    def all_triplets(self) -> list[dict]:
        rows = []
        for doc_id, triplets in self.doc_triplets.items():
            metadata = dict(self.documents[doc_id].metadata or {})
            source = str(metadata.get("source") or metadata.get("filename") or "unknown_source")
            for head, relation, tail in triplets:
                rows.append(
                    {
                        "head": head,
                        "relation": relation,
                        "tail": tail,
                        "source": source,
                        "doc_id": doc_id,
                    }
                )
        return rows

