import re
from collections import defaultdict
from copy import deepcopy
from langchain_core.documents import Document


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_\-]+|[\u4e00-\u9fff]{2,}")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "about",
    "based", "using", "use", "are", "was", "were", "have", "has", "had",
    "论文", "研究", "方法", "结果", "我们", "你", "我", "以及", "进行",
}


def _tokenize(text: str) -> list[str]:
    tokens = [t.lower() for t in _TOKEN_PATTERN.findall(text or "")]
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


class LightweightGraphRetriever:
    """轻量图检索：基于 token-doc 连接关系，为查询补充可解释证据。"""

    def __init__(self, documents: list[Document], top_k: int = 2, min_score: float = 1.0):
        self.documents = documents
        self.top_k = max(1, int(top_k))
        self.min_score = float(min_score)
        self.token_to_doc_ids: dict[str, set[int]] = defaultdict(set)
        self._build()

    def _build(self) -> None:
        for idx, doc in enumerate(self.documents):
            content_tokens = set(_tokenize(getattr(doc, "page_content", "")))
            metadata_tokens = set(_tokenize(" ".join(map(str, (doc.metadata or {}).values()))))
            for token in content_tokens | metadata_tokens:
                self.token_to_doc_ids[token].add(idx)

    def query(self, query_text: str) -> list[Document]:
        query_tokens = _tokenize(query_text)
        if not query_tokens:
            return []

        scores: dict[int, float] = defaultdict(float)
        for token in query_tokens:
            for doc_id in self.token_to_doc_ids.get(token, set()):
                scores[doc_id] += 1.0

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        result = []
        for doc_id, score in ranked:
            if score < self.min_score:
                continue
            cloned = deepcopy(self.documents[doc_id])
            metadata = dict(cloned.metadata or {})
            metadata["graph_score"] = float(score)
            metadata["retrieval_channel"] = "graph"
            cloned.metadata = metadata
            result.append(cloned)
            if len(result) >= self.top_k:
                break
        return result

