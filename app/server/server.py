import uvicorn
import sys
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.chains.rag_chain import build_advanced_rag_chain
from app.retrieval.runtime_context import set_request_context, reset_request_context
app = FastAPI(title="智能知识决策系统 - 增强版")
class QueryRequest(BaseModel):
    session_id: str = "default"
    query: str
    filters: dict = Field(default_factory=dict)
    route_hint: str | None = None
class Citation(BaseModel):
    source: str
    filename: str
    chunk_id: int | None = None
    page: int | None = None
    channel: str | None = None
class Evidence(BaseModel):
    source: str
    chunk_id: int | None = None
    quote: str
    channel: str | None = None
class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    confidence: float = 0.0


class RagApiService:
    """API 请求处理服务，负责会话记忆与响应结构化。"""

    def __init__(self):
        self.chain = None
        self.chat_histories = {}

    def get_chain(self):
        if self.chain is None:
            self.chain = build_advanced_rag_chain()
        return self.chain

    @staticmethod
    def extract_context_docs(result: dict):
        context_docs = result.get("context", [])
        return context_docs if isinstance(context_docs, list) else []

    @staticmethod
    def build_citations_and_evidence(context_docs: list, max_items: int = 3):
        citations: list[Citation] = []
        evidence: list[Evidence] = []
        seen = set()
        for doc in context_docs[:max_items]:
            metadata = dict(getattr(doc, "metadata", {}) or {})
            source = str(metadata.get("source") or metadata.get("filename") or "unknown_source")
            filename = str(metadata.get("filename") or source.split("/")[-1].split("\\")[-1])
            chunk_id = metadata.get("chunk_id")
            page = metadata.get("page_number") or metadata.get("page")
            channel = metadata.get("retrieval_channel")
            citation_key = f"{source}::{chunk_id}"
            if citation_key not in seen:
                seen.add(citation_key)
                citations.append(
                    Citation(
                        source=source,
                        filename=filename,
                        chunk_id=chunk_id,
                        page=page,
                        channel=channel,
                    )
                )
            quote = (getattr(doc, "page_content", "") or "").strip().replace("\n", " ")
            if len(quote) > 220:
                quote = quote[:220] + "..."
            evidence.append(Evidence(source=source, chunk_id=chunk_id, quote=quote, channel=channel))
        return citations, evidence

    @staticmethod
    def estimate_confidence(answer: str, citations: list[Citation], evidence: list[Evidence]) -> float:
        if not evidence:
            return 0.1
        score = 0.35
        score += min(0.35, 0.12 * len(evidence))
        score += min(0.2, 0.07 * len(citations))
        if "不知道" in answer or "无法" in answer:
            score -= 0.2
        return max(0.0, min(0.95, round(score, 3)))

    def analyze_query(self, request: QueryRequest) -> QueryResponse:
        session_id = request.session_id
        if session_id not in self.chat_histories:
            self.chat_histories[session_id] = []
        history = self.chat_histories[session_id]

        context_tokens = set_request_context(filters=request.filters, route_hint=request.route_hint)
        try:
            result = self.get_chain().invoke(
                {
                    "input": request.query,
                    "chat_history": history,
                }
            )
        finally:
            reset_request_context(context_tokens)

        answer = result.get("answer", "未生成有效答案。")
        context_docs = self.extract_context_docs(result)
        citations, evidence = self.build_citations_and_evidence(context_docs)
        confidence = self.estimate_confidence(answer, citations, evidence)

        history.extend([
            HumanMessage(content=request.query),
            AIMessage(content=answer),
        ])
        self.chat_histories[session_id] = history[-6:]

        return QueryResponse(
            answer=answer,
            citations=citations,
            evidence=evidence,
            confidence=confidence,
        )


SERVICE = RagApiService()
@app.get("/")
def read_root():
    return {"message": "智能决策系统服务已运行，请访问 /docs 查看文档"}
@app.post("/analyze", response_model=QueryResponse)
async def analyze_query(request: QueryRequest):
    return SERVICE.analyze_query(request)
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
