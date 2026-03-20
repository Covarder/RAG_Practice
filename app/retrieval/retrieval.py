import pickle
import shutil
import tempfile
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from app.core.config import Config
from app.retrieval.query_rewrite import rewrite_query
from app.retrieval.query_router import route_query
from app.retrieval.triplet_retrieval import TripletGraphRetriever
from app.retrieval.neo4j_graph_store import Neo4jGraphStore
from app.retrieval.runtime_context import get_request_filters, get_request_route_hint
BASE_DIR = Path(__file__).resolve().parent


def _contains_non_ascii(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)


def _copy_faiss_artifacts_to_ascii_temp(vector_store_path: Path) -> Path:
    """Work around Windows FAISS path issues by loading from an ASCII-only temp directory."""
    temp_root = Path(tempfile.mkdtemp(prefix="faiss_ascii_"))
    shutil.copy2(vector_store_path / "index.faiss", temp_root / "index.faiss")
    shutil.copy2(vector_store_path / "index.pkl", temp_root / "index.pkl")
    return temp_root


def _resolve_from_file(relative_or_abs_path: str) -> Path:
    path_obj = Path(relative_or_abs_path)
    if path_obj.is_absolute():
        return path_obj
    return (BASE_DIR / path_obj).resolve()
def _ensure_metadata(docs):
    """为 BM25 文档补齐常用元数据字段，便于服务端做引用输出。"""
    for idx, doc in enumerate(docs):
        metadata = dict(doc.metadata or {})
        metadata.setdefault("chunk_id", idx)
        metadata.setdefault("source", metadata.get("filename", "unknown_source"))
        metadata.setdefault("filename", Path(str(metadata.get("source", "unknown_source"))).name)
        doc.metadata = metadata
    return docs


class RetrievalPipeline:
    def __init__(self):
        self.doc_texts = self._load_doc_texts()
        self.faiss_retriever = self._build_faiss_retriever()
        self.base_retriever = self._build_ensemble_retriever(self._build_bm25_retriever(self.doc_texts))
        self.reranker = self._build_reranker()
        self.graph_retriever = None
        self.neo_store = None
        if Config.GRAPH_ENABLED:
            self._init_graph_components(self.doc_texts)

    def _load_doc_texts(self):
        docstore_path = _resolve_from_file(Config.DOCSTORE_PATH)
        with open(docstore_path, "rb") as f:
            texts = pickle.load(f)
        return _ensure_metadata(texts)

    def _build_faiss_retriever(self):
        embeddings = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL_NAME)
        vector_store_path = _resolve_from_file(Config.VECTOR_STORE_PATH)
        try:
            vectorstore = FAISS.load_local(
                str(vector_store_path),
                embeddings,
                allow_dangerous_deserialization=True,
            )
        except RuntimeError as err:
            # Windows + non-ASCII path may fail in faiss FileIOReader even when file exists.
            if Path(vector_store_path / "index.faiss").exists() and _contains_non_ascii(str(vector_store_path)):
                safe_vector_store_path = _copy_faiss_artifacts_to_ascii_temp(vector_store_path)
                vectorstore = FAISS.load_local(
                    str(safe_vector_store_path),
                    embeddings,
                    allow_dangerous_deserialization=True,
                )
            else:
                raise err
        return vectorstore.as_retriever(search_kwargs={"k": Config.TOP_K_RETRIEVAL})

    @staticmethod
    def _build_bm25_retriever(texts):
        bm25_retriever = BM25Retriever.from_documents(texts)
        bm25_retriever.k = Config.TOP_K_RETRIEVAL
        return bm25_retriever

    def _build_ensemble_retriever(self, bm25_retriever):
        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, self.faiss_retriever],
            weights=[Config.BM25_WEIGHT, Config.FAISS_WEIGHT],
        )
        return ensemble_retriever

    @staticmethod
    def _build_reranker():
        model = HuggingFaceCrossEncoder(model_name=Config.RERANKER_MODEL_NAME)
        return CrossEncoderReranker(model=model, top_n=Config.TOP_K_RERANK)

    def _rerank_docs(self, query: str, docs: list[Document]) -> list[Document]:
        if not docs:
            return []
        if len(docs) <= Config.TOP_K_RERANK:
            return docs[: Config.TOP_K_RERANK]
        return list(self.reranker.compress_documents(docs, query))

    def _retrieve_base_docs(self, query: str, filters: dict) -> list[Document]:
        # Pre-filter path: reduce candidates before cross-encoder reranking to save latency and memory.
        if filters:
            filtered_corpus = _apply_metadata_filters(self.doc_texts, filters)
            if not filtered_corpus:
                return []

            bm25_filtered = self._build_bm25_retriever(filtered_corpus)
            bm25_docs = list(bm25_filtered.invoke(query))

            # Optional fallback keeps recall when filtered BM25 is too sparse.
            if len(bm25_docs) < Config.TOP_K_RERANK:
                faiss_docs = list(self.faiss_retriever.invoke(query))
                faiss_docs = _apply_metadata_filters(faiss_docs, filters)
                bm25_docs = _merge_docs(
                    base_docs=bm25_docs,
                    graph_docs=faiss_docs,
                    max_docs=Config.TOP_K_RETRIEVAL,
                )

            return self._rerank_docs(query, bm25_docs)

        base_docs = list(self.base_retriever.invoke(query))
        return self._rerank_docs(query, base_docs)

    def _init_graph_components(self, texts):
        try:
            self.graph_retriever = TripletGraphRetriever(
                documents=texts,
                top_k=Config.GRAPH_TOP_K,
                min_score=Config.GRAPH_MIN_SCORE,
            )
            self.neo_store = Neo4jGraphStore()
            if self.neo_store.available:
                self.neo_store.upsert_triplets(self.graph_retriever.all_triplets())
        except Exception:
            self.graph_retriever = None
            self.neo_store = None

    def retrieve(self, query: str) -> list[Document]:
        route, route_meta = route_query(query, route_hint=get_request_route_hint())
        rewritten_query, rewrite_meta = rewrite_query(query)
        filters = get_request_filters()
        base_docs = self._retrieve_base_docs(rewritten_query, filters)
        if not self.graph_retriever:
            route_meta["strategy"] = "hybrid_only_no_graph_component"
            filtered_base = _apply_metadata_filters(base_docs, filters)
            return _annotate_docs(filtered_base, rewrite_meta, route, route_meta)

        graph_docs = self.graph_retriever.query(rewritten_query)
        if self.neo_store and self.neo_store.available:
            neo_hits = self.neo_store.search_triplets(rewritten_query.lower().split(), limit=Config.GRAPH_TOP_K)
            for hit in neo_hits:
                source = str(hit.get("source") or "")
                if not source:
                    continue
                for doc in self.graph_retriever.get_docs_by_source(source, top_k=1):
                    metadata = dict(doc.metadata or {})
                    metadata["retrieval_channel"] = "graph_neo4j"
                    metadata["neo4j_triplet"] = {
                        "h": hit.get("head"),
                        "r": hit.get("relation"),
                        "t": hit.get("tail"),
                    }
                    doc.metadata = metadata
                    graph_docs.append(doc)

        for doc in [*base_docs, *graph_docs]:
            metadata = dict(doc.metadata or {})
            if rewrite_meta.get("rewritten"):
                metadata["query_rewritten"] = True
                metadata["query_added_terms"] = rewrite_meta.get("added_terms", [])
            doc.metadata = metadata

        base_docs = _apply_metadata_filters(base_docs, filters)
        graph_docs = _apply_metadata_filters(graph_docs, filters)

        # 三阶段策略：simple -> hybrid, complex -> graph RAG, medium -> hybrid+graph.
        if route == "simple":
            merged = _merge_docs(
                base_docs=base_docs,
                graph_docs=[],
                max_docs=Config.TOP_K_RERANK,
            )
            route_meta["strategy"] = "hybrid_only"
        elif route == "complex":
            primary_graph_docs = graph_docs or base_docs
            merged = _merge_docs(
                base_docs=primary_graph_docs,
                graph_docs=[],
                max_docs=Config.GRAPH_TOP_K + max(1, Config.TOP_K_RERANK - 1),
            )
            route_meta["strategy"] = "graph_rag"
            if not graph_docs:
                route_meta["graph_fallback"] = "hybrid"
        else:
            merged = _merge_docs(
                base_docs=base_docs,
                graph_docs=graph_docs,
                max_docs=Config.TOP_K_RERANK + Config.GRAPH_TOP_K,
            )
            route_meta["strategy"] = "hybrid_graph_combined"

        return _annotate_docs(merged, rewrite_meta, route, route_meta)


def _annotate_docs(docs: list[Document], rewrite_meta: dict, route: str, route_meta: dict) -> list[Document]:
    for doc in docs:
        metadata = dict(doc.metadata or {})
        metadata["query_route"] = route
        metadata["query_route_by"] = route_meta.get("by")
        if rewrite_meta.get("rewritten"):
            metadata["query_rewritten"] = True
            metadata["query_added_terms"] = rewrite_meta.get("added_terms", [])
        doc.metadata = metadata
    return docs


def _apply_metadata_filters(docs: list[Document], filters: dict) -> list[Document]:
    if not filters:
        return docs

    include_filenames = {str(v).lower() for v in (filters.get("filenames") or [])}
    include_sources = {str(v).lower() for v in (filters.get("sources") or [])}
    include_section_types = {str(v).lower() for v in (filters.get("section_types") or [])}

    filtered = []
    for doc in docs:
        metadata = dict(doc.metadata or {})
        filename = str(metadata.get("filename") or "").lower()
        source = str(metadata.get("source") or "").lower()
        section_type = str(metadata.get("section_type") or "").lower()

        if include_filenames and filename not in include_filenames:
            continue
        if include_sources and source not in include_sources:
            continue
        if include_section_types and section_type not in include_section_types:
            continue
        filtered.append(doc)
    return filtered


def _merge_docs(base_docs: list[Document], graph_docs: list[Document], max_docs: int) -> list[Document]:
    merged = []
    seen = set()

    for doc in base_docs:
        metadata = dict(doc.metadata or {})
        metadata.setdefault("retrieval_channel", "hybrid")
        doc.metadata = metadata

    for doc in [*base_docs, *graph_docs]:
        metadata = dict(doc.metadata or {})
        key = (
            str(metadata.get("source") or metadata.get("filename") or "unknown_source"),
            str(metadata.get("chunk_id") or "na"),
            (getattr(doc, "page_content", "") or "")[:80],
        )
        if key in seen:
            continue
        seen.add(key)
        merged.append(doc)
        if len(merged) >= max_docs:
            break

    return merged


def get_hybrid_graph_retriever():
    pipeline = RetrievalPipeline()
    return RunnableLambda(lambda query: pipeline.retrieve(query))


def get_hybrid_retriever():
    pipeline = RetrievalPipeline()
    return pipeline.base_retriever

