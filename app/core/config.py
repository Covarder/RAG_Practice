import os


class Config:
    # 向量检索配置
    # EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # 假设这是您微调后的模型路径
    EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
    VECTOR_STORE_PATH = "../../faiss_index"
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    CHUNK_MIN_CHARS = 120
    CHUNK_KEEP_HEADING = True

    # 索引构建优化配置
    EMBEDDING_DEVICE = "auto"
    INGEST_BATCH_SIZE = 48
    HNSW_M = 32
    HNSW_EF_CONSTRUCTION = 200
    HNSW_EF_SEARCH = 64
    INGEST_WORKERS = 0
    DATA_PATH = "../../data"
    INDEX_MANIFEST_PATH = "../../faiss_index/ingest_manifest.json"
    INGEST_MODE = os.getenv("INGEST_MODE", "auto").strip().lower() or "auto"

    # Reranker 配置
    RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"
    TOP_K_RETRIEVAL = 10  # 初筛数量
    TOP_K_RERANK = 3  # 重排序后最终数量
    BM25_WEIGHT = 0.4
    FAISS_WEIGHT = 0.6

    # Graph-enhanced 检索配置（默认开启，默认后端为 Neo4j）
    GRAPH_ENABLED = True
    GRAPH_TOP_K = 2
    GRAPH_MIN_SCORE = 1.0
    GRAPH_BACKEND = "neo4j"
    GRAPH_TRIPLET_MIN_ENTITY_LEN = 2
    DOCSTORE_PATH = "../../docstore.pkl"

    # Neo4j 可选配置（仅当 GRAPH_BACKEND=neo4j 时尝试连接）
    NEO4J_URI = "bolt://localhost:7687"
    NEO4J_USER = "neo4j"
    NEO4J_PASSWORD = "all-in-rag"
    NEO4J_DATABASE = "research-rags"

    # Query Rewrite 配置
    QUERY_REWRITE_ENABLED = True
    FL_LEXICON_PATH = "../resources/fl_lexicon.json"

    # 评测配置
    EVAL_DATASET_PATH = "./dataset.sample.jsonl"
    EVAL_API_URL = "http://localhost:8080/analyze"
    EVAL_TIMEOUT_SECONDS = 90

    # LLM API 配置
    LLM_API_BASE = "https://aihubmix.com/v1"
    LLM_API_KEY = os.getenv("AIHUBMIX_API_KEY")
    LLM_MODEL = "coding-glm-5-free"  # 替换为实际模型名称