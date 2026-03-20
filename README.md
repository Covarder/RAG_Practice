# Rag_Project

> 面向交通与联邦学习论文语料的科研 RAG 助手  
> `Streamlit UI` + `FastAPI` + `LangChain` + `Hybrid Retrieval`

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-121212)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-4C8BF5)
![Neo4j Optional](https://img.shields.io/badge/Neo4j-Optional_Graph-008CC1?logo=neo4j&logoColor=white)

---

## Why This Project

面向科研问答，不只给答案，还给证据。

| 维度 | 方案 | 价值 |
| --- | --- | --- |
| 召回 | `BM25 + FAISS(HNSW)` | 关键词 + 语义双通道召回 |
| 精排 | `bge-reranker-base` | 提升 Top-K 证据质量 |
| 图增强 | 轻量三元组 + 可选 `Neo4j` | 补强关系/多跳问题 |
| 返回 | `answer/citations/evidence/confidence` | 可追溯、可审计 |

---

## Feature Cards

| 功能 | 说明 |
| --- | --- |
| Query Rewrite | 术语归一与问题改写，提升检索命中 |
| Query Router | `simple/medium/complex` 策略分流 |
| Hybrid Retrieval | `BM25 + FAISS` 融合召回 |
| Rerank | Cross-Encoder 重排，降低噪声 |
| Graph Evidence | 关系证据补强（可选） |
| Session Memory | 服务端维护短会话历史 |

---

## Architecture

```text
Streamlit UI
   -> FastAPI /analyze
      -> RAG Chain
         -> Rewrite + Router
            -> Hybrid Retrieval (BM25 + FAISS)
               -> Rerank
                  -> Optional Graph Evidence
                     -> LLM Answer + Citations/Evidence
```

核心目录：

```text
app/
  main.py                 # 统一入口: all / ingest / api / ui
  ingestion/              # 文档加载、切分、索引构建
  retrieval/              # 路由、检索、重排、图增强
  chains/                 # RAG 链组装
  server/server.py        # API 入口 (/analyze)
  client/streamlit_app.py # Web UI
```

---

## Quick Start

### 1) Install

```powershell
pip install -r requirements.txt
```

### 2) Set Key

```powershell
$env:AIHUBMIX_API_KEY="your_api_key"
```

### 3) Run All

```powershell
python -m app.main
```

启动会检查：`faiss_index/index.faiss`、`faiss_index/index.pkl`、`docstore.pkl`、`faiss_index/ingest_manifest.json`，缺失时自动 ingest。

---

## Common Commands

```powershell
python -m app.main --dry-run
python -m app.main ingest
python -m app.main api
python -m app.main ui
python app/server/smoke_test_api.py
python app/eval/run_eval.py
```

---

## API Contract

Endpoint: `POST /analyze`

请求字段：

- `query` (required)
- `session_id` (optional)
- `filters` (optional)
- `route_hint` (optional: `auto/simple/medium/complex`)

响应字段：

- `answer`
- `citations`
- `evidence`
- `confidence`

```powershell
curl -X POST "http://localhost:8080/analyze" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"FedAvg 在 non-IID 下为什么会退化？\",\"session_id\":\"demo\"}"
```

---

## Crawler -> Auto Ingest

CLI 一键抓取并入库：

```powershell
$env:INGEST_MODE="auto"
python -m app.crawler.paper_crawler --queries "federated learning,autonomous driving" --emit-ingest-docs --ingest-doc-dir "data/crawled/ingest_docs" --ingest-auto-index
```

IDE 直接运行 `app/crawler/paper_crawler.py`（便捷模式）默认：

- `max_results=500`
- 导出 Markdown 到 `data/crawled`
- 自动触发 ingest
- PDF 下载上限 `100`

---

## Optional Neo4j

```powershell
docker compose up -d
docker compose ps
```

---

