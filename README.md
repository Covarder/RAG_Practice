# Rag_Project

> 面向交通与联邦学习论文的 RAG 助手  
> `Streamlit UI + FastAPI API + LangChain + Hybrid Retrieval`

## 一眼看懂

| 模块 | 方案 |
| --- | --- |
| 检索 | `BM25 + FAISS(HNSW)` 混合召回 |
| 重排 | `BAAI/bge-reranker-base` |
| 生成 | LLM 按证据作答 |
| 图增强 | 轻量三元组（可选 Neo4j） |
| 返回 | `answer` + `citations` + `evidence` + `confidence` |

## 项目结构

```text
app/
  main.py                 # 一键入口（ingest/api/ui）
  ingestion/              # 入库与索引构建
  retrieval/              # 路由、检索、重排、图增强
  chains/                 # RAG 链路编排
  server/server.py        # /analyze API
  client/streamlit_app.py # Web UI
```

## 快速开始（推荐）

### 1) 安装依赖

```powershell
pip install -r requirements.txt
```

### 2) 配置最小环境变量

```powershell
$env:AIHUBMIX_API_KEY="your_api_key"
```

### 3) 一键启动

```powershell
python -m app.main
```

> 启动逻辑：先检查索引工件（`faiss_index/index.faiss`、`faiss_index/index.pkl`、`docstore.pkl`、`faiss_index/ingest_manifest.json`），缺失则自动 ingest。

## 常用命令

```powershell
python -m app.main --dry-run
python -m app.main ingest
python -m app.main api
python -m app.main ui
python app/server/smoke_test_api.py
python app/eval/run_eval.py
```

## API 约定（`/analyze`）

**请求字段**

- `query`（必填）
- `session_id`（可选）
- `filters`（可选）
- `route_hint`（可选：`auto/simple/medium/complex`）

**响应字段**

- `answer`
- `citations`
- `evidence`
- `confidence`

```powershell
curl -X POST "http://localhost:8080/analyze" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"FedAvg 在非IID下为什么会退化？\",\"session_id\":\"demo\"}"
```

## 爬虫与自动入库

### CLI 抓取 + 自动入库

```powershell
$env:INGEST_MODE="auto"
python -m app.crawler.paper_crawler --queries "federated learning,autonomous driving" --emit-ingest-docs --ingest-doc-dir "data/crawled/ingest_docs" --ingest-auto-index
```

### IDE 直跑 `paper_crawler.py`（便捷模式）

- 自动导出 Markdown 到 `data/crawled`
- 自动触发 ingest
- `max_results=500`
- PDF 下载最多 `100`

## 可选：Neo4j 图增强

项目根目录包含 `docker-compose.yml`，可直接拉起 Neo4j：

```powershell
docker compose up -d
docker compose ps
```

## 文档导航

- 项目介绍：`PROJECT_BRIEF.md`
- 面试问答：`PROJECT_INTERVIEW_QA.md`
- 模拟评估与样例数据：`EVAL_SIMULATION.md`
- 微调指南：`FINETUNE_DATA_GUIDE.md`

