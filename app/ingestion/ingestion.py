import os
import json
import concurrent.futures
from datetime import datetime, timezone
from pathlib import Path
from langchain_unstructured import UnstructuredLoader
from app.core.config import Config
from app.ingestion.chunker import split_documents_structure_aware
from app.ingestion.index_builder import build_and_save_indices, append_and_save_indices, load_existing_docstore

BASE_DIR = Path(__file__).resolve().parent


class DocumentIngestionPipeline:
    """文档入库流程封装。"""

    @staticmethod
    def _resolve_from_file(relative_or_abs_path: str) -> Path:
        path_obj = Path(relative_or_abs_path)
        if path_obj.is_absolute():
            return path_obj
        return (BASE_DIR / path_obj).resolve()

    @staticmethod
    def _scan_files(source_path: Path) -> list[str]:
        valid_extensions = {".txt", ".pdf", ".docx", ".doc", ".pptx", ".md", ".html"}
        all_files = []
        for root, _, files in os.walk(source_path):
            for filename in files:
                ext = Path(filename).suffix.lower()
                if ext in valid_extensions:
                    all_files.append(str(Path(root) / filename))
        all_files.sort()
        return all_files

    @staticmethod
    def _artifact_paths() -> dict[str, Path]:
        index_dir = (BASE_DIR / Config.VECTOR_STORE_PATH).resolve()
        docstore_path = (BASE_DIR / Config.DOCSTORE_PATH).resolve()
        manifest_path = (BASE_DIR / Config.INDEX_MANIFEST_PATH).resolve()
        return {
            "faiss_index": index_dir / "index.faiss",
            "faiss_meta": index_dir / "index.pkl",
            "docstore": docstore_path,
            "manifest": manifest_path,
        }

    @staticmethod
    def _fingerprint_file(path: Path) -> dict:
        stat = path.stat()
        return {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

    def _build_current_file_map(self, all_files: list[str]) -> dict[str, dict]:
        current = {}
        for file_path in all_files:
            path_obj = Path(file_path)
            current[str(path_obj.resolve())] = self._fingerprint_file(path_obj)
        return current

    @staticmethod
    def _load_manifest(path: Path) -> dict:
        if not path.exists():
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _save_manifest(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _build_manifest_payload(source_dir: str, current_files: dict[str, dict]) -> dict:
        return {
            "version": 1,
            "source_dir": str(Path(source_dir).resolve()),
            "embedding_model": Config.EMBEDDING_MODEL_NAME,
            "chunk_min_chars": Config.CHUNK_MIN_CHARS,
            "chunk_keep_heading": Config.CHUNK_KEEP_HEADING,
            "hnsw": {
                "m": Config.HNSW_M,
                "ef_construction": Config.HNSW_EF_CONSTRUCTION,
                "ef_search": Config.HNSW_EF_SEARCH,
            },
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "files": current_files,
        }

    @staticmethod
    def _config_signature_changed(manifest: dict, source_dir: str) -> bool:
        if not manifest:
            return True
        if manifest.get("source_dir") != str(Path(source_dir).resolve()):
            return True
        if manifest.get("embedding_model") != Config.EMBEDDING_MODEL_NAME:
            return True
        if manifest.get("chunk_min_chars") != Config.CHUNK_MIN_CHARS:
            return True
        if manifest.get("chunk_keep_heading") != Config.CHUNK_KEEP_HEADING:
            return True

        hnsw = manifest.get("hnsw") or {}
        if hnsw.get("m") != Config.HNSW_M:
            return True
        if hnsw.get("ef_construction") != Config.HNSW_EF_CONSTRUCTION:
            return True
        if hnsw.get("ef_search") != Config.HNSW_EF_SEARCH:
            return True
        return False

    def _plan_ingest_action(self, all_files: list[str], source_dir: str) -> tuple[str, list[str], dict[str, int]]:
        artifacts = self._artifact_paths()
        mode = (Config.INGEST_MODE or "auto").lower()
        current_files = self._build_current_file_map(all_files)

        prev_manifest = self._load_manifest(artifacts["manifest"])
        prev_files = prev_manifest.get("files") if isinstance(prev_manifest, dict) else {}
        prev_files = prev_files if isinstance(prev_files, dict) else {}

        new_files = [p for p in current_files.keys() if p not in prev_files]
        modified_files = [p for p in current_files.keys() if p in prev_files and prev_files[p] != current_files[p]]
        deleted_files = [p for p in prev_files.keys() if p not in current_files]

        has_all_artifacts = all(artifacts[k].exists() for k in ("faiss_index", "faiss_meta", "docstore"))
        has_manifest = artifacts["manifest"].exists()
        config_changed = self._config_signature_changed(prev_manifest, source_dir)

        stats = {
            "total_files": len(all_files),
            "new_files": len(new_files),
            "modified_files": len(modified_files),
            "deleted_files": len(deleted_files),
        }

        if mode == "full":
            return "full", all_files, stats

        if mode not in {"auto", "incremental"}:
            print(f"未知 INGEST_MODE={mode}，回退到 auto")
            mode = "auto"

        if not has_all_artifacts or not has_manifest:
            return "full", all_files, stats

        if config_changed:
            return "full", all_files, stats

        if modified_files or deleted_files:
            if mode == "incremental":
                print("检测到文件修改/删除，增量模式不处理该场景，自动回退全量重建")
            return "full", all_files, stats

        if new_files:
            return "incremental", new_files, stats

        return "skip", [], stats

    @staticmethod
    def _chunk_key(chunk) -> tuple[str, str, str]:
        content = (getattr(chunk, "page_content", "") or "").strip()
        metadata = dict(chunk.metadata or {})
        source = str(metadata.get("source") or "")
        section_type = str(metadata.get("section_type") or "")
        return content, source, section_type

    @staticmethod
    def load_single_file(file_path: str):
        path_obj = Path(file_path)
        try:
            loader = UnstructuredLoader(str(path_obj), mode="elements", strategy="fast")
            docs = loader.load()
            for doc in docs:
                metadata = dict(doc.metadata or {})
                metadata.setdefault("source", str(path_obj))
                metadata["filename"] = path_obj.name
                metadata["file_stem"] = path_obj.stem
                metadata["file_extension"] = path_obj.suffix.lower()
                metadata["ingested_at"] = datetime.now(timezone.utc).isoformat()
                doc.metadata = metadata
            return docs
        except Exception as e:
            print(f"加载失败 {path_obj}: {e}")
            return []

    def _load_documents_parallel(self, all_files: list[str]):
        loaded_docs = []
        configured_workers = Config.INGEST_WORKERS
        max_workers = configured_workers if configured_workers > 0 else max(1, (os.cpu_count() or 2) - 1)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = executor.map(self.load_single_file, all_files)
            for docs in results:
                loaded_docs.extend(docs)
        return loaded_docs

    @staticmethod
    def _deduplicate_chunks(chunks):
        seen = set()
        unique_chunks = []
        for chunk in chunks:
            content = (getattr(chunk, "page_content", "") or "").strip()
            metadata = dict(chunk.metadata or {})
            key = (content, str(metadata.get("source") or ""), str(metadata.get("section_type") or ""))
            if not content or key in seen:
                continue
            seen.add(key)
            unique_chunks.append(chunk)
        return unique_chunks

    def ingest_documents_optimized(self, source_dir: str | None = None):
        print("--- 阶段 1: 智能扫描与加载 ---")
        source_dir = source_dir or Config.DATA_PATH
        source_path = self._resolve_from_file(source_dir)
        source_path.mkdir(parents=True, exist_ok=True)
        all_files = self._scan_files(source_path)
        if not all_files:
            print(f"未在 {source_path} 找到支持的文档。")
            return
        print(f"发现 {len(all_files)} 个文件，准备加载...")

        action, target_files, plan_stats = self._plan_ingest_action(all_files, str(source_path))
        print(
            f"索引计划: action={action} new={plan_stats['new_files']} "
            f"modified={plan_stats['modified_files']} deleted={plan_stats['deleted_files']}"
        )
        if action == "skip":
            print("索引与数据未变化，跳过构建。")
            return

        selected_files = target_files if action == "incremental" else all_files
        print(f"本次处理文件数: {len(selected_files)}")

        loaded_docs = self._load_documents_parallel(selected_files)
        if not loaded_docs:
            print("未成功加载任何文档，已终止。")
            return
        print(f"加载完成，共解析 {len(loaded_docs)} 个文档元素。")

        print("--- 阶段 2: 结构感知分块 ---")
        texts = split_documents_structure_aware(loaded_docs)
        texts = self._deduplicate_chunks(texts)
        print(f"分块完成，共生成 {len(texts)} 个去重后切片。")

        print("--- 阶段 3/4: 向量化、索引构建与持久化 ---")
        if action == "incremental":
            try:
                existing_chunks = load_existing_docstore()
            except Exception:
                existing_chunks = []
            existing_keys = {self._chunk_key(chunk) for chunk in existing_chunks}
            texts = [chunk for chunk in texts if self._chunk_key(chunk) not in existing_keys]
            print(f"增量去重后新增切片: {len(texts)}")

            if not texts:
                print("新增文件未产生新切片，更新 manifest 后结束。")
                manifest_payload = self._build_manifest_payload(str(source_path), self._build_current_file_map(all_files))
                self._save_manifest(self._artifact_paths()["manifest"], manifest_payload)
                return
            result = append_and_save_indices(texts)
        else:
            result = build_and_save_indices(texts)

        manifest_payload = self._build_manifest_payload(str(source_path), self._build_current_file_map(all_files))
        self._save_manifest(self._artifact_paths()["manifest"], manifest_payload)

        print(
            f"系统构建完成! 文件数: {len(all_files)}，元素数: {len(loaded_docs)}，向量切片数: {len(texts)}"
        )
        if action == "incremental":
            print(f"增量写入切片数: {result.get('appended_chunks', 0)}")
            print(f"当前总切片数: {result.get('total_chunks', 0)}")
        print(f"Embedding device: {result['embedding_device']}")
        print(f"FAISS 索引目录: {result['vector_store_path']}")
        print(f"BM25 文档库: {result['docstore_path']}")


_PIPELINE = DocumentIngestionPipeline()


def load_single_file(file_path: str):
    return _PIPELINE.load_single_file(file_path)


def ingest_documents_optimized(source_dir: str | None = None):
    return _PIPELINE.ingest_documents_optimized(source_dir=source_dir)


if __name__ == "__main__":
    ingest_documents_optimized(Config.DATA_PATH)
