from __future__ import annotations

import pickle
from pathlib import Path
import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from app.core.config import Config

BASE_DIR = Path(__file__).resolve().parent


class IndexBuildService:
	"""索引构建与持久化服务。"""

	@staticmethod
	def resolve_from_file(relative_or_abs_path: str) -> Path:
		path_obj = Path(relative_or_abs_path)
		if path_obj.is_absolute():
			return path_obj
		return (BASE_DIR / relative_or_abs_path).resolve()

	@staticmethod
	def detect_embedding_device() -> str:
		configured = Config.EMBEDDING_DEVICE.lower()
		if configured in {"cpu", "cuda"}:
			return configured
		try:
			import torch

			if torch.cuda.is_available():
				return "cuda"
		except Exception:
			pass
		return "cpu"

	@staticmethod
	def deduplicate_documents(docs: list[Document]) -> list[Document]:
		seen = set()
		unique_docs = []
		for doc in docs:
			content = (getattr(doc, "page_content", "") or "").strip()
			metadata = dict(doc.metadata or {})
			key = (content, str(metadata.get("source") or ""), str(metadata.get("section_type") or ""))
			if not content or key in seen:
				continue
			seen.add(key)
			unique_docs.append(doc)
		return unique_docs

	def build_vectorstore(self, texts: list[Document]) -> FAISS:
		texts = self.deduplicate_documents(texts)
		if not texts:
			raise ValueError("No chunk documents available for indexing.")

		device = self.detect_embedding_device()
		embeddings = HuggingFaceEmbeddings(
			model_name=Config.EMBEDDING_MODEL_NAME,
			model_kwargs={"device": device},
		)
		dimension = len(embeddings.embed_query("index dimension probe"))

		index = faiss.IndexHNSWFlat(dimension, Config.HNSW_M)
		index.hnsw.efConstruction = Config.HNSW_EF_CONSTRUCTION
		index.hnsw.efSearch = Config.HNSW_EF_SEARCH

		vectorstore = FAISS(
			embedding_function=embeddings,
			index=index,
			docstore=InMemoryDocstore({}),
			index_to_docstore_id={},
			normalize_L2=True,
		)

		for i in range(0, len(texts), Config.INGEST_BATCH_SIZE):
			vectorstore.add_documents(texts[i : i + Config.INGEST_BATCH_SIZE])

		return vectorstore

	def save_indices(self, vectorstore: FAISS, texts: list[Document]) -> dict:
		vector_store_path = self.resolve_from_file(Config.VECTOR_STORE_PATH)
		vector_store_path.parent.mkdir(parents=True, exist_ok=True)
		vectorstore.save_local(str(vector_store_path))

		docstore_path = self.resolve_from_file(Config.DOCSTORE_PATH)
		docstore_path.parent.mkdir(parents=True, exist_ok=True)
		with open(docstore_path, "wb") as f:
			pickle.dump(texts, f)

		return {
			"chunks": len(texts),
			"vector_store_path": str(vector_store_path),
			"docstore_path": str(docstore_path),
		}

	def load_existing_docstore(self) -> list[Document]:
		docstore_path = self.resolve_from_file(Config.DOCSTORE_PATH)
		with open(docstore_path, "rb") as f:
			return pickle.load(f)

	def load_existing_vectorstore(self) -> FAISS:
		vector_store_path = self.resolve_from_file(Config.VECTOR_STORE_PATH)
		embeddings = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL_NAME)
		return FAISS.load_local(
			str(vector_store_path),
			embeddings,
			allow_dangerous_deserialization=True,
		)

	def append_and_save_indices(self, new_texts: list[Document]) -> dict:
		new_unique = self.deduplicate_documents(new_texts)
		if not new_unique:
			return {
				"appended_chunks": 0,
				"total_chunks": len(self.load_existing_docstore()),
				"vector_store_path": str(self.resolve_from_file(Config.VECTOR_STORE_PATH)),
				"docstore_path": str(self.resolve_from_file(Config.DOCSTORE_PATH)),
				"embedding_device": self.detect_embedding_device(),
			}

		existing_texts = self.load_existing_docstore()
		vectorstore = self.load_existing_vectorstore()

		for i in range(0, len(new_unique), Config.INGEST_BATCH_SIZE):
			vectorstore.add_documents(new_unique[i : i + Config.INGEST_BATCH_SIZE])

		combined_texts = [*existing_texts, *new_unique]
		result = self.save_indices(vectorstore, combined_texts)
		result["appended_chunks"] = len(new_unique)
		result["total_chunks"] = len(combined_texts)
		result["embedding_device"] = self.detect_embedding_device()
		return result

	def build_and_save_indices(self, texts: list[Document]) -> dict:
		unique_texts = self.deduplicate_documents(texts)
		vectorstore = self.build_vectorstore(unique_texts)
		result = self.save_indices(vectorstore, unique_texts)
		result["embedding_device"] = self.detect_embedding_device()
		return result


_INDEX_SERVICE = IndexBuildService()


def resolve_from_file(relative_or_abs_path: str) -> Path:
	return _INDEX_SERVICE.resolve_from_file(relative_or_abs_path)


def detect_embedding_device() -> str:
	return _INDEX_SERVICE.detect_embedding_device()


def deduplicate_documents(docs: list[Document]) -> list[Document]:
	return _INDEX_SERVICE.deduplicate_documents(docs)


def build_vectorstore(texts: list[Document]) -> FAISS:
	return _INDEX_SERVICE.build_vectorstore(texts)


def save_indices(vectorstore: FAISS, texts: list[Document]) -> dict:
	return _INDEX_SERVICE.save_indices(vectorstore, texts)


def build_and_save_indices(texts: list[Document]) -> dict:
	return _INDEX_SERVICE.build_and_save_indices(texts)


def load_existing_docstore() -> list[Document]:
	return _INDEX_SERVICE.load_existing_docstore()


def load_existing_vectorstore() -> FAISS:
	return _INDEX_SERVICE.load_existing_vectorstore()


def append_and_save_indices(new_texts: list[Document]) -> dict:
	return _INDEX_SERVICE.append_and_save_indices(new_texts)


