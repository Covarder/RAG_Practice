"""兼容文件：请优先使用 app.ingestion.index_builder。"""

from app.ingestion.index_builder import (  # noqa: F401
	IndexBuildService,
	build_and_save_indices,
	build_vectorstore,
	deduplicate_documents,
	detect_embedding_device,
	resolve_from_file,
	save_indices,
)


class IndexBuilderCompat:
	"""兼容旧模块名的类化门面。"""

	def __init__(self, delegate: IndexBuildService | None = None) -> None:
		# 通过依赖注入委托真实索引服务，方便测试替换。
		self._delegate = delegate or IndexBuildService()

	def build_and_save_indices(self, texts):
		return self._delegate.build_and_save_indices(texts)

	def build_vectorstore(self, texts):
		return self._delegate.build_vectorstore(texts)

	def deduplicate_documents(self, docs):
		return self._delegate.deduplicate_documents(docs)

	def detect_embedding_device(self) -> str:
		return self._delegate.detect_embedding_device()

	def resolve_from_file(self, relative_or_abs_path: str):
		return self._delegate.resolve_from_file(relative_or_abs_path)

	def save_indices(self, vectorstore, texts):
		return self._delegate.save_indices(vectorstore, texts)


COMPAT = IndexBuilderCompat()


