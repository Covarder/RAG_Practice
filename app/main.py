import argparse
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Config


LOGGER = logging.getLogger("rag.main")


@dataclass
class SystemRuntimeConfig:
	"""运行期配置映射，避免各模块直接依赖全局静态配置。"""

	data_path: str
	embedding_model: str
	index_save_path: str
	docstore_path: str
	llm_model: str
	temperature: float
	max_tokens: int

	@classmethod
	def from_config(cls) -> "SystemRuntimeConfig":
		return cls(
			data_path=Config.DATA_PATH,
			embedding_model=Config.EMBEDDING_MODEL_NAME,
			index_save_path=Config.VECTOR_STORE_PATH,
			docstore_path=Config.DOCSTORE_PATH,
			llm_model=Config.LLM_MODEL,
			temperature=0.1,
			max_tokens=2048,
		)


class DataPreparationModule:
	"""数据准备模块：负责数据目录解析与基本校验。"""

	def __init__(self, data_path: str, resolver) -> None:
		self.data_path = data_path
		self._resolver = resolver

	def resolve_data_path(self) -> Path:
		path = self._resolver(self.data_path)
		path.mkdir(parents=True, exist_ok=True)
		return path


class IndexConstructionModule:
	"""索引构建模块：封装 ingestion 调度。"""

	def __init__(self, model_name: str, index_save_path: str, docstore_path: str) -> None:
		self.model_name = model_name
		self.index_save_path = index_save_path
		self.docstore_path = docstore_path

	def build_indices(self, source_dir: str | None = None) -> None:
		from app.ingestion.ingestion import ingest_documents_optimized

		ingest_documents_optimized(source_dir=source_dir)


class GenerationIntegrationModule:
	"""生成集成模块：封装问答链的预热初始化。"""

	def __init__(self, model_name: str, temperature: float, max_tokens: int) -> None:
		self.model_name = model_name
		self.temperature = temperature
		self.max_tokens = max_tokens
		self._chain = None

	def warmup_chain(self):
		if self._chain is None:
			from app.chains.rag_chain import build_advanced_rag_chain

			self._chain = build_advanced_rag_chain()
		return self._chain


class AppRunner:
	"""统一管理 CLI 模式、索引检查与服务启动流程。"""

	def __init__(self) -> None:
		self.logger = LOGGER
		self.config = SystemRuntimeConfig.from_config()
		self.data_module = None
		self.index_module = None
		self.generation_module = None

	def initialize_system(self) -> None:
		"""初始化所有模块。"""
		self.data_module = DataPreparationModule(self.config.data_path, self.resolve_from_app)
		self.index_module = IndexConstructionModule(
			model_name=self.config.embedding_model,
			index_save_path=self.config.index_save_path,
			docstore_path=self.config.docstore_path,
		)
		self.generation_module = GenerationIntegrationModule(
			model_name=self.config.llm_model,
			temperature=self.config.temperature,
			max_tokens=self.config.max_tokens,
		)

	def setup_logging(self) -> None:
		logging.basicConfig(
			level=logging.INFO,
			format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
		)

	def resolve_from_app(self, relative_or_abs_path: str) -> Path:
		path_obj = Path(relative_or_abs_path)
		if path_obj.is_absolute():
			return path_obj
		app_dir = Path(__file__).resolve().parent
		project_root = app_dir.parent
		base_candidates = [
			app_dir / "core",  # 与 Config 在 app/core 的相对路径语义保持一致
			app_dir,
			project_root,
		]
		resolved = [(base / path_obj).resolve() for base in base_candidates]
		for candidate in resolved:
			if candidate.exists():
				return candidate
		return resolved[0]

	def index_artifacts_status(self) -> tuple[bool, dict[str, Path]]:
		vector_dir = self.resolve_from_app(self.config.index_save_path)
		docstore_path = self.resolve_from_app(self.config.docstore_path)
		artifacts = {
			"faiss_index": vector_dir / "index.faiss",
			"faiss_meta": vector_dir / "index.pkl",
			"docstore": docstore_path,
		}
		all_exists = all(path.exists() for path in artifacts.values())
		return all_exists, artifacts

	def run_ingest(self) -> None:
		self.logger.info("开始执行索引构建流程")
		if self.index_module is None or self.data_module is None:
			self.initialize_system()
		resolved_data = self.data_module.resolve_data_path()
		self.index_module.build_indices(source_dir=str(resolved_data))
		self.logger.info("索引构建流程完成")

	def run_api(self) -> None:
		self.logger.info("启动 API 服务: http://0.0.0.0:8080")
		import uvicorn
		from app.server.server import app

		uvicorn.run(app, host="0.0.0.0", port=8080)

	def run_ui(self) -> None:
		self.logger.info("启动 Streamlit UI")
		project_root = Path(__file__).resolve().parents[1]
		ui_script = project_root / "app" / "client" / "streamlit_app.py"
		subprocess.run(
			[sys.executable, "-m", "streamlit", "run", str(ui_script)],
			cwd=str(project_root),
			check=False,
		)

	def run_one_click(self, dry_run: bool = False) -> None:
		"""一键模式：先构建索引，再启动 API，最后打开 UI。"""
		index_ready, artifacts = self.index_artifacts_status()
		self.logger.info("[1/3] 检查索引工件状态")
		for name, path in artifacts.items():
			self.logger.info("- %s: %s", name, path)

		if dry_run:
			if index_ready:
				self.logger.info("索引工件存在（dry-run）：实际运行时会执行 ingest 规划以检测增量变更")
			else:
				self.logger.info("检测到索引缺失（dry-run），实际运行时会执行 ingest")
		else:
			if index_ready:
				self.logger.info("索引工件存在，执行 ingest 规划（无变更会自动跳过）")
			else:
				self.logger.info("检测到索引缺失，开始 ingest")
			self.run_ingest()

		self.logger.info("[2/3] 启动 API 服务")
		api_cmd = [
			sys.executable,
			"-m",
			"uvicorn",
			"app.server.server:app",
			"--host",
			"0.0.0.0",
			"--port",
			"8080",
		]
		api_process = None
		if not dry_run:
			api_process = subprocess.Popen(api_cmd)
			time.sleep(2)

		self.logger.info("[3/3] 启动 UI")
		try:
			if not dry_run:
				self.run_ui()
		finally:
			if api_process is not None and api_process.poll() is None:
				self.logger.info("UI 退出，停止 API 服务")
				api_process.terminate()

	def run_from_cli(self) -> None:
		self.setup_logging()
		self.initialize_system()
		parser = argparse.ArgumentParser(description="RAG 项目统一入口")
		parser.add_argument(
			"mode",
			nargs="?",
			default="all",
			choices=["all", "ingest", "api", "ui"],
			help="运行模式，默认 all(一键初始化+启动)",
		)
		parser.add_argument("--dry-run", action="store_true", help="仅打印一键流程，不实际启动")
		args = parser.parse_args()

		if args.mode == "all":
			self.run_one_click(dry_run=args.dry_run)
		elif args.mode == "ingest":
			self.run_ingest()
		elif args.mode == "api":
			self.run_api()
		else:
			self.run_ui()


# 保留函数入口，避免影响现有调用方。
_RUNNER = AppRunner()


def index_artifacts_status() -> tuple[bool, dict[str, Path]]:
	return _RUNNER.index_artifacts_status()


def run_ingest() -> None:
	_RUNNER.run_ingest()


def run_api() -> None:
	_RUNNER.run_api()


def run_ui() -> None:
	_RUNNER.run_ui()


def run_one_click(dry_run: bool = False) -> None:
	_RUNNER.run_one_click(dry_run=dry_run)


def main() -> None:
	_RUNNER.run_from_cli()


if __name__ == "__main__":
	main()

