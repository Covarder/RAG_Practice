from __future__ import annotations

from collections import defaultdict
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from app.core.config import Config


class StructureAwareChunker:
    """结构感知分块器。"""

    @staticmethod
    def _clean_text(text: str) -> str:
        return " ".join((text or "").split())

    @staticmethod
    def _get_section_type(doc: Document) -> str:
        metadata = dict(doc.metadata or {})
        return str(metadata.get("category") or metadata.get("type") or "paragraph").lower()

    @staticmethod
    def _should_keep_raw(section_type: str, text_len: int) -> bool:
        if section_type in {"title", "header", "heading"} and Config.CHUNK_KEEP_HEADING:
            return True
        return text_len <= Config.CHUNK_SIZE

    def split_documents_structure_aware(self, docs: list[Document]) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
        )

        prepared = []
        for doc in docs:
            content = self._clean_text(getattr(doc, "page_content", ""))
            if not content:
                continue
            metadata = dict(doc.metadata or {})
            section_type = self._get_section_type(doc)
            metadata["section_type"] = section_type

            if self._should_keep_raw(section_type, len(content)):
                prepared.append(Document(page_content=content, metadata=metadata))
                continue

            fragments = splitter.split_text(content)
            for frag in fragments:
                frag = self._clean_text(frag)
                if not frag:
                    continue
                prepared.append(Document(page_content=frag, metadata=metadata.copy()))

        grouped: dict[str, list[Document]] = defaultdict(list)
        for doc in prepared:
            metadata = dict(doc.metadata or {})
            source = str(metadata.get("source") or metadata.get("filename") or "unknown_source")
            grouped[source].append(doc)

        merged: list[Document] = []
        for source_docs in grouped.values():
            buffer_text = ""
            buffer_meta = None
            for doc in source_docs:
                content = doc.page_content
                if len(content) >= Config.CHUNK_MIN_CHARS:
                    if buffer_text:
                        merged.append(Document(page_content=buffer_text, metadata=buffer_meta or {}))
                        buffer_text = ""
                        buffer_meta = None
                    merged.append(doc)
                    continue

                if not buffer_text:
                    buffer_text = content
                    buffer_meta = dict(doc.metadata or {})
                else:
                    candidate = f"{buffer_text} {content}".strip()
                    if len(candidate) <= Config.CHUNK_SIZE:
                        buffer_text = candidate
                    else:
                        merged.append(Document(page_content=buffer_text, metadata=buffer_meta or {}))
                        buffer_text = content
                        buffer_meta = dict(doc.metadata or {})

            if buffer_text:
                merged.append(Document(page_content=buffer_text, metadata=buffer_meta or {}))

        for idx, chunk in enumerate(merged):
            metadata = dict(chunk.metadata or {})
            metadata["chunk_id"] = idx
            metadata["chunk_char_len"] = len(chunk.page_content or "")
            chunk.metadata = metadata

        return merged


_CHUNKER = StructureAwareChunker()


def split_documents_structure_aware(docs: list[Document]) -> list[Document]:
    return _CHUNKER.split_documents_structure_aware(docs)


