"""文档加载和分片服务 — 单级递归分块（简历简化版）。"""
import os
import re
import unicodedata
from typing import Dict, List

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, UnstructuredExcelLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INVISIBLE_CHAR_RE = re.compile(r"[​-‍﻿‏‪-‮]")


def sanitize_text(text: str) -> str:
    """企业级文本净化：NFC 规范化 + 控制字符过滤 + 孤立代理项剔除。"""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE_CHAR_RE.sub("", text)
    text = _CONTROL_CHAR_RE.sub("", text)
    text = re.sub(r"[-]", "", text)
    try:
        return text.encode("utf-8", "ignore").decode("utf-8", "ignore")
    except Exception:
        chars = []
        for char in text:
            if 0xD800 <= ord(char) <= 0xDFFF:
                continue
            chars.append(char)
        return "".join(chars)


class DocumentLoader:
    """文档加载和单级分片服务（~800 token/chunk，100 token 重叠）。"""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "。", "！", "？", "\n", "，", "、", " ", ""],
        )

    @staticmethod
    def _build_chunk_id(filename: str, page_number: int, index: int) -> str:
        return f"{filename}::p{page_number}::c{index}"

    def load_document(self, file_path: str, filename: str) -> list[dict]:
        file_lower = filename.lower()

        if file_lower.endswith(".pdf"):
            doc_type = "PDF"
            loader = PyPDFLoader(file_path)
        elif file_lower.endswith((".docx", ".doc")):
            doc_type = "Word"
            loader = Docx2txtLoader(file_path)
        elif file_lower.endswith((".xlsx", ".xls")):
            doc_type = "Excel"
            loader = UnstructuredExcelLoader(file_path)
        elif file_lower.endswith((".html", ".htm")):
            doc_type = "HTML"
            from backend.indexing.html_processor import load_html_for_document_loader
            raw_docs = load_html_for_document_loader(file_path, filename)
            return self._chunk_raw_docs(raw_docs, filename, doc_type, file_path)
        else:
            raise ValueError(f"不支持的文件类型: {filename}")

        try:
            raw_docs = loader.load()
            return self._chunk_raw_docs(raw_docs, filename, doc_type, file_path)
        except Exception as e:
            raise Exception(f"处理文档失败: {str(e)}") from e

    def _chunk_raw_docs(self, raw_docs: list, filename: str, doc_type: str, file_path: str = "") -> list[dict]:
        documents: list[dict] = []
        global_idx = 0
        for doc in raw_docs:
            meta = getattr(doc, "metadata", None) or {}
            page_num = int(meta.get("page", 0) or 0)
            text = sanitize_text((doc.page_content or "").strip())
            if not text:
                continue
            chunks = self._splitter.split_text(text)
            for chunk_text in chunks:
                chunk_text = chunk_text.strip()
                if not chunk_text:
                    continue
                chunk_id = self._build_chunk_id(filename, page_num, global_idx)
                documents.append({
                    "text": chunk_text,
                    "filename": sanitize_text(filename),
                    "file_path": sanitize_text(file_path) if file_path else "",
                    "file_type": sanitize_text(doc_type),
                    "page_number": page_num,
                    "chunk_id": chunk_id,
                    "chunk_idx": global_idx,
                })
                global_idx += 1
        return documents

    def load_documents_from_folder(self, folder_path: str) -> list[dict]:
        all_documents = []
        for filename in os.listdir(folder_path):
            file_lower = filename.lower()
            if not (
                file_lower.endswith(".pdf")
                or file_lower.endswith((".docx", ".doc"))
                or file_lower.endswith((".xlsx", ".xls"))
                or file_lower.endswith((".html", ".htm"))
            ):
                continue
            file_path = os.path.join(folder_path, filename)
            try:
                documents = self.load_document(file_path, filename)
                all_documents.extend(documents)
            except Exception:
                continue
        return all_documents
