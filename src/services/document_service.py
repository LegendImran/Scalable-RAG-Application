"""Document loading and chunking utilities for uploaded files."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader


class DocumentService:
    """Loads uploaded documents and splits them into retrieval chunks."""

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        """Create a document service with configured chunking settings."""
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def load_and_split_uploaded_files(self, uploaded_files: Sequence[object]) -> list[Document]:
        """Load uploaded files and return chunked LangChain documents.

        Args:
            uploaded_files: Streamlit UploadedFile objects.

        Returns:
            A list of chunked documents with source metadata attached.
        """
        raw_documents: list[Document] = []
        for uploaded_file in uploaded_files:
            raw_documents.extend(self._load_single_uploaded_file(uploaded_file))

        if not raw_documents:
            return []

        return self._text_splitter.split_documents(raw_documents)

    def _load_single_uploaded_file(self, uploaded_file: object) -> list[Document]:
        """Load a single uploaded file with the appropriate loader."""
        file_name = getattr(uploaded_file, "name", "uploaded_file")
        print(f"fileName: {file_name}")
        suffix = Path(file_name).suffix.lower()
        print(f"suffix: {suffix}")

        temp_path = self._write_uploaded_file_to_temp(uploaded_file, suffix)
        try:
            loader = self._build_loader(temp_path, suffix)
            documents = loader.load()
            for document in documents:
                document.metadata["source"] = file_name
            return documents
        finally:
            temp_path.unlink(missing_ok=True)

    def _write_uploaded_file_to_temp(self, uploaded_file: object, suffix: str) -> Path:
        """Persist uploaded bytes to a temporary file for loader compatibility."""
        data = uploaded_file.getvalue()
        print(f"data: {data}")
        with NamedTemporaryFile(delete=False, suffix=suffix, mode="wb") as temp_file:
            temp_file.write(data)
            return Path(temp_file.name)

    def _build_loader(self, file_path: Path, suffix: str):
        """Return the correct LangChain loader for a supported file suffix."""
        if suffix == ".pdf":
            return PyPDFLoader(str(file_path))
        if suffix in {".txt", ".md"}:
            return TextLoader(str(file_path), autodetect_encoding=True)
        if suffix == ".docx":
            return Docx2txtLoader(str(file_path))

        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported types: .pdf, .txt, .md, .docx"
        )
