"""High-level pipeline wiring for ingestion and question answering."""

from __future__ import annotations

from typing import Sequence

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
import langchain_openai

from src.core.models import AnswerResult, IngestionResult
from src.core.settings import Settings
from src.services.document_service import DocumentService
from src.services.internet_service import InternetSearchService
from src.services.rag_service import RAGService
from src.services.vector_store_service import VectorStoreService


class RAGPipeline:
    """Composes all services required for the RAG application."""

    def __init__(self, settings: Settings) -> None:
        """Instantiate shared clients and core application services."""
        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )
        llm = ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )

        self._document_service = DocumentService(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self._vector_store_service = VectorStoreService(settings, embeddings)
        self._vector_store_service.ensure_index_exists()

        internet_service = InternetSearchService(llm)
        self._rag_service = RAGService(
            llm=llm,
            vector_store_service=self._vector_store_service,
            internet_service=internet_service,
            top_k=settings.retrieval_k,
            min_similarity_score=settings.min_similarity_score,
        )

    def ingest_uploaded_files(self, uploaded_files: Sequence[object], namespace: str) -> IngestionResult:
        """Load, split, and index uploaded files into a Pinecone namespace."""
        documents = self._document_service.load_and_split_uploaded_files(uploaded_files)
        print(f"vector name space:: {namespace}")
        chunk_count = self._vector_store_service.index_documents(documents, namespace)
        return IngestionResult(
            total_files=len(uploaded_files),
            total_chunks=chunk_count,
            namespace=namespace,
        )

    def ask(self, question: str, namespace: str) -> AnswerResult:
        """Answer a question for a specific namespace."""
        return self._rag_service.answer_question(question=question, namespace=namespace)
