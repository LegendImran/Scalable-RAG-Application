"""Pinecone-backed vector store operations."""

from __future__ import annotations

import time
from typing import Iterable

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from src.core.settings import Settings


class VectorStoreService:
    """Handles index lifecycle and retrieval operations in Pinecone."""

    def __init__(self, settings: Settings, embeddings: OpenAIEmbeddings) -> None:
        """Initialize service with app settings and embedding model."""
        self._settings = settings
        self._embeddings = embeddings
        self._pinecone_client = Pinecone(api_key=settings.pinecone_api_key)

    def ensure_index_exists(self) -> None:
        """Create the Pinecone index when it does not already exist."""
        if self._index_exists(self._settings.pinecone_index_name):
            return
       
       # Note: i dont have pinecone_cloude and pinecone_region
        embedding_dimension = len(self._embeddings.embed_query("dimension probe"))
        self._pinecone_client.create_index(
            name=self._settings.pinecone_index_name,
            dimension=embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=self._settings.pinecone_cloud,
                region=self._settings.pinecone_region,
            ),
        )
        self._wait_for_index_ready(self._settings.pinecone_index_name)
        print("index ready now")

    def index_documents(self, documents: Iterable[Document], namespace: str) -> int:
        """Upsert documents into Pinecone and return how many were indexed."""
        document_list = list(documents)
        if not document_list:
            return 0

        vector_store = self._build_vector_store(namespace)
        vector_store.add_documents(document_list)
        return len(document_list)

    def similarity_search_with_score(
        self,
        query: str,
        namespace: str,
        k: int,
    ) -> list[tuple[Document, float]]:
        """Run similarity search for a query in a namespace."""
        vector_store = self._build_vector_store(namespace)
        return vector_store.similarity_search_with_score(query, k=k)

    def _build_vector_store(self, namespace: str) -> PineconeVectorStore:
        """Build a PineconeVectorStore instance bound to a namespace."""
        return PineconeVectorStore(
            index_name=self._settings.pinecone_index_name,
            embedding=self._embeddings,
            namespace=namespace,
            pinecone_api_key=self._settings.pinecone_api_key,
        )

    def _index_exists(self, index_name: str) -> bool:
        """Check if a Pinecone index exists."""
        index_list = self._pinecone_client.list_indexes()
        if hasattr(index_list, "names"):
            existing_names = set(index_list.names())
            return index_name in existing_names

        if isinstance(index_list, dict):
            items = index_list.get("indexes", [])
        else:
            items = index_list

        existing_names: set[str] = set()
        for item in items:
            if isinstance(item, dict) and "name" in item:
                existing_names.add(item["name"])
            else:
                existing_names.add(getattr(item, "name", ""))
        return index_name in existing_names
    
    def _wait_for_index_ready(self, index_name: str, timeout_seconds: int = 120) -> None:
        """Poll Pinecone index status until it is ready or timeout is reached."""
        start_time = time.time()
        while time.time() - start_time < timeout_seconds:
            description = self._pinecone_client.describe_index(name=index_name)
            status = getattr(description, "status", {})
            if isinstance(status, dict):
                is_ready = bool(status.get("ready", False))
            else:
                is_ready = bool(getattr(status, "ready", False))

            if is_ready:
                return

            time.sleep(2)

        raise TimeoutError(f"Pinecone index '{index_name}' was not ready within timeout.")
