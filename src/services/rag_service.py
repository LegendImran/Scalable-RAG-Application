"""RAG decisioning and question-answer orchestration."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from src.core.models import AnswerResult
from src.core.prompts import CONTEXT_GATE_PROMPT, DOCUMENT_QA_PROMPT
from src.services.internet_service import InternetSearchService
from src.services.vector_store_service import VectorStoreService


class RAGService:
    """Routes questions to document-grounded or internet-grounded answering."""

    def __init__(
        self,
        llm: ChatOpenAI,
        vector_store_service: VectorStoreService,
        internet_service: InternetSearchService,
        top_k: int,
        min_similarity_score: float,
    ) -> None:
        """Initialize dependencies and retrieval thresholds."""
        self._llm = llm
        self._vector_store_service = vector_store_service
        self._internet_service = internet_service
        self._top_k = top_k
        self._min_similarity_score = min_similarity_score

    def answer_question(self, question: str, namespace: str) -> AnswerResult:
        """Answer a user question from documents or fallback to internet."""
        retrieved = self._vector_store_service.similarity_search_with_score(
            query=question,
            namespace=namespace,
            k=self._top_k,
        )

        if not retrieved:
            return self._answer_from_internet(question, reason="no_retrieval_results")

        documents = [doc for doc, _score in retrieved]
        max_score = max(score for _doc, score in retrieved)

        if max_score < self._min_similarity_score:
            return self._answer_from_internet(
                question,
                reason=f"low_similarity_score:{max_score:.3f}",
            )

        if not self._is_context_sufficient(question, documents):
            return self._answer_from_internet(question, reason="llm_context_gate_insufficient")

        document_answer = self._answer_from_documents(question, documents)
        if self._looks_like_missing_document_answer(document_answer):
            return self._answer_from_internet(question, reason="document_answer_not_found")

        return AnswerResult(
            answer=document_answer,
            source="documents",
            citations=self._build_document_citations(documents),
            debug={"max_similarity_score": round(max_score, 4)},
        )

    def _is_context_sufficient(self, question: str, documents: list[Document]) -> bool:
        """Use the LLM as a strict gate for context sufficiency."""
        context_text = self._format_context(documents)
        response = self._llm.invoke(
            [
                ("system", CONTEXT_GATE_PROMPT),
                (
                    "human",
                    f"Question:\n{question}\n\nContext:\n{context_text}",
                ),
            ]
        )
        decision = str(response.content).strip().upper()
        return decision.startswith("SUFFICIENT")

    def _answer_from_documents(self, question: str, documents: list[Document]) -> str:
        """Generate an answer using only retrieved document context."""
        context_text = self._format_context(documents)
        response = self._llm.invoke(
            [
                ("system", DOCUMENT_QA_PROMPT),
                (
                    "human",
                    f"Question:\n{question}\n\nDocument context:\n{context_text}",
                ),
            ]
        )
        return str(response.content).strip()

    def _answer_from_internet(self, question: str, reason: str) -> AnswerResult:
        """Fetch answer from web search results when docs are insufficient."""
        answer, links, _search_context = self._internet_service.answer_question(question)
        return AnswerResult(
            answer=answer,
            source="internet",
            citations=links,
            debug={"fallback_reason": reason},
        )

    def _format_context(self, documents: list[Document]) -> str:
        """Format document chunks into a compact prompt context block."""
        sections: list[str] = []
        for index, document in enumerate(documents, start=1):
            source = document.metadata.get("source", "unknown")
            page = document.metadata.get("page")
            location = f"{source} (page {page + 1})" if isinstance(page, int) else source
            sections.append(f"[{index}] {location}\n{document.page_content}")

        return "\n\n".join(sections)

    def _build_document_citations(self, documents: list[Document]) -> list[str]:
        """Create unique source citations from retrieved documents."""
        citations: list[str] = []
        seen: set[str] = set()

        for document in documents:
            source = document.metadata.get("source", "unknown")
            page = document.metadata.get("page")
            citation = f"{source} (page {page + 1})" if isinstance(page, int) else source
            if citation not in seen:
                seen.add(citation)
                citations.append(citation)

        return citations

    def _looks_like_missing_document_answer(self, answer: str) -> bool:
        """Detect explicit no-answer markers from the document answer prompt."""
        normalized = answer.strip().upper()
        return "NOT_FOUND_IN_DOCUMENTS" in normalized
