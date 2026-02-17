"""Internet search fallback service."""

from __future__ import annotations

import re
from typing import Any

from langchain_openai import ChatOpenAI

from src.core.prompts import WEB_QA_PROMPT


class InternetSearchService:
    """Searches the web and synthesizes an answer using the chat model."""

    def __init__(self, llm: ChatOpenAI) -> None:
        """Initialize the service with a shared LLM instance."""
        self._llm = llm
        self._search_tool: Any | None = None

    def answer_question(self, question: str) -> tuple[str, list[str], str]:
        """Search the web and produce a final answer.

        Returns:
            A tuple containing final answer, extracted links, and raw search context.
        """
        search_context = self._get_search_tool().run(question)
        response = self._llm.invoke(
            [
                ("system", WEB_QA_PROMPT),
                (
                    "human",
                    f"Question:\n{question}\n\nSearch results:\n{search_context}",
                ),
            ]
        )

        answer_text = str(response.content).strip()
        links = self._extract_links(search_context)
        return answer_text, links, search_context

    def _get_search_tool(self) -> Any:
        """Lazily initialize the DuckDuckGo tool.

        This keeps app startup resilient even when internet-fallback dependencies
        are missing and only raises when fallback search is actually needed.
        """
        if self._search_tool is not None:
            return self._search_tool

        try:
            from langchain_community.tools import DuckDuckGoSearchRun
        except Exception as exc:  # pragma: no cover - dependency import issue
            raise RuntimeError(
                "Internet search tool is unavailable. Install dependencies with: "
                "`pip install -r requirements.txt` (or `pip install -U ddgs`)."
            ) from exc

        try:
            self._search_tool = DuckDuckGoSearchRun()
        except Exception as exc:  # pragma: no cover - runtime initialization issue
            raise RuntimeError(
                "Failed to initialize DuckDuckGo search. Install/update `ddgs` with: "
                "`pip install -U ddgs`."
            ) from exc

        return self._search_tool

    def _extract_links(self, text: str) -> list[str]:
        """Extract unique HTTP(S) links from search result text."""
        return sorted(set(re.findall(r"https?://[^\s,\]\)\">]+", text)))
