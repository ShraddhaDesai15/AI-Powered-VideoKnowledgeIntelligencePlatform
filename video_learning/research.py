
"""Web research with fallback search engines and numbered citations."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from ddgs import DDGS
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)

# Each backend is tried independently.
SEARCH_BACKENDS = (
    "bing",
    "brave",
    "mojeek",
    "duckduckgo",
)


def _get_search_query(question: str) -> str:
    """Extract the actual research question from the API context."""

    marker = "Answer this research question with current web sources:"

    position = question.lower().find(marker.lower())

    if position >= 0:
        return question[position + len(marker):].strip()

    return question.strip()


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """Search using independent fallback backends."""

    if not query or not query.strip():
        raise ValueError("Enter a research question first.")

    search_query = _get_search_query(query)

    region = os.getenv("DDGS_REGION", "in-en")
    result_limit = max(1, min(int(max_results), 8))

    raw_results = []
    successful_backend = None
    failures = []

    for backend in SEARCH_BACKENDS:
        try:
            logger.info(
                "Trying online search backend: %s",
                backend,
            )

            raw_results = DDGS(timeout=20).text(
                search_query,
                region=region,
                safesearch="moderate",
                max_results=result_limit,
                backend=backend,
            )

            if raw_results:
                successful_backend = backend

                logger.info(
                    "Online search succeeded using %s (%s results).",
                    backend,
                    len(raw_results),
                )

                break

            failures.append(f"{backend}: no results returned")

        except Exception as exc:
            failures.append(f"{backend}: {type(exc).__name__}")

            logger.warning(
                "Search backend %s failed: %s",
                backend,
                exc,
            )

    if not raw_results:
        logger.error(
            "All online search backends failed: %s",
            "; ".join(failures),
        )

        raise RuntimeError(
            "Live web search is temporarily unavailable. "
            "All configured search providers failed. "
            "Check your internet connection and try again later."
        )

    sources = []
    seen_urls = set()

    for item in raw_results:
        url = item.get("href") or item.get("url")

        if (
            not url
            or not str(url).startswith(("http://", "https://"))
            or url in seen_urls
        ):
            continue

        seen_urls.add(url)

        sources.append({
            "title": str(item.get("title") or "Web source"),
            "url": str(url),
            "snippet": str(
                item.get("body") or item.get("snippet") or ""
            )[:1200],
        })

    logger.info(
        "Collected %s research sources using %s.",
        len(sources),
        successful_backend,
    )

    if not sources:
        raise RuntimeError(
            "The search provider returned results, but none contained "
            "usable source links."
        )

    return sources


def answer_with_web_sources(
    question: str,
    sources: list[dict],
) -> str:
    """Generate an answer using actual search snippets."""

    if not sources:
        return (
            "I could not find usable web sources for this question. "
            "Please try a more specific query."
        )

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing from the main project's .env file."
        )

    llm = ChatGroq(
        groq_api_key=api_key,
        model=os.getenv(
            "GROQ_RESEARCH_MODEL",
            "openai/gpt-oss-20b",
        ),
        temperature=0.1,
    )

    source_text = "\n\n".join(
        (
            f"[{index}] {source['title']}\n"
            f"URL: {source['url']}\n"
            f"Snippet: {source['snippet']}"
        )
        for index, source in enumerate(sources, start=1)
    )

    response = llm.invoke([
        SystemMessage(
            content=(
                "Answer the user's question using only the supplied "
                "web search result titles and snippets. "
                "Cite factual claims with matching numbered references "
                "such as [1] or [2]. "
                "Never invent citations or claim that a source says "
                "something not present in its snippet. "
                "If the snippets are insufficient, explain what "
                "cannot be verified. Distinguish disagreement "
                "and uncertainty."
            )
        ),
        HumanMessage(
            content=(
                f"Question: {question}\n\n"
                f"Search results:\n{source_text}"
            )
        ),
    ])

    content = response.content

    if isinstance(content, list):
        content = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
        )

    return str(content).strip()


def research_answer(
    question: str,
    max_results: int = 5,
) -> dict:
    """Search the web and generate an answer with numbered references."""

    sources = search_web(
        question,
        max_results=max_results,
    )

    answer = answer_with_web_sources(
        _get_search_query(question),
        sources,
    )

    return {
        "answer": answer,
        "sources": sources,
        "grounded": bool(sources),
    }
