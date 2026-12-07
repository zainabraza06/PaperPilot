"""A research agent: the model decides what to search and when to stop.

Each turn the model sees the question and the titles found so far, and picks
one action: run another search, or answer. The loop is bounded, because
every turn is a paid, rate-limited call and the endpoint is public. The
answer itself is produced by :class:`PaperAnswerer`, so the agent is held to
the same citation and grounding rules as a question asked by hand.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

from app.core.logging import get_logger
from app.models.ask import ResearchEvent, ResearchEventType
from app.models.paper import Paper
from app.services.qa.answerer import PaperAnswerer
from app.services.qa.prompts import AGENT_SYSTEM, build_agent_prompt
from app.services.summarization.provider import LLMError, LLMProvider

logger = get_logger(__name__)

_MAX_SEARCHES = 3
_TITLES_PER_SEARCH = 8
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)

Retrieve = Callable[[str], Awaitable[list[Paper]]]


@dataclass(frozen=True)
class _Decision:
    query: str | None  # None means "stop searching and answer"
    reason: str


class ResearchAgent:
    """Searches iteratively, then answers from everything it gathered."""

    def __init__(
        self,
        provider: LLMProvider | None,
        answerer: PaperAnswerer,
        retrieve: Retrieve,
        *,
        max_searches: int = _MAX_SEARCHES,
    ) -> None:
        self._provider = provider
        self._answerer = answerer
        self._retrieve = retrieve
        self._max_searches = max_searches

    async def run(self, question: str) -> AsyncIterator[ResearchEvent]:
        if self._provider is None:
            yield ResearchEvent(
                type=ResearchEventType.ERROR, message="No language model is configured."
            )
            return

        papers: dict[str, Paper] = {}
        history: list[str] = []
        tried: set[str] = set()

        for step in range(self._max_searches):
            yield ResearchEvent(type=ResearchEventType.PLANNING, message="Deciding what to do next")
            decision = await self._decide(question, history, self._max_searches - step)
            if decision.query is None or decision.query.lower() in tried:
                if papers:
                    break
                # Answering with nothing gathered is not an option.
                decision = _Decision(question, "Starting with the question itself.")
            assert decision.query is not None
            tried.add(decision.query.lower())
            yield ResearchEvent(
                type=ResearchEventType.SEARCHING, message=decision.reason, query=decision.query
            )

            try:
                found = await self._retrieve(decision.query)
            except Exception:
                logger.exception("research search failed")
                found = []
            new = [paper for paper in found if paper.id not in papers]
            papers.update((paper.id, paper) for paper in new)
            titles = "; ".join(paper.title for paper in found[:_TITLES_PER_SEARCH])
            history.append(f'{step + 1}. "{decision.query}" -> {titles or "no results"}')
            yield ResearchEvent(
                type=ResearchEventType.FOUND,
                message=f"{len(found)} papers, {len(new)} new",
                query=decision.query,
            )

        yield ResearchEvent(
            type=ResearchEventType.ANSWERING,
            message=f"Writing a cited answer from {len(papers)} papers",
        )
        answer = await self._answerer.answer(question, list(papers.values()))
        yield ResearchEvent(type=ResearchEventType.DONE, message="Finished", answer=answer)

    async def _decide(self, question: str, history: list[str], searches_left: int) -> _Decision:
        """Ask the model for the next action, with a safe default if it cannot say."""
        assert self._provider is not None
        fallback = (
            _Decision(None, "Enough gathered.")
            if history
            else _Decision(question, "Starting with the question itself.")
        )
        try:
            text = await self._provider.complete(
                AGENT_SYSTEM,
                build_agent_prompt(question, "\n".join(history), searches_left),
                max_tokens=200,
            )
        except LLMError as exc:
            logger.warning("agent decision failed: %s", exc)
            return fallback
        return parse_decision(text) or fallback


def parse_decision(text: str) -> _Decision | None:
    """Read the model's JSON action; ``None`` if it is not one we understand."""
    match = _JSON_OBJECT.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    reason = str(data.get("reason") or "").strip()[:200]
    if data.get("action") == "answer":
        return _Decision(None, reason)
    query = data.get("query")
    if data.get("action") == "search" and isinstance(query, str) and query.strip():
        return _Decision(query.strip()[:200], reason or "Searching for more evidence.")
    return None
