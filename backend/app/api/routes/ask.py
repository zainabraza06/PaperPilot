"""Question answering and the research assistant.

Both spend language-model quota on an endpoint with no login, so they share
a per-minute cap.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.api.deps import AnswererDep, PaperStoreDep, ResearchAgentDep
from app.core.logging import get_logger
from app.models.ask import (
    AskRequest,
    AskResponse,
    ResearchEvent,
    ResearchEventType,
    ResearchRequest,
)

logger = get_logger(__name__)


def limit_llm_requests(request: Request) -> None:
    """Refuse once this instance has served its allowance for the minute."""
    recent: deque[float] = request.app.state.llm_request_times
    now = time.monotonic()
    while recent and now - recent[0] > 60:
        recent.popleft()
    if len(recent) >= request.app.state.settings.ask_requests_per_minute:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many questions right now. Please wait a minute and try again.",
        )
    recent.append(now)


router = APIRouter(prefix="/api", tags=["ask"], dependencies=[Depends(limit_llm_requests)])


@router.post("/ask", response_model=AskResponse, summary="Ask a question about retrieved papers")
async def ask(request: AskRequest, answerer: AnswererDep, store: PaperStoreDep) -> AskResponse:
    """Answer from papers the server retrieved itself, never from client-supplied text."""
    papers = store.get_many(request.paper_ids)
    if not papers:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "none of the requested papers are known; run a search first",
        )
    return await answerer.answer(request.question, papers)


@router.post(
    "/research",
    summary="Let the research assistant search and answer",
    responses={200: {"model": ResearchEvent, "description": "One JSON event per line."}},
)
async def research(request: ResearchRequest, agent: ResearchAgentDep) -> StreamingResponse:
    """Stream the agent's progress as newline-delimited JSON."""

    async def lines() -> AsyncIterator[str]:
        try:
            async for event in agent.run(request.question):
                yield event.model_dump_json() + "\n"
        except Exception:
            logger.exception("research run failed")
            failed = ResearchEvent(
                type=ResearchEventType.ERROR, message="The research run failed. Please try again."
            )
            yield failed.model_dump_json() + "\n"

    return StreamingResponse(
        lines(),
        media_type="application/x-ndjson",
        # Without this nginx buffers the stream and the steps arrive all at once.
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )
