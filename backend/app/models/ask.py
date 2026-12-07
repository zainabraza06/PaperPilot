"""Question answering over retrieved papers, and the agent that drives it."""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from app.models.base import ApiModel
from app.models.summary import GroundingIssue


class AskRequest(ApiModel):
    """A question about papers the server has already retrieved."""

    question: str = Field(min_length=3, max_length=500)
    paper_ids: list[str] = Field(min_length=1, max_length=300)


class ResearchRequest(ApiModel):
    """A question for the research assistant, which finds its own papers."""

    question: str = Field(min_length=3, max_length=500)


class AnswerSource(ApiModel):
    """One paper the answer was allowed to draw on."""

    number: int = Field(description="The number used to cite it in the answer.")
    paper_id: str
    title: str
    url: str
    year: int | None = None
    passage: str = Field(description="The retrieved text the model was shown.")


class AnswerClaim(ApiModel):
    """One sentence of the answer that survived the grounding check."""

    text: str
    citations: list[int]
    cautions: list[GroundingIssue] = Field(default_factory=list)


class RemovedClaim(ApiModel):
    """A sentence the model wrote that the user is not shown as fact."""

    text: str
    reason: str


class AskResponse(ApiModel):
    """A cited answer, or an explanation of why there is none."""

    question: str
    claims: list[AnswerClaim] = Field(default_factory=list)
    removed: list[RemovedClaim] = Field(default_factory=list)
    sources: list[AnswerSource] = Field(default_factory=list)
    reason: str | None = Field(default=None, description="Why there is no answer.")
    model: str | None = None
    elapsed_ms: int = 0


class ResearchEventType(str, Enum):
    PLANNING = "planning"
    SEARCHING = "searching"
    FOUND = "found"
    ANSWERING = "answering"
    DONE = "done"
    ERROR = "error"


class ResearchEvent(ApiModel):
    """One line of the research assistant's progress stream."""

    type: ResearchEventType
    message: str
    query: str | None = None
    answer: AskResponse | None = None
