"""Cited answers and the research agent, with a scripted model and no network."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_answerer, get_paper_store, get_research_agent
from app.config import Settings
from app.main import create_app
from app.models.ask import AskResponse, ResearchEvent, ResearchEventType
from app.models.paper import Paper, SourceName
from app.services.qa.agent import ResearchAgent, parse_decision
from app.services.qa.answerer import PaperAnswerer
from app.services.ranking.embeddings import HashingEmbedder
from app.services.summarization.grounding import GroundingChecker
from app.services.summarization.provider import LLMRateLimitedError

ABSTRACT = (
    "Prime editing enables precise genome edits without double-strand breaks. "
    "Editing efficiency reached 42% in primary human fibroblasts."
)


def paper(key: str, abstract: str | None = ABSTRACT) -> Paper:
    return Paper(
        id=key,
        source=SourceName.ARXIV,
        source_id=key,
        title=f"Prime editing study {key}",
        abstract=abstract,
        url=f"https://example.org/{key}",
        published_date=date(2024, 1, 1),
    )


class ScriptedProvider:
    """Returns the queued replies in order; an exception is raised instead."""

    model_id = "scripted"

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def complete(self, system: str, user: str, *, max_tokens: int = 300) -> str:
        self.prompts.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def answerer(provider: ScriptedProvider | None) -> PaperAnswerer:
    return PaperAnswerer(provider, HashingEmbedder(), GroundingChecker())


GOOD = "Prime editing enables precise genome edits without double-strand breaks [1]."
INVENTED = "Editing efficiency reached 97% in primary human fibroblasts [1]."


async def test_a_supported_sentence_keeps_its_citation() -> None:
    result = await answerer(ScriptedProvider(GOOD)).answer("What is prime editing?", [paper("a")])

    assert [claim.citations for claim in result.claims] == [[1]]
    assert "[1]" not in result.claims[0].text
    assert result.sources[0].paper_id == "a"
    assert result.sources[0].year == 2024
    assert result.removed == []


async def test_a_citation_written_after_the_full_stop_still_counts() -> None:
    reply = "Prime editing enables precise genome edits without double-strand breaks. [1]"
    result = await answerer(ScriptedProvider(reply)).answer("What is it?", [paper("a")])
    assert result.claims[0].citations == [1]


async def test_an_invented_number_is_removed_after_one_retry() -> None:
    provider = ScriptedProvider(f"{GOOD} {INVENTED}", f"{GOOD} {INVENTED}")
    result = await answerer(provider).answer("How efficient?", [paper("a")])

    assert len(result.claims) == 1
    assert "97" in result.removed[0].text
    assert len(provider.prompts) == 2
    assert "97" in provider.prompts[1]  # the failure is fed back


@pytest.mark.parametrize(
    "sentence",
    [
        "Prime editing enables precise genome edits.",  # no citation
        "Prime editing enables precise genome edits [7].",  # no such source
    ],
)
async def test_an_uncited_or_miscited_sentence_is_never_shown(sentence: str) -> None:
    result = await answerer(ScriptedProvider(sentence, sentence)).answer("What?", [paper("a")])
    assert result.claims == []
    assert result.removed
    assert result.reason


async def test_insufficient_evidence_is_reported_not_invented() -> None:
    result = await answerer(ScriptedProvider("INSUFFICIENT")).answer("Why?", [paper("a")])
    assert result.claims == []
    assert result.reason is not None and "enough" in result.reason


async def test_a_throttled_model_is_explained() -> None:
    provider = ScriptedProvider(LLMRateLimitedError("slow down"))
    result = await answerer(provider).answer("Why?", [paper("a")])
    assert result.reason is not None and "rate limited" in result.reason


async def test_papers_without_abstracts_cost_no_model_call() -> None:
    provider = ScriptedProvider()
    result = await answerer(provider).answer("Why?", [paper("a", abstract=None)])
    assert result.reason is not None
    assert provider.prompts == []


def test_retrieval_is_bounded_per_paper_and_overall() -> None:
    long = " ".join(f"Sentence number {i} concerns prime editing." for i in range(30))
    sources = answerer(None).retrieve("prime editing", [paper(str(i), long) for i in range(10)])
    assert 4 <= len(sources) <= 8
    assert [source.number for source in sources] == list(range(1, len(sources) + 1))


# --- the agent ---------------------------------------------------------------


def search(query: str) -> str:
    return f'{{"action": "search", "query": "{query}", "reason": "need evidence"}}'


class Retriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def __call__(self, query: str) -> list[Paper]:
        self.queries.append(query)
        return [paper(f"p{len(self.queries)}")]


async def events(provider: ScriptedProvider, retrieve: Retriever) -> list[ResearchEvent]:
    agent = ResearchAgent(provider, answerer(provider), retrieve)
    return [event async for event in agent.run("How does prime editing work?")]


async def test_the_model_chooses_the_queries_and_when_to_stop() -> None:
    provider = ScriptedProvider(
        search("prime editing"), search("pegRNA design"), '{"action": "answer"}', GOOD
    )
    retrieve = Retriever()
    seen = await events(provider, retrieve)

    assert retrieve.queries == ["prime editing", "pegRNA design"]
    assert seen[-1].type is ResearchEventType.DONE
    assert seen[-1].answer is not None and seen[-1].answer.claims


async def test_the_search_budget_is_enforced() -> None:
    provider = ScriptedProvider(search("one"), search("two"), search("three"), GOOD)
    retrieve = Retriever()
    await events(provider, retrieve)
    assert len(retrieve.queries) == 3


async def test_a_repeated_query_ends_the_loop() -> None:
    provider = ScriptedProvider(search("same"), search("Same"), GOOD)
    retrieve = Retriever()
    await events(provider, retrieve)
    assert retrieve.queries == ["same"]


async def test_the_agent_still_searches_when_the_model_cannot_decide() -> None:
    provider = ScriptedProvider("no idea", "still no idea", GOOD)
    retrieve = Retriever()
    await events(provider, retrieve)
    assert retrieve.queries == ["How does prime editing work?"]


def test_decisions_survive_surrounding_text() -> None:
    decision = parse_decision('json {"action": "search", "query": "base editors"} ')
    assert decision is not None and decision.query == "base editors"
    assert parse_decision('{"action": "delete"}') is None
    assert parse_decision("[1, 2]") is None


# --- the API -----------------------------------------------------------------


class StubStore:
    def get_many(self, paper_ids: Sequence[str]) -> list[Paper]:
        return [paper(i) for i in paper_ids if i != "unknown"]


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app(Settings(ask_requests_per_minute=3))
    provider = ScriptedProvider(GOOD, search("prime editing"), '{"action": "answer"}', GOOD)
    shared = answerer(provider)
    app.dependency_overrides[get_answerer] = lambda: shared
    app.dependency_overrides[get_paper_store] = StubStore
    app.dependency_overrides[get_research_agent] = lambda: ResearchAgent(
        provider, shared, Retriever()
    )
    yield TestClient(app)


def test_ask_then_research_then_the_cap(client: TestClient) -> None:
    asked = client.post("/api/ask", json={"question": "What is it?", "paper_ids": ["a"]})
    assert asked.status_code == 200
    assert AskResponse.model_validate(asked.json()).claims

    streamed = client.post("/api/research", json={"question": "How does it work?"})
    assert streamed.headers["content-type"].startswith("application/x-ndjson")
    lines = [ResearchEvent.model_validate_json(line) for line in streamed.text.splitlines()]
    assert lines[-1].type is ResearchEventType.DONE

    missing = client.post("/api/ask", json={"question": "What?", "paper_ids": ["unknown"]})
    assert missing.status_code == 404
    capped = client.post("/api/ask", json={"question": "What?", "paper_ids": ["a"]})
    assert capped.status_code == 429
