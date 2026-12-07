"""Retrieve, generate, verify: a cited answer from retrieved abstracts.

1. **Retrieve.** Abstracts are cut into short passages, and the ones closest
   to the question are picked with the embedder that ranking already loaded.
2. **Generate.** The model sees only those passages, numbered, and must cite
   one on every sentence.
3. **Verify.** Each sentence goes through the same grounding check as the
   summaries, against only the passages it cites. A sentence that fails, or
   cites nothing, is removed and reported rather than shown as fact.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Sequence

from app.core.logging import get_logger
from app.models.ask import AnswerClaim, AnswerSource, AskResponse, RemovedClaim
from app.models.paper import Paper
from app.services.qa.prompts import (
    ANSWER_SYSTEM,
    INSUFFICIENT,
    build_answer_prompt,
    build_answer_retry_prompt,
)
from app.services.ranking.embeddings import Embedder
from app.services.summarization.grounding import GroundingChecker
from app.services.summarization.provider import LLMError, LLMProvider
from app.services.summarization.support import split_sentences

logger = get_logger(__name__)

_PASSAGE_SENTENCES = 3
_MAX_PASSAGES = 8
_MAX_PASSAGES_PER_PAPER = 2
#: Shorter than this is a placeholder such as "No abstract available."
_MIN_PASSAGE_WORDS = 8

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
#: "claim. [1]" is moved to "claim [1]." so the sentence keeps its citation.
_TRAILING_CITATION = re.compile(r"([.!?])\s*((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)")


class PaperAnswerer:
    """Answers a question from a set of papers, with a citation per sentence."""

    def __init__(
        self,
        provider: LLMProvider | None,
        embedder: Embedder | None,
        checker: GroundingChecker,
    ) -> None:
        self._provider = provider
        self._embedder = embedder
        self._checker = checker

    async def answer(self, question: str, papers: Sequence[Paper]) -> AskResponse:
        started = time.perf_counter()
        response = await self._answer(question, papers)
        response.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return response

    async def _answer(self, question: str, papers: Sequence[Paper]) -> AskResponse:
        if self._provider is None or self._embedder is None:
            return AskResponse(question=question, reason="No language model is configured.")

        sources = await asyncio.to_thread(self.retrieve, question, papers)
        if not sources:
            return AskResponse(
                question=question, reason="None of these papers has an abstract to answer from."
            )
        block = "\n\n".join(f"[{s.number}] {s.title}\n{s.passage}" for s in sources)
        result = AskResponse(question=question, sources=sources, model=self._provider.model_id)

        prompt = build_answer_prompt(question, block)
        for attempt in (1, 2):
            try:
                text = await self._provider.complete(ANSWER_SYSTEM, prompt, max_tokens=500)
            except LLMError as exc:
                logger.warning("answer generation failed: %s", exc)
                if attempt == 1:
                    result.reason = (
                        "The language model is unavailable or rate limited. Try again in a minute."
                    )
                break
            if text.strip().strip(".").upper() == INSUFFICIENT:
                if attempt == 1:
                    result.reason = "These papers do not contain enough to answer that."
                break
            claims, removed = await asyncio.to_thread(self.verify, text, sources)
            # A retry replaces the first answer only if more of it holds up.
            if attempt == 1 or len(claims) > len(result.claims):
                result.claims, result.removed = claims, removed
            if not removed:
                break
            problems = "\n".join(f'- "{item.text}": {item.reason}' for item in removed)
            prompt = build_answer_retry_prompt(question, block, problems)

        if not result.claims and result.reason is None:
            result.reason = "No sentence of the generated answer passed the grounding check."
        return result

    def retrieve(self, question: str, papers: Sequence[Paper]) -> list[AnswerSource]:
        """The passages closest to the question, grouped into numbered sources."""
        assert self._embedder is not None
        passages: list[tuple[Paper, int, str]] = []
        for paper in papers:
            if not paper.abstract:
                continue
            sentences = split_sentences(paper.abstract)
            for start in range(0, len(sentences), _PASSAGE_SENTENCES):
                text = " ".join(sentences[start : start + _PASSAGE_SENTENCES])
                if len(text.split()) >= _MIN_PASSAGE_WORDS:
                    passages.append((paper, start, text))
        if not passages:
            return []

        vectors = self._embedder.encode([f"{p.title}. {text}" for p, _, text in passages])
        scores = vectors @ self._embedder.encode([question])[0]

        chosen: dict[str, list[tuple[int, str]]] = {}
        by_id: dict[str, Paper] = {}
        taken = 0
        for index in sorted(range(len(passages)), key=lambda i: float(scores[i]), reverse=True):
            paper, start, text = passages[index]
            if len(chosen.get(paper.id, [])) >= _MAX_PASSAGES_PER_PAPER:
                continue
            chosen.setdefault(paper.id, []).append((start, text))
            by_id[paper.id] = paper
            taken += 1
            if taken == _MAX_PASSAGES:
                break

        return [
            AnswerSource(
                number=number,
                paper_id=paper_id,
                title=by_id[paper_id].title,
                url=by_id[paper_id].url,
                year=date.year if (date := by_id[paper_id].published_date) else None,
                passage=" ".join(text for _, text in sorted(parts)),
            )
            for number, (paper_id, parts) in enumerate(chosen.items(), start=1)
        ]

    def verify(
        self, text: str, sources: Sequence[AnswerSource]
    ) -> tuple[list[AnswerClaim], list[RemovedClaim]]:
        """Check each sentence against the passages it cites, and only those."""
        by_number = {source.number: source for source in sources}
        claims: list[AnswerClaim] = []
        removed: list[RemovedClaim] = []
        for sentence in split_sentences(_TRAILING_CITATION.sub(r" \2\1 ", text)):
            cited = sorted(
                {int(n) for group in _CITATION.findall(sentence) for n in group.split(",")}
            )
            bare = _CITATION.sub("", sentence)
            bare = re.sub(r"\s+([.,;:!?])", r"\1", " ".join(bare.split()))
            if not bare.strip(".!? "):
                continue
            if not cited:
                removed.append(RemovedClaim(text=bare, reason="it cites no source"))
                continue
            if any(number not in by_number for number in cited):
                removed.append(RemovedClaim(text=bare, reason="it cites a source that does not exist"))
                continue
            evidence = " ".join(
                f"{by_number[n].title}. {by_number[n].passage}" for n in cited
            )
            verdict = self._checker.check(bare, evidence)
            if verdict.passed:
                claims.append(AnswerClaim(text=bare, citations=cited, cautions=verdict.advisories))
            else:
                removed.append(
                    RemovedClaim(text=bare, reason="; ".join(i.detail for i in verdict.blocking))
                )
        return claims, removed
