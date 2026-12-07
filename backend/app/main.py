"""FastAPI application factory and process lifecycle.

The connector registry, the embedding model and the search service are
created once at startup and torn down at shutdown, so the shared HTTP
connection pool lives for the lifetime of the process rather than per
request.

Loading the embedding model costs a few seconds of startup time. That is
paid deliberately at boot rather than on a user's first search, and it is
done in a worker thread so the event loop is never blocked.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import ask, export, health, search
from app.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.services.enrichment.abstracts import AbstractBackfill
from app.services.enrichment.clustering import TopicClusterer
from app.services.enrichment.entities import EntityExtractor, build_entity_extractor
from app.services.qa import PaperAnswerer, ResearchAgent
from app.services.ranking.cache import CachedEmbedder
from app.services.ranking.embeddings import build_embedder
from app.services.ranking.hybrid import FusionStrategy, HybridRanker
from app.services.search_service import SearchService
from app.services.summarization.grounding import GroundingChecker
from app.services.summarization.provider import LLMProvider, build_provider
from app.services.summarization.summarizer import PaperSummarizer
from app.services.summarization.support import SemanticSupportChecker
from app.sources.registry import SourceRegistry
from app.storage.paper_store import PaperStore
from app.storage.search_cache import SearchCache
from app.storage.summary_cache import SummaryCache

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    registry = SourceRegistry(settings)
    embedder = await _build_embedder(settings)
    ranker = _build_ranker(settings, embedder)
    clusterer = (
        TopicClusterer(
            embedder,
            max_clusters=settings.max_clusters,
            min_papers=settings.min_papers_to_cluster,
        )
        if embedder is not None and settings.clustering_enabled
        else None
    )
    extractor = await _build_entity_extractor(settings)
    cache = _build_summary_cache(settings)
    provider = _build_provider(settings)
    checker = _build_checker(settings, embedder)
    summarizer = _build_summarizer(settings, cache, provider, checker)
    paper_store = (
        PaperStore(settings.paper_store_path) if settings.paper_store_path else None
    )
    search_cache = _build_search_cache(settings)
    backfill = (
        AbstractBackfill(settings) if settings.abstract_backfill_enabled else None
    )

    app.state.registry = registry
    app.state.embedder = embedder
    app.state.ranker = ranker
    app.state.clusterer = clusterer
    app.state.entity_extractor = extractor
    app.state.summary_cache = cache
    app.state.summarizer = summarizer
    app.state.paper_store = paper_store
    app.state.search_cache = search_cache
    app.state.abstract_backfill = backfill
    app.state.search_service = SearchService(
        registry,
        settings,
        ranker,
        extractor,
        clusterer,
        summarizer,
        paper_store,
        search_cache,
        backfill,
    )
    answerer = PaperAnswerer(provider, embedder, checker)
    app.state.answerer = answerer
    app.state.research_agent = ResearchAgent(
        provider, answerer, app.state.search_service.retrieve
    )
    logger.info(
        "%s started | sources: %s | ranking: %s | entities: %s | clustering: %s "
        "| summaries: %s | search cache: %s",
        settings.app_name,
        ", ".join(source.display_name for source in registry.all()),
        f"{ranker.strategy.value} on {ranker.model_id}" if ranker else "disabled",
        extractor.model_id if extractor else "disabled",
        "on" if clusterer else "disabled",
        summarizer.model_id if summarizer else "disabled",
        f"{search_cache.ttl_seconds}s ttl" if search_cache else "disabled",
    )
    try:
        yield
    finally:
        await registry.aclose()
        if cache is not None:
            cache.close()
        if search_cache is not None:
            search_cache.close()
        if backfill is not None:
            await backfill.aclose()
        if paper_store is not None:
            paper_store.close()
        logger.info("shutdown complete")


async def _build_embedder(settings: Settings) -> CachedEmbedder | None:
    """Load the embedding model once, wrapped in a shared cache.

    One instance is shared by the ranker and the clusterer, which both embed
    the same papers during a single search: the second consumer gets them
    from the cache instead of paying for another forward pass.

    Loading is synchronous and slow, so it runs in a thread. If the model
    cannot be loaded at all, ``build_embedder`` degrades to the hashing
    fallback rather than leaving the service unable to rank.
    """
    if not (settings.ranking_enabled or settings.clustering_enabled):
        return None
    return CachedEmbedder(
        await asyncio.to_thread(build_embedder, settings.embedding_model)
    )


def _build_ranker(
    settings: Settings, embedder: CachedEmbedder | None
) -> HybridRanker | None:
    """Construct the ranker, or ``None`` if ranking is switched off."""
    if not settings.ranking_enabled or embedder is None:
        return None
    return HybridRanker(
        embedder,
        strategy=FusionStrategy(settings.ranking_strategy),
        alpha=settings.ranking_alpha,
    )


async def _build_entity_extractor(settings: Settings) -> EntityExtractor | None:
    """Load the NER pipeline, or ``None`` if entity extraction is off."""
    if not settings.entities_enabled:
        return None
    return await asyncio.to_thread(build_entity_extractor, settings.ner_model)


def _build_search_cache(settings: Settings) -> SearchCache | None:
    """Open the SQLite search cache, or ``None`` if caching is off.

    A zero TTL is treated as off rather than as "expire immediately", so
    disabling the cache does not leave a table growing with rows nothing
    will ever read.
    """
    if not settings.search_cache_enabled or settings.search_cache_ttl_seconds <= 0:
        return None
    if not settings.search_cache_path:
        return None
    return SearchCache(settings.search_cache_path, settings.search_cache_ttl_seconds)


def _build_summary_cache(settings: Settings) -> SummaryCache | None:
    """Open the SQLite summary cache, or ``None`` if caching is off."""
    if not settings.summaries_enabled or not settings.summary_cache_path:
        return None
    return SummaryCache(settings.summary_cache_path)


def _build_provider(settings: Settings) -> LLMProvider | None:
    """The one language model client, shared by summaries, answers and the agent."""
    return build_provider(
        settings.llm_provider,
        settings.mistral_api_key,
        settings.summary_model,
        gemini_api_key=settings.gemini_api_key,
        gemini_model=settings.gemini_model,
    )


def _build_checker(
    settings: Settings, embedder: CachedEmbedder | None
) -> GroundingChecker:
    # The support check reuses the embedder that ranking and clustering
    # already loaded rather than adding a second model to the process.
    support = (
        SemanticSupportChecker(embedder, min_support=settings.grounding_min_support)
        if embedder is not None and settings.grounding_min_support > 0
        else None
    )
    return GroundingChecker(min_overlap=settings.grounding_min_overlap, support=support)


def _build_summarizer(
    settings: Settings,
    cache: SummaryCache | None,
    provider: LLMProvider | None,
    checker: GroundingChecker,
) -> PaperSummarizer | None:
    """Construct the summarizer.

    Note that a missing API key does not disable this stage. The provider
    comes back as ``None`` and the summarizer produces extractive summaries
    instead, so the feature still works - visibly worse and clearly
    labelled - on a clone with no credentials.
    """
    if not settings.summaries_enabled:
        return None
    return PaperSummarizer(
        provider,
        checker=checker,
        cache=cache,
        max_concurrent=settings.summary_max_concurrent,
        max_attempts=settings.summary_max_attempts,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. Accepts injected settings for tests."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        summary="AI-powered scientific literature search across PubMed, arXiv and Crossref.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.llm_request_times = deque[float]()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(search.router)
    app.include_router(export.router)
    app.include_router(ask.router)
    return app


app = create_app()
