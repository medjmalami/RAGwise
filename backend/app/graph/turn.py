"""Typed public contract for one RAG answer-producing turn."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal, Optional, Protocol, runtime_checkable

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field, field_validator


class GenerationError(Exception):
    """Raised when the graph cannot produce a usable answer."""


class HistoryMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    content: str
    paper_ids: Optional[list[str]] = None


class TurnInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: str
    history: list[HistoryMessage] = Field(default_factory=list)
    summary: Optional[str] = None
    top_k: int = 5


class SourceImage(BaseModel):
    path: str
    n: int


class Source(BaseModel):
    score: Optional[float] = None
    retrieval_score: Optional[float] = None
    hybrid_rank: Optional[int] = None
    chunk_id: Optional[str] = None
    paper_id: Optional[str] = None
    text: Optional[str] = None
    payload: dict[str, Any] = Field(default_factory=dict)
    images: list[SourceImage] = Field(default_factory=list)


CacheStatus = Literal["hit", "miss", "error", "skipped"]
CacheWriteStatus = Literal["pending", "written", "skipped", "error"]
CacheSkipReason = Literal[
    "disabled",
    "follow_up",
    "invalid_payload",
    "writes_disabled",
    "no_embedding",
    "no_chunks",
    "retrieval_failed",
    "fallback",
    "empty_answer",
    "abstention",
]


class CacheOutcome(BaseModel):
    status: CacheStatus
    score: Optional[float] = None
    write_status: CacheWriteStatus = "skipped"
    skip_reason: Optional[CacheSkipReason] = None


class TurnResult(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    rewritten_query: str = ""
    search_queries: list[str] = Field(default_factory=list)
    rerank_fallback: bool = False
    image_fallback: bool = False
    cache_outcome: CacheOutcome

    @field_validator("answer")
    @classmethod
    def _require_answer(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A turn result requires a non-empty answer")
        return value

    @property
    def image_references(self) -> list[dict[str, Any]]:
        """Image references in canonical source/image order."""
        return [
            {
                "n": image.n,
                "chunk_id": source.chunk_id,
                "paper_id": source.paper_id,
                "path": image.path,
            }
            for source in self.sources
            for image in source.images
        ]


def serialize_sources(sources: list[Source]) -> list[dict[str, Any]]:
    """JSON-ready canonical source payload shared by sources and done events."""
    return [source.model_dump(mode="json") for source in sources]


class SourcesEvent(BaseModel):
    name: Literal["sources"] = "sources"
    data: list[dict[str, Any]] = Field(default_factory=list)


class TokenEvent(BaseModel):
    name: Literal["token"] = "token"
    data: dict[str, str]


class ResetEvent(BaseModel):
    name: Literal["reset"] = "reset"
    data: dict[str, Any] = Field(default_factory=dict)


TurnEvent = SourcesEvent | TokenEvent | ResetEvent


@runtime_checkable
class TurnRunner(Protocol):
    def stream_turn(
        self, turn: TurnInput, config: Optional[RunnableConfig] = None
    ) -> AsyncIterator[TurnEvent | TurnResult]: ...

    async def run_turn(
        self, turn: TurnInput, config: Optional[RunnableConfig] = None
    ) -> TurnResult: ...
