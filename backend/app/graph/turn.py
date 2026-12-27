"""Typed public contract for one RAG answer-producing turn."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal, Optional, Protocol, runtime_checkable

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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


class CacheOutcome(BaseModel):
    status: str
    score: Optional[float] = None
    write_status: str = "skipped"
    skip_reason: Optional[str] = None


class TurnResult(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    rewritten_query: str = ""
    search_queries: list[str] = Field(default_factory=list)
    rerank_fallback: bool = False
    image_fallback: bool = False
    cache_outcome: CacheOutcome

    @model_validator(mode="before")
    @classmethod
    def _accept_cache_alias(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and "cache_outcome" not in data
            and "cache" in data
        ):
            return {**data, "cache_outcome": data["cache"]}
        return data

    @field_validator("answer")
    @classmethod
    def _require_answer(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A turn result requires a non-empty answer")
        return value

    @property
    def cache(self) -> CacheOutcome:
        """Alias for callers that name the cache outcome field `cache`."""
        return self.cache_outcome


class SourcesEvent(BaseModel):
    name: Literal["sources"] = "sources"
    data: list[dict[str, Any]] = Field(default_factory=list)


class TokenEvent(BaseModel):
    name: Literal["token"] = "token"
    data: dict[str, Any]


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
