"""Checks for source image access control and slim source projection."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException, Request
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversations.routes.conversation_routes import get_image
from app.db.models import User
from app.graph.turn import Source, SourceImage
from app.services.conversation_service import slim_sources


class _Harness:
    def __init__(self, app, request, user, db, scalar_mock):
        self.app = app
        self.request = request
        self.user = user
        self.db = db
        self.scalar_mock = scalar_mock


@pytest.fixture
def harness():
    app = FastAPI()
    request = Request({"type": "http", "app": app})
    user = User(id=42)
    session = create_autospec(AsyncSession, instance=True)
    return _Harness(app, request, user, session, session.scalar)


async def test_saved_image_and_query_scope(harness):
    with tempfile.TemporaryDirectory() as directory:
        image = Path(directory) / "figure.png"
        image.touch()
        harness.app.state.llm = SimpleNamespace(images_root=directory)
        harness.scalar_mock.return_value = 1
        response = await get_image(
            uuid4(), harness.request, "figure.png", harness.user, harness.db
        )
        assert response.path == image
        assert response.media_type == "image/png"
        harness.scalar_mock.assert_awaited_once()
        call = harness.scalar_mock.await_args
        assert call is not None
        statement = call.args[0].compile(dialect=postgresql.dialect())
        assert "conversations.user_id =" in str(statement)
        assert "conversations.id =" in str(statement)
        assert "@>" in str(statement)


async def test_unreferenced_missing_unsupported_and_traversal(harness):
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "figure.svg").touch()
        harness.app.state.llm = SimpleNamespace(images_root=directory)
        for path, authorized in [
            ("figure.png", None),
            ("missing.png", 1),
            ("figure.svg", 1),
            ("../outside.png", 1),
        ]:
            harness.scalar_mock.return_value = authorized
            with pytest.raises(HTTPException) as error:
                await get_image(
                    uuid4(), harness.request, path, harness.user, harness.db
                )
            assert error.value.status_code == 404


def test_canonical_sources_project_to_unchanged_slim_shape():
    source = Source(
        score=0.82,
        retrieval_score=0.5,
        hybrid_rank=2,
        chunk_id="chunk-1",
        paper_id="paper-1",
        text="Passage text is not persisted.",
        payload={"title": "Display payload is not persisted."},
        images=[SourceImage(path="paper/figure.png", n=1)],
    )
    assert slim_sources([source]) == [
        {
            "paper_id": "paper-1",
            "chunk_id": "chunk-1",
            "score": 0.82,
            "retrieval_score": 0.5,
            "hybrid_rank": 2,
            "images": [{"path": "paper/figure.png", "n": 1}],
        }
    ]
    assert slim_sources([Source()]) == [
        {
            "paper_id": None,
            "chunk_id": None,
            "score": None,
            "retrieval_score": None,
            "hybrid_rank": None,
            "images": [],
        }
    ]
