# Local development commands for RAGWise.
# Run `just dev` from the repository root to start the full stack.

set shell := ["bash", "-euo", "pipefail", "-c"]

# List available recipes
default:
    @just --list

# Install backend dependencies
_install-backend:
    cd backend && uv sync

# Install frontend dependencies
_install-frontend:
    cd frontend && bun install

# Install backend and frontend dependencies
install: _install-backend _install-frontend

# Install dependencies only when the environment is missing
_ensure-deps:
    @if [ ! -d backend/.venv ]; then echo "Backend .venv missing; running uv sync"; (cd backend && uv sync); fi
    @if [ ! -d frontend/node_modules ]; then echo "Frontend node_modules missing; running bun install"; (cd frontend && bun install); fi

# Start PostgreSQL and Qdrant containers
up:
    docker compose up -d --wait postgres qdrant

# Stop PostgreSQL and Qdrant containers
down:
    docker compose down

# Apply database migrations
migrate: up
    cd backend && uv run alembic upgrade head

# Run the FastAPI backend on port 8000
backend: _ensure-deps migrate
    cd backend && uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Run the Next.js frontend on port 3001
frontend: _ensure-deps
    cd frontend && bun run dev -- --port 3001

# Start containers, backend, and frontend together (Ctrl-C stops them)
dev: _ensure-deps migrate
    #!/usr/bin/env bash
    set -euo pipefail

    pids=()
    cleanup() {
        trap - EXIT INT TERM
        if ((${#pids[@]})); then
            kill "${pids[@]}" 2>/dev/null || true
            wait "${pids[@]}" 2>/dev/null || true
        fi
    }
    trap cleanup EXIT INT TERM

    echo "Starting backend at http://localhost:8000"
    (cd backend && uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000) &
    pids+=($!)

    echo "Starting frontend at http://localhost:3001"
    (cd frontend && bun run dev -- --port 3001) &
    pids+=($!)

    wait -n "${pids[@]}"

# Check backend code for disallowed comments
lint-comments:
    cd backend && uv run python scripts/check_no_comments.py

# Run backend tests in a test-only environment
test:
    cd backend && uv run --locked --no-default-groups --group test pytest
