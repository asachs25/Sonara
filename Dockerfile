# One image for both the API (default command) and the training job
# (`make job_deploy` overrides the command).
FROM python:3.12-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    PATH="/app/.venv/bin:$PATH"

# Pinned: same uv as the one that wrote uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /uvx /bin/

WORKDIR /app

# Dependencies first, so that a code change doesn't reinstall them.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project

COPY README.md ./
COPY src ./src
COPY models ./models
# The training job reads the train/val/test split of the conversations.
COPY data/conversation_splits.csv ./data/

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable

EXPOSE 8080

CMD ["uv", "run", "--no-sync", "uvicorn", "src.sonara.api.fast:app", "--host", "0.0.0.0", "--port", "8080"]
