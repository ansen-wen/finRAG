FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

ARG PREFETCH_EMBED=0
RUN mkdir -p /opt/fastembed_cache && \
    if [ "$PREFETCH_EMBED" = "1" ]; then \
        python -c "from fastembed import TextEmbedding; list(TextEmbedding('BAAI/bge-small-en-v1.5').embed(['warmup']))"; \
    fi

RUN useradd --create-home --shell /bin/bash finrag

COPY src ./src
COPY scripts ./scripts
COPY sql ./sql
COPY manifests ./manifests
COPY pyproject.toml README.md ./

RUN chown -R finrag:finrag /app /opt/fastembed_cache

USER finrag

CMD ["python", "scripts/check_setup.py"]
