FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml uv.lock* ./
COPY scripts/ ./scripts/
COPY eval/ ./eval/
COPY models/ ./models/
COPY model.py ./
COPY evaluation.py ./
COPY run_scheduler.py ./
COPY api/ ./api/

# Bake production bundle + match data into image defaults (seeded on start if volumes empty)
COPY artifacts/ ./.image_artifacts/
COPY data/ ./.image_data/
RUN mkdir -p /app/artifacts /app/data \
    && cp -a /app/.image_artifacts/. /app/artifacts/ \
    && cp -a /app/.image_data/. /app/data/

RUN uv sync

ENV PYTHONUNBUFFERED=1
ENV PATH="/app/.venv/bin:$PATH"

# Persistent dirs (entrypoint seeds them when empty)
VOLUME ["/app/data", "/app/artifacts"]

ENTRYPOINT ["python", "scripts/docker_entrypoint.py"]
