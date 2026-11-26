FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so this layer is cached across code changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# Only what the server needs at runtime (see .dockerignore)
COPY app ./app
COPY models ./models

# Run as non-root; predictions.db lives in /app/data (mount a volume there to persist it)
ENV DB_PATH=/app/data/predictions.db
RUN useradd --create-home appuser && mkdir -p /app/data && chown -R appuser /app
USER appuser

EXPOSE 8003

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8003/api/metadata')" || exit 1

# GEMINI_API_KEY is supplied at runtime (never baked into the image)
CMD ["uvicorn", "--app-dir", "app", "server_llm:app", "--host", "0.0.0.0", "--port", "8003"]
