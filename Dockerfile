# Food-101 web app + API: one small CPU container, ready for Google Cloud Run.
#
# Build (needs a model exported to models/serving with `python -m food101.export`):
#   docker build -t food101 .
#   docker run -p 8080:8080 food101        # then open http://localhost:8080

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MPLCONFIGDIR=/tmp/matplotlib \
    GRADIO_TEMP_DIR=/tmp/gradio \
    GRADIO_ANALYTICS_ENABLED=False \
    MODEL_DIR=/app/models/serving \
    PRELOAD_MODEL=1 \
    PORT=8080

WORKDIR /app

# 1. Dependencies first: this layer is cached and only rebuilds when requirements change.
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# 2. Our code.
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .
COPY app ./app

# 3. The model (see .dockerignore: only the files the app needs).
COPY models/serving ./models/serving

# Don't run as root inside the container.
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8080
# Cloud Run sets $PORT. One worker: the model is loaded once per container.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
