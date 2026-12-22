# syntax=docker/dockerfile:1
# Этап 5: образ сервиса. Сборка и запуск:
#   docker build -t mlproject:latest .
#   docker run --rm -p 8000:8000 mlproject:latest
#   curl http://127.0.0.1:8000/health

FROM python:3.14-slim

# LightGBM использует OpenMP: в slim-образе нет libgomp, без неё модель не загрузится
# (ошибка «libgomp.so.1: cannot open shared object file» при старте сервиса)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# uv из официального образа Astral: тот же lock-файл, что и у вас локально
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

# 1) Зависимости отдельным слоем: пересобираются, только когда меняется uv.lock.
#    Для регрессии достаточно основной группы зависимостей.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project

# 2) Код, конфиги и обученная модель
COPY src/ src/
COPY configs/ configs/
COPY models/ models/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/model.joblib

RUN useradd --create-home --uid 10001 app
USER app
HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"]

EXPOSE 8000
CMD ["uvicorn", "mlproject.api:app", "--host", "0.0.0.0", "--port", "8000"]
