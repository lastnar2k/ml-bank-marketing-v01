"""Сервис оценки отклика V01. Интерактивная документация доступна по /docs."""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

log = logging.getLogger("mlproject.api")
EXAMPLE = {
    "balance": 400, "day": 10, "campaign": 1, "pdays": -1, "previous": 0,
    "housing": "no", "loan": "no", "contact": "cellular", "month": "may", "poutcome": "unknown",
}


class Features(BaseModel):
    """Планируемый контакт и данные о прошлых кампаниях."""

    model_config = ConfigDict(
        extra="forbid", strict=True, json_schema_extra={"examples": [EXAMPLE]}
    )

    balance: int = Field(ge=-100000, le=1000000, description="Средний годовой остаток, евро")
    day: int = Field(ge=1, le=31)
    campaign: int = Field(ge=1, le=100, description="Номер попытки в текущей кампании")
    pdays: int = Field(ge=-1, le=3650, description="Давность предыдущего контакта или −1")
    previous: int = Field(ge=0, le=1000)
    housing: Literal["yes", "no"]
    loan: Literal["yes", "no"]
    contact: Literal["cellular", "telephone", "unknown"]
    month: Literal[
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"
    ]
    poutcome: Literal["unknown", "other", "failure", "success"]

    @model_validator(mode="after")
    def check_context(self) -> Self:
        last_day = {"feb": 29, "apr": 30, "jun": 30, "sep": 30, "nov": 30}
        if self.day > last_day.get(self.month, 31):
            raise ValueError("Такого дня в указанном месяце нет")
        if (self.previous == 0) != (self.pdays == -1):
            raise ValueError("Значение pdays = −1 допустимо только при отсутствии истории")
        if self.previous == 0 and self.poutcome != "unknown":
            raise ValueError("При отсутствии истории нужен исход unknown")
        return self


class Prediction(BaseModel):
    prediction: Literal[0, 1]
    probability: float = Field(ge=0, le=1, description="Оценка вероятности подписки")
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("MODEL_PATH", "models/model.joblib"))
    meta_path = path.with_name("model_meta.json")
    app.state.model, app.state.meta = None, {}
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text("utf-8"))
        if set(meta["input_columns"]) != set(Features.model_fields):
            raise ValueError("Признаки модели расходятся со схемой запроса")
        if not (0 <= meta["decision_threshold"] <= 1 and meta["model_version"]):
            raise ValueError("Неверные метаданные модели")
        app.state.model, app.state.meta = joblib.load(path), meta
        log.info("Загружена модель %s", meta["model_version"])
    else:
        log.error("Нет файла модели или метаданных в %s", path.parent)
    yield


app = FastAPI(title="Отклик на предложение депозита", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response


@app.get("/health")
def health() -> dict:
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return {"status": "ok", "model_loaded": True, "model_version": app.state.meta["model_version"]}


@app.post("/predict", response_model=Prediction)
def predict(item: Features) -> Prediction:
    model = app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    start = time.perf_counter()
    meta = app.state.meta
    row = pd.DataFrame([item.model_dump()], columns=meta["input_columns"])
    probability = float(model.predict_proba(row)[0, 1])
    result = Prediction(
        prediction=int(probability >= meta["decision_threshold"]),
        probability=probability,
        model_version=meta["model_version"],
    )
    _log_prediction(item, result, (time.perf_counter() - start) * 1000)
    return result


def _log_prediction(item: Features, result: Prediction, latency_ms: float) -> None:
    """Запись признаков для учебного воспроизведения дрейфа включается явно."""
    path = os.environ.get("PREDICTION_LOG")
    if not path:
        return
    record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), **item.model_dump(),
              **result.model_dump(), "latency_ms": round(latency_ms, 2)}
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        log.exception("Не удалось записать журнал предсказаний")
