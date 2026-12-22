"""Измерение задержки локального API при одном постоянном HTTP-соединении."""

import argparse
import json
import platform
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from mlproject.api import EXAMPLE


def measure(port: int, warmup: int, count: int) -> dict:
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    payload = json.dumps(EXAMPLE).encode()
    timings = []
    first = None
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        health = json.loads(response.read())
        if response.status != 200 or not health.get("model_loaded"):
            raise RuntimeError(health)
        for i in range(warmup + count):
            start = perf_counter_ns()
            conn.request("POST", "/predict", payload, {"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
            duration = (perf_counter_ns() - start) / 1e6
            answer = json.loads(raw)
            if response.status != 200 or answer["model_version"] != health["model_version"]:
                raise RuntimeError(answer)
            if first is None:
                first = answer
            if first != answer:
                raise RuntimeError("Ответ изменился при повторе запроса")
            if i >= warmup:
                timings.append(duration)
    finally:
        conn.close()
    return {
        "os": platform.system(), "arch": platform.machine(), "python": platform.python_version(),
        "transport": "HTTP/1.1 localhost, sequential, keep-alive",
        "warmup": warmup, "requests": count, "request": EXAMPLE, "response": first,
        **{f"p{p}_ms": round(float(np.percentile(timings, p)), 3) for p in (50, 95, 99)},
        "samples_ms": [round(x, 6) for x in timings],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("reports/latency.json"))
    args = parser.parse_args()
    if args.warmup < 0 or args.count < 1:
        parser.error("Нужно хотя бы одно измерение и неотрицательное число прогревов")
    report = measure(args.port, args.warmup, args.count)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in report.items() if k != "samples_ms"})


if __name__ == "__main__":
    main()
