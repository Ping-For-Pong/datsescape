"""HTTP-клиент игрового API с ограничением частоты запросов (3 rps на токен)."""
from __future__ import annotations

import collections
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import requests

log = logging.getLogger(__name__)


class RateLimiter:
    """Скользящее окно: не больше `rps` запросов за последнюю секунду."""

    def __init__(self, rps: float) -> None:
        self.max_calls = max(1, int(rps))
        # 1.05 с — небольшой запас к окну сервера
        self.window = 1.05 if rps >= 1 else 1.0 / rps
        self.calls: collections.deque[float] = collections.deque()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        with self.lock:
            while True:
                now = time.monotonic()
                while self.calls and now - self.calls[0] >= self.window:
                    self.calls.popleft()
                if len(self.calls) < self.max_calls:
                    self.calls.append(now)
                    return
                time.sleep(self.window - (now - self.calls[0]) + 0.005)


class ApiError(RuntimeError):
    def __init__(self, status: int, body: Any) -> None:
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body


class GameApi:
    def __init__(self, base_url: str, token: str, rps: float = 3, record_dir: Path | None = None,
                 proxy: str | None = None) -> None:
        self.base_url = base_url
        self.session = requests.Session()  # keep-alive: не тратим время на новое соединение
        # Не ходим через системный прокси (VPN-клиенты вроде FlClash): игровой сервер нужен напрямую.
        self.session.trust_env = False
        if proxy:  # явный прокси, например локальный порт FlClash: http://127.0.0.1:7890
            self.session.proxies = {"http": proxy, "https": proxy}
        self.session.headers.update({"X-Auth-Token": token, "Content-Type": "application/json"})
        self.limiter = RateLimiter(rps)
        self.record_dir = record_dir
        self._record_file = None
        self._record_round: str | None = None

    # --- низкоуровневое ---
    def _request(self, method: str, path: str, body: Any = None, timeout: float = 3.0) -> Any:
        self.limiter.acquire()
        t0 = time.monotonic()
        payload = json.dumps(body) if body is not None else None
        resp = self.session.request(method, self.base_url + path, data=payload, timeout=timeout)
        dt = (time.monotonic() - t0) * 1000
        log.debug("%s %s -> %s (%.0f ms)", method, path, resp.status_code, dt)
        try:
            data = resp.json()
        except ValueError:
            data = resp.text
        if resp.status_code >= 400:
            raise ApiError(resp.status_code, data)
        return data

    # --- игровые методы ---
    def arena(self) -> dict:
        data = self._request("GET", "/api/arena")
        self._record("arena", data)
        return data

    def move(self, round_id: str, turn_no: int, mice: list[dict], recall: bool = False) -> dict:
        body: dict = {"roundId": round_id, "turnNo": turn_no, "mice": mice}
        if recall:
            body["recall"] = True
        self._record("move", body)
        return self._request("POST", "/api/move", body)

    def logs(self) -> list[dict]:
        data = self._request("GET", "/api/logs")
        self._record("logs", data)
        return data

    def rounds(self) -> dict:
        return self._request("GET", "/api/rounds")

    # --- запись реплеев (для визуализатора и анализа) ---
    def _record(self, kind: str, data: Any) -> None:
        if not self.record_dir:
            return
        if kind == "arena" and isinstance(data, dict):
            rid = str(data.get("roundId", "unknown"))
            if rid != self._record_round:
                if self._record_file:
                    self._record_file.close()
                self.record_dir.mkdir(parents=True, exist_ok=True)
                safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in rid)
                self._record_file = open(self.record_dir / f"{safe}.jsonl", "a", encoding="utf-8")
                self._record_round = rid
        if self._record_file:
            self._record_file.write(json.dumps({"t": time.time(), "kind": kind, "data": data}, ensure_ascii=False) + "\n")
            self._record_file.flush()
