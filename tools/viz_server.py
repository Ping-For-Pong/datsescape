"""Локальный сервер визуализатора: python -m tools.viz_server [порт]  →  http://127.0.0.1:8765

Отдаёт viz/index.html и записи раундов из records/. К игровому серверу не обращается.
  /api/rounds                 — список записей (новые первыми)
  /api/chunk?round=R&from=N   — байты записи начиная с N (для живого обновления)
  /api/center?round=R         — центр карты так, как его видит бот
"""
from __future__ import annotations

import json
import logging
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
RECORDS = ROOT / "records"
VIZ = ROOT / "viz"
MAX_CHUNK = 8 * 1024 * 1024


def list_rounds(records: Path = RECORDS) -> list[dict]:
    files = sorted(records.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [{"round": p.stem, "size": p.stat().st_size, "mtime": p.stat().st_mtime} for p in files]


def record_path(round_id: str, records: Path = RECORDS) -> Path | None:
    if not round_id or "/" in round_id or "\\" in round_id or ".." in round_id:
        return None
    p = records / f"{round_id}.jsonl"
    return p if p.is_file() else None


def read_chunk(path: Path, start: int) -> tuple[bytes, int]:
    """Целые строки начиная с байта start; возвращает (данные, следующая позиция)."""
    with open(path, "rb") as f:
        f.seek(max(0, start))
        data = f.read(MAX_CHUNK)
    cut = data.rfind(b"\n") + 1  # незаконченную строку (бот ещё пишет) оставляем на потом
    return data[:cut], max(0, start) + cut


def bot_center(path: Path) -> list[float] | None:
    from bot.expedition import Expedition
    from bot.world import World

    logging.getLogger("bot.expedition").setLevel(logging.WARNING)
    w, e = World(), Expedition()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "arena":
                w.update(r["data"])
                e.update(w, {}, 900)
                w.guess_exit()
    c = w.guess_exit()
    r = w._circle[2] if w._circle else None
    return [c[0], c[1], r] if c else None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # тихо
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj) -> None:
        self._send(200, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/", "/index.html"):
            self._send(200, (VIZ / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif u.path == "/api/rounds":
            self._json(list_rounds())
        elif u.path == "/api/chunk":
            p = record_path(q.get("round", ""))
            if p is None:
                return self._send(404, b"no such round", "text/plain")
            data, nxt = read_chunk(p, int(q.get("from", "0") or 0))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("X-Next", str(nxt))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif u.path == "/api/center":
            p = record_path(q.get("round", ""))
            self._json(bot_center(p) if p else None)
        else:
            self._send(404, b"not found", "text/plain")


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Визуализатор: http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
