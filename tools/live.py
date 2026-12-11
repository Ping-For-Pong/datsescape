"""Сводка по текущему раунду из records/: python -m tools.live [секунд_между_сводками]

Печатает одну строку раз в N секунд (или один раз, если N не задан): ход, живые мыши,
HP, груз, расстояние до центра, застрявшие мыши, гибели и их причины, сданные монеты.
Читает только записанный файл — к серверу не обращается.
"""
from __future__ import annotations

import collections
import json
import logging
import math
import sys
import time
from pathlib import Path

from bot.world import World

RECORDS = Path("records")


def summarize(path: Path) -> str:
    arenas = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "arena":
                arenas.append(r["data"])
    if not arenas:
        return "нет данных"
    known: set[tuple[int, int]] = set()
    deaths: collections.Counter[str] = collections.Counter()
    delivered = lost = evac = 0
    prev: dict[str, dict] = {}
    history: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for a in arenas:
        for k in ("cells", "walls"):
            for c in a.get(k) or []:
                known.add((c[0], c[1]))
        cur = {m["id"]: m for m in a.get("mice") or []}
        mv = {m.get("mouseId"): m for m in a.get("moves") or []}
        balls = {e.get("mouseId") for e in a.get("trapEvents") or [] if e.get("type") == "ball"}
        for mid, m in prev.items():
            if mid in cur:
                continue
            x = mv.get(mid, {})
            coins = (m.get("pocket") or {}).get("coins", 0)
            if x.get("reason") == "recalled":
                deaths["отзыв"] += 1
            elif x.get("alive") is False or x.get("reason") == "dead" or (not x and m.get("hp", 100) <= 10):
                cause = "шар" if mid in balls else {"trap": "люк", "spawn": "спавн", "collision": "спавн/столкн."}.get(
                    x.get("reason"), "удар/др.")
                deaths[cause] += 1
                lost += coins
            else:
                evac += 1
                delivered += coins
        for mid, m in cur.items():
            history[mid].append(tuple(m["position"]))
        prev = cur
    a = arenas[-1]
    center = _bot_center(arenas) or _rough_center(known)
    mice = a.get("mice") or []
    parts = []
    for m in mice:
        d = f"{math.dist(m['position'], center):.0f}" if center else "?"
        stuck = len(set(history[m["id"]][-8:])) <= 2 and len(history[m["id"]]) >= 8
        pocket = m.get("pocket") or {}
        parts.append(f"{int(m['hp'])}hp/{pocket.get('coins', 0)}м/{d}{'/ЗАСТРЯЛА' if stuck else ''}")
    return (f"ход {a.get('turnNo')} | мышей {len(mice)}: " + ", ".join(parts)
            + f" | сдано {delivered} монет ({evac} эвак.) | потеряно {lost} | гибели {dict(deaths)}"
            + (f" | центр≈({center[0]:.0f},{center[1]:.0f})" if center else ""))


def _bot_center(arenas: list[dict]) -> tuple[float, float] | None:
    """Центр так же, как его видит бот (круг по стене, запомненный; иначе по точкам спавна)."""
    from bot.expedition import Expedition
    w = World()
    e = Expedition()
    logging.getLogger("bot.expedition").setLevel(logging.WARNING)
    for a in arenas:
        w.update(a)
        e.update(w, {}, 900)
        w.guess_exit()
    return w.guess_exit()


def _rough_center(known: set[tuple[int, int]]) -> tuple[float, float] | None:
    """Если дуга не подгоняется (карта открыта с разных сторон), берём центр охвата."""
    if len(known) < 100:
        return None
    xs = [c[0] for c in known]
    ys = [c[1] for c in known]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def main() -> None:
    every = float(sys.argv[1]) if len(sys.argv) > 1 else 0
    while True:
        files = sorted(RECORDS.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        if files:
            print(f"[{time.strftime('%H:%M:%S')}] {files[-1].stem}: {summarize(files[-1])}", flush=True)
        if not every:
            return
        time.sleep(every)


if __name__ == "__main__":
    main()
