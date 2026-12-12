"""Offline-сравнение профилей на записанных реплеях (open-loop) + синтетических сценариях.

ВАЖНО (ограничение): арены в records/*.jsonl — результат игры исходного бота.
Каждый профиль получает ОДИН И ТОТ ЖЕ поток арен, поэтому сравнение честное
по входу, но это не замкнутый симулятор сервера: позиции мышей на следующем
ходе не зависят от наших команд. Метрики ниже — прокси качества решений
(куда шли, что целили, сколько стояли), а не итоговый счёт раунда.
Счёт/эвакуации из moves[] в записи одинаковы для всех профилей и потому
в сравнение не входят (приводятся только как sanity-check разбора).

Запуск:  python -m tools.profile_bench [--max-turns N] [--profiles a,b] [--record файл]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from bot.pathfinding import is_valid_path
from bot.profiles import PROFILES
from bot.strategy import Strategy

ROOT = Path(__file__).resolve().parent.parent


def load_arenas(record: Path, max_turns: int | None) -> list[dict]:
    arenas = []
    with open(record, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("kind") == "arena" and isinstance(row.get("data"), dict):
                arenas.append(row["data"])
                if max_turns and len(arenas) >= max_turns:
                    break
    return arenas


def bench_profile(name: str, arenas: list[dict]) -> dict:
    st = Strategy(name)
    m = {
        "turns": 0, "errors": 0, "invalid_paths": 0,
        "path_steps": 0, "path_cmds": 0, "heal_cmds": 0, "facing_cmds": 0, "dash_cmds": 0,
        "idle_mouse_turns": 0, "mouse_turns": 0,
        "loot_ends": 0, "exit_progress_turns": 0, "recall_turns": 0,
        "distinct_targets_sum": 0, "first_return_turn": None,
        "passable_final": 0, "coins_carried_end_avg": 0.0,
    }
    for arena in arenas:
        try:
            cmds = st.decide(arena)
        except Exception:
            m["errors"] += 1
            continue
        m["turns"] += 1
        w = st.world
        exit_cell = w.guess_exit()
        by_id = {c["id"]: c for c in cmds}
        if st.want_recall:
            m["recall_turns"] += 1
        if st.expedition.returning and m["first_return_turn"] is None:
            m["first_return_turn"] = w.turn
        targets = {v[0] for v in st.targets.values()}
        m["distinct_targets_sum"] += len(targets)
        for mouse in w.mice:
            m["mouse_turns"] += 1
            cmd = by_id.get(mouse.id)
            if cmd is None:
                m["idle_mouse_turns"] += 1
                continue
            if "heal" in cmd:
                m["heal_cmds"] += 1
                continue
            if "facing" in cmd:
                m["facing_cmds"] += 1
                continue
            path = [tuple(p) for p in cmd.get("path") or []]
            if not path:
                m["idle_mouse_turns"] += 1
                continue
            if not is_valid_path(mouse.pos, path, max(mouse.speed, len(path)) if "target" in cmd else mouse.speed):
                m["invalid_paths"] += 1
            if "target" in cmd:
                m["dash_cmds"] += 1
            else:
                m["path_cmds"] += 1
                m["path_steps"] += len(path)
            end = path[-1]
            if end in w.coins or end in w.items or end in w.cheese:
                m["loot_ends"] += 1
            if exit_cell is not None:
                d0 = abs(mouse.pos[0] - exit_cell[0]) + abs(mouse.pos[1] - exit_cell[1])
                d1 = abs(end[0] - exit_cell[0]) + abs(end[1] - exit_cell[1])
                if d1 < d0:
                    m["exit_progress_turns"] += 1
    m["passable_final"] = len(st.world.passable)
    if w.mice:
        m["coins_carried_end_avg"] = sum(mm.coins for mm in w.mice) / len(w.mice)
    m["stats_recorded"] = dict(st.stats)
    return m


def fmt_row(name: str, m: dict) -> str:
    turns = max(1, m["turns"])
    return (
        f"| {name} | {m['turns']} | {m['path_steps']} | {m['path_cmds']} | {m['dash_cmds']} | "
        f"{m['heal_cmds']} | {m['facing_cmds']} | {m['idle_mouse_turns']} | "
        f"{m['loot_ends']} | {m['exit_progress_turns']} | {m['first_return_turn']} | "
        f"{m['recall_turns']} | {m['distinct_targets_sum'] / turns:.2f} | {m['invalid_paths']} | {m['errors']} |"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", type=Path, default=None)
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--profiles", default=",".join(PROFILES))
    ap.add_argument("--out", type=Path, default=None, help="также записать таблицу в файл (utf-8)")
    args = ap.parse_args()
    lines: list[str] = []

    def emit(s: str) -> None:
        print(s)
        lines.append(s)

    logging.disable(logging.WARNING)
    records = [args.record] if args.record else sorted((ROOT / "records").glob("*.jsonl"))
    names = [p.strip() for p in args.profiles.split(",") if p.strip() in PROFILES]
    header = (
        "| профиль | ходов | шагов path | path-команд | рывков | heal | facing | без команды | "
        "целей в лут | ходов к выходу | первый return | recall-ходов | distinct targets/ход | битых путей | ошибок |"
    )
    emit(header)
    emit("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    totals: dict[str, dict] = {}
    for record in records:
        arenas = load_arenas(record, args.max_turns)
        emit(f"<!-- record {record.name}: арен {len(arenas)} -->")
        for name in names:
            t0 = time.monotonic()
            m = bench_profile(name, arenas)
            dt = time.monotonic() - t0
            comment = f"<!-- {record.stem} {dt:.1f}s stats={m['stats_recorded']} passable={m['passable_final']} -->"
            emit(fmt_row(name, m) + "  " + comment)
            tot = totals.setdefault(name, {k: (0 if isinstance(v, int) else v) for k, v in m.items() if k != "stats_recorded"})
            for k, v in m.items():
                if k == "stats_recorded" or k == "first_return_turn":
                    continue
                tot[k] = tot.get(k, 0) + v
    emit("\nИТОГО по всем записям:")
    emit(header)
    emit("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in names:
        emit(fmt_row(name, totals[name]))
    if args.out:
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
