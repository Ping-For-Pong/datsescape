"""Режимы бота для достижений финала (решение в issue #16).

normal — обычная игра.
ring   — раунд 1 «Бег по кругу»: одна мышь бегает по внешнему кольцу, остальные играют обычно.
balls  — раунд 3: мыши без монет подставляются под шары, если шар рядом.
lucky  — раунд 2 «Счастливчик» (77 место): ЗАГОТОВКА, пока ведёт себя как normal.

Режим берётся из файла mode.txt в корне репозитория (перечитывается каждый ход,
переключать можно без перезапуска) или из переменной DATS_MODE.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path

from .pathfinding import bfs_all, path_from_tree
from .world import Cell, Mouse, World

log = logging.getLogger(__name__)

MODES = {"normal", "ring", "balls", "lucky"}
MODE_FILE = Path(__file__).resolve().parent.parent / "mode.txt"

# Параметры бегуна — подобрать на тренировках.
RING_RADIUS_FACTOR = float(os.environ.get("DATS_RING_FACTOR", "0.9"))  # кольцо ≈ 90% от радиуса карты
RING_RADIUS_PENALTY = 2.0  # штраф за отклонение от радиуса кольца (клеток дуги за клетку радиуса)
# Сколько ходов бегун бежит, прежде чем вернуться в обычную игру. Пока бегун на карте,
# поход не закончится и новый отряд не появится — это главная цена достижения.
RING_MAX_TURNS = int(os.environ.get("DATS_RING_MAX_TURNS", "300"))
BALL_HUNT_RADIUS = 10  # насколько далеко мышь без монет идёт к шару


def read_mode() -> str:
    mode = ""
    try:
        mode = MODE_FILE.read_text(encoding="utf-8").strip().lower()
    except OSError:
        pass
    mode = mode or os.environ.get("DATS_MODE", "normal").strip().lower()
    if mode not in MODES:
        log.warning("Неизвестный режим %r, использую normal", mode)
        return "normal"
    return mode


class RingRunner:
    """Одна мышь бежит по внешнему кольцу в одну сторону как можно дольше."""

    def __init__(self) -> None:
        self.round_id: str | None = None
        self.runner_id: str | None = None
        self.direction = 0  # +1 / -1: направление обхода, фиксируется на первом ходу бега
        self.start_turn: int | None = None

    def pick(self, world: World) -> Mouse | None:
        if world.round_id != self.round_id:
            self.round_id, self.runner_id, self.direction, self.start_turn = world.round_id, None, 0, None
        alive = {m.id: m for m in world.mice}
        if self.runner_id not in alive:
            # Бегун погиб или эвакуировался — забег прерван, выбираем нового.
            self.runner_id = min(alive) if alive else None
            self.direction = 0
        return alive.get(self.runner_id) if self.runner_id else None

    def still_running(self, world: World) -> bool:
        if self.start_turn is None:
            self.start_turn = world.turn
        return world.turn - self.start_turn < RING_MAX_TURNS

    def command(self, world: World, m: Mouse, passable) -> dict | None:
        center = world.guess_exit()
        if center is None:
            return None
        known_r = [_radius(c, center) for c in world.passable]
        ring_r = RING_RADIUS_FACTOR * max(known_r, default=0)
        tree = bfs_all(m.pos, passable, max_dist=m.speed)
        a0 = _angle(m.pos, center)

        best, best_score = None, -math.inf
        for c in tree:
            if c == m.pos:
                continue
            da = _wrap(_angle(c, center) - a0)
            for sign in ((self.direction,) if self.direction else (1, -1)):
                arc = sign * da * _radius(c, center)  # пройденная дуга
                score = arc - RING_RADIUS_PENALTY * abs(_radius(c, center) - ring_r)
                if score > best_score:
                    best, best_score, best_sign = c, score, sign
        if best is None:
            return None
        if not self.direction and best_score > 0:
            self.direction = best_sign
        path = path_from_tree(tree, best)[: m.speed]
        return {"id": m.id, "path": [list(c) for c in path]} if path else None


def ball_hunt(world: World, m: Mouse, passable_no_danger, danger: set[Cell]) -> dict | None:
    """Режим balls: мышь без монет идёт на клетку, через которую прокатится шар."""
    if m.coins > 0 or not danger:
        return None
    tree = bfs_all(m.pos, lambda c: passable_no_danger(c) or (c in danger and world.is_free(c)), max_dist=BALL_HUNT_RADIUS)
    targets = [c for c in tree if c in danger and c != m.pos]
    if not targets:
        return None
    target = min(targets, key=lambda c: len(path_from_tree(tree, c)))
    path = path_from_tree(tree, target)[: m.speed]
    return {"id": m.id, "path": [list(c) for c in path]} if path else None


def _radius(c: Cell, center: Cell) -> float:
    return math.hypot(c[0] - center[0], c[1] - center[1])


def _angle(c: Cell, center: Cell) -> float:
    return math.atan2(c[1] - center[1], c[0] - center[0])


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
