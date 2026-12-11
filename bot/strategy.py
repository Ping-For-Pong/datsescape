"""Стратегия v0: исследование + сбор + эвакуация. Без боя.

Это базовая линия, которую мы улучшаем по issues. Правило: каждая новая идея —
отдельная функция/класс, чтобы её можно было включать/выключать флагом и
сравнивать по записанным раундам.
"""
from __future__ import annotations

import os

from .modes import RingRunner, ball_hunt, read_mode
from .pathfinding import bfs_all, path_from_tree
from .world import Cell, Mouse, World

ROUND_TURNS = int(os.environ.get("DATS_ROUND_TURNS", "900"))
HEAL_BELOW = 50
EXIT_MARGIN = 15  # запас ходов на дорогу к выходу


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Strategy:
    def __init__(self) -> None:
        self.world = World()
        self.ring = RingRunner()
        self.mode = "normal"

    def decide(self, arena: dict) -> list[dict]:
        w = self.world
        w.update(arena)
        self.mode = read_mode()
        danger = w.ball_danger()
        claimed: set[Cell] = set()
        commands: list[dict] = []

        def safe(c: Cell) -> bool:
            return w.is_free(c) and c not in danger and not w.trap_active(c)

        runner = self.ring.pick(w) if self.mode == "ring" else None
        for m in w.mice:
            cmd = None
            if runner is not None and m.id == runner.id:
                cmd = self.ring.command(w, m, safe)
            elif self.mode == "balls":
                cmd = ball_hunt(w, m, safe, danger)
            cmd = cmd or self._decide_mouse(m, danger, claimed)
            if cmd:
                commands.append(cmd)
        return commands

    def _decide_mouse(self, m: Mouse, danger: set[Cell], claimed: set[Cell]) -> dict | None:
        w = self.world

        if m.hp <= HEAL_BELOW and m.cheese > 0:
            return {"id": m.id, "heal": 1}

        def passable(c: Cell) -> bool:
            return w.is_free(c) and c not in danger and not w.trap_active(c)

        tree = bfs_all(m.pos, passable)
        turns_left = ROUND_TURNS - w.turn
        exit_cell = w.guess_exit()

        # 1. Эвакуация: карманы полны или раунд заканчивается.
        if exit_cell and m.coins > 0:
            steps_to_exit = manhattan(m.pos, exit_cell) / max(1, m.speed)
            if m.coins >= m.coin_capacity or turns_left < steps_to_exit + EXIT_MARGIN:
                target = exit_cell if exit_cell in tree else self._closest_known(tree, exit_cell)
                if target:
                    return self._go(m, tree, target, claimed)

        # 2. Ближайшая добыча, на которую ещё никто не претендует.
        loot: list[Cell] = []
        if m.coins < m.coin_capacity:
            loot += w.coins.keys()
        if m.cheese < m.cheese_capacity:
            loot += w.cheese.keys()
        loot += w.items.keys()
        target = self._nearest(tree, [c for c in loot if c not in claimed])
        if target:
            return self._go(m, tree, target, claimed)

        # 3. Исследование: ближайшая граница известной карты.
        target = self._nearest(tree, [c for c in w.frontier() if c not in claimed])
        if target:
            return self._go(m, tree, target, claimed, claim_radius=3)
        return None

    # --- помощники ---
    @staticmethod
    def _nearest(tree: dict[Cell, Cell | None], cells: list[Cell]) -> Cell | None:
        reachable = [c for c in cells if c in tree]
        if not reachable:
            return None
        # Длина пути по дереву BFS; для скорости считаем по дереву лениво.
        def depth(c: Cell) -> int:
            d = 0
            while tree[c] is not None:
                c = tree[c]  # type: ignore[assignment]
                d += 1
            return d
        return min(reachable, key=depth)

    @staticmethod
    def _closest_known(tree: dict[Cell, Cell | None], goal: Cell) -> Cell | None:
        return min(tree, key=lambda c: manhattan(c, goal), default=None)

    def _go(self, m: Mouse, tree: dict, target: Cell, claimed: set[Cell], claim_radius: int = 0) -> dict | None:
        path = path_from_tree(tree, target)[: m.speed]
        if not path:
            return None
        tx, ty = target
        for dx in range(-claim_radius, claim_radius + 1):
            for dy in range(-claim_radius, claim_radius + 1):
                claimed.add((tx + dx, ty + dy))
        claimed.add(path[-1])
        return {"id": m.id, "path": [list(c) for c in path]}
