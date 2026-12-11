"""Стратегия v1: исследование + сбор + синхронный поход (#17). Без боя.

Это базовая линия, которую мы улучшаем по issues. Правило: каждая новая идея —
отдельная функция/класс, чтобы её можно было включать/выключать флагом и
сравнивать по записанным раундам.
"""
from __future__ import annotations

import os

from .expedition import Expedition
from .modes import RingRunner, ball_hunt, read_mode
from .pathfinding import bfs_dist, path_from_tree
from .world import Cell, Mouse, World

ROUND_TURNS = int(os.environ.get("DATS_ROUND_TURNS", "900"))
HEAL_BELOW = 50
EXIT_MARGIN = 15  # запас ходов на дорогу к выходу
RETURN_DETOUR = 4  # на сколько шагов можно отклониться за добычей по дороге к выходу
UNKNOWN_DETOUR_FACTOR = 1.5  # путь по неизвестной части карты длиннее манхэттенского


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Strategy:
    def __init__(self) -> None:
        self.world = World()
        self.ring = RingRunner()
        self.expedition = Expedition()
        self.mode = "normal"
        self.last_paths: dict[str, list[Cell]] = {}

    def learn_from_moves(self, arena: dict) -> None:
        """Сервер сообщает, почему путь обрезан: запоминаем входы в спавн и стены."""
        w = self.world
        for mv in arena.get("moves") or []:
            reason = mv.get("reason")
            path = self.last_paths.get(str(mv.get("mouseId")))
            steps = int(mv.get("steps", 0) or 0)
            if not path or steps >= len(path) or reason not in ("spawn", "wall"):
                continue
            bad = path[steps]
            if reason == "spawn":
                w.blocked.add(bad)
            else:
                w.walls.add(bad)
                w.passable.discard(bad)

    def decide(self, arena: dict) -> list[dict]:
        w = self.world
        w.update(arena)
        self.learn_from_moves(arena)
        self.mode = read_mode()
        danger = w.ball_danger()
        claimed: set[Cell] = set()
        commands: list[dict] = []

        def safe(c: Cell) -> bool:
            return w.is_free(c) and c not in danger and not w.trap_active(c)

        # Расстояния до выхода (один BFS от выхода на всех мышей).
        exit_cell = w.guess_exit()
        exit_anchor = None
        exit_dist: dict[Cell, int] = {}
        if exit_cell is not None:
            exit_anchor = exit_cell if safe(exit_cell) else self._closest_known_cell(w, exit_cell)
            if exit_anchor is not None:
                _, exit_dist = bfs_dist(exit_anchor, safe)
        self._exit = (exit_cell, exit_anchor, exit_dist)
        eta = {m.id: self._exit_steps(m.pos) / max(1, m.speed) for m in w.mice}

        self.expedition.update(w, eta, ROUND_TURNS)
        runner = self.ring.pick(w) if self.mode == "ring" else None
        if self.expedition.recall_now and runner is None:
            return [{"id": m.id, "recall": True} for m in w.mice]

        for m in w.mice:
            cmd = None
            if runner is not None and m.id == runner.id and self.ring.still_running(w):
                cmd = self.ring.command(w, m, safe)
            elif self.mode == "balls":
                cmd = ball_hunt(w, m, safe, danger)
            cmd = cmd or self._decide_mouse(m, danger, claimed, eta[m.id])
            if cmd:
                commands.append(cmd)
        self.last_paths = {c["id"]: [tuple(p) for p in c["path"]] for c in commands if c.get("path")}
        return commands

    def _decide_mouse(self, m: Mouse, danger: set[Cell], claimed: set[Cell], eta: float) -> dict | None:
        w = self.world

        if m.hp <= HEAL_BELOW and m.cheese > 0:
            return {"id": m.id, "heal": 1}

        def passable(c: Cell) -> bool:
            return w.is_free(c) and c not in danger and not w.trap_active(c)

        tree, dist = bfs_dist(m.pos, passable)
        turns_left = ROUND_TURNS - w.turn
        exit_cell, exit_anchor, exit_dist = self._exit

        loot: list[Cell] = []
        if m.coins < m.coin_capacity:
            loot += w.coins.keys()
        if m.cheese < m.cheese_capacity:
            loot += w.cheese.keys()
        loot += w.items.keys()
        loot = [c for c in loot if c in dist and c not in claimed]

        # 1. Возврат: фаза возврата похода, полный карман или конец раунда.
        going_home = (
            self.expedition.returning
            or m.coins >= m.coin_capacity
            or (m.coins > 0 and turns_left < eta + EXIT_MARGIN)
        )
        if going_home and exit_anchor is not None:
            # По дороге берём добычу, если крюк небольшой и время есть.
            home = exit_dist.get(m.pos, 10**6)
            if m.coins < m.coin_capacity and turns_left > eta + EXIT_MARGIN:
                on_way = [c for c in loot if dist[c] + exit_dist.get(c, 10**6) <= home + RETURN_DETOUR]
                if on_way:
                    return self._go(m, tree, min(on_way, key=dist.__getitem__), claimed)
            target = exit_cell if exit_cell in tree else exit_anchor
            if target in tree:
                return self._go(m, tree, target, claimed)

        # 2. Ближайшая добыча, на которую ещё никто не претендует.
        if loot:
            return self._go(m, tree, min(loot, key=dist.__getitem__), claimed)

        # 3. Исследование: ближайшая граница известной карты.
        frontier = [c for c in w.frontier() if c in dist and c not in claimed]
        if frontier:
            return self._go(m, tree, min(frontier, key=dist.__getitem__), claimed, claim_radius=3)
        return None

    # --- помощники ---
    def _exit_steps(self, pos: Cell) -> float:
        exit_cell, anchor, exit_dist = self._exit
        if exit_cell is None:
            return 0.0
        if pos in exit_dist:
            return exit_dist[pos] + (manhattan(anchor, exit_cell) if anchor else 0)
        return manhattan(pos, exit_cell) * UNKNOWN_DETOUR_FACTOR

    @staticmethod
    def _closest_known_cell(w: World, goal: Cell) -> Cell | None:
        return min(w.passable, key=lambda c: manhattan(c, goal), default=None)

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
