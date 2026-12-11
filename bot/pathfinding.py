"""Поиск путей по известной части карты."""
from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Callable

from .world import Cell, neighbors

Passable = Callable[[Cell], bool]


def bfs_all(start: Cell, passable: Passable, max_dist: int = 10_000) -> dict[Cell, Cell | None]:
    """Дерево кратчайших путей от start: клетка -> предыдущая клетка."""
    parent: dict[Cell, Cell | None] = {start: None}
    dist = {start: 0}
    q = deque([start])
    while q:
        c = q.popleft()
        if dist[c] >= max_dist:
            continue
        for n in neighbors(c):
            if n not in parent and passable(n):
                parent[n] = c
                dist[n] = dist[c] + 1
                q.append(n)
    return parent


def path_from_tree(parent: dict[Cell, Cell | None], goal: Cell) -> list[Cell]:
    """Путь БЕЗ стартовой клетки (формат поля path в /api/move)."""
    if goal not in parent:
        return []
    out = []
    c: Cell | None = goal
    while c is not None and parent[c] is not None:
        out.append(c)
        c = parent[c]
    out.reverse()
    return out


def astar(start: Cell, goal: Cell, passable: Passable, cost: Callable[[Cell], float] | None = None) -> list[Cell]:
    """A* с опциональной стоимостью клетки (штраф за опасные клетки)."""
    if start == goal:
        return []
    cost = cost or (lambda c: 1.0)
    h = lambda c: abs(c[0] - goal[0]) + abs(c[1] - goal[1])
    openq = [(h(start), 0.0, start)]
    g = {start: 0.0}
    parent: dict[Cell, Cell | None] = {start: None}
    while openq:
        _, gc, c = heapq.heappop(openq)
        if c == goal:
            return path_from_tree(parent, goal)
        if gc > g[c]:
            continue
        for n in neighbors(c):
            if not passable(n):
                continue
            ng = gc + cost(n)
            if ng < g.get(n, float("inf")):
                g[n] = ng
                parent[n] = c
                heapq.heappush(openq, (ng + h(n), ng, n))
    return []


def is_valid_path(start: Cell, path: list[Cell], limit: int) -> bool:
    """Проверка, которую делает сервер: без диагоналей/разрывов и не длиннее limit."""
    if len(path) > limit:
        return False
    prev = start
    for c in path:
        if abs(c[0] - prev[0]) + abs(c[1] - prev[1]) != 1:
            return False
        prev = c
    return True


def bfs_dist(start: Cell, passable: Passable, max_dist: int = 10_000) -> tuple[dict[Cell, Cell | None], dict[Cell, int]]:
    """То же, что bfs_all, но дополнительно возвращает расстояния в шагах."""
    parent: dict[Cell, Cell | None] = {start: None}
    dist = {start: 0}
    q = deque([start])
    while q:
        c = q.popleft()
        if dist[c] >= max_dist:
            continue
        for n in neighbors(c):
            if n not in parent and passable(n):
                parent[n] = c
                dist[n] = dist[c] + 1
                q.append(n)
    return parent, dist
