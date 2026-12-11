"""Поиск путей по известной части карты."""
from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Callable, Iterable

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


def dijkstra_dist(
    start: Cell, passable: Passable, cost: Callable[[Cell], float], max_cost: float = 10_000
) -> tuple[dict[Cell, Cell | None], dict[Cell, float]]:
    """Как bfs_dist, но с ценой входа в клетку (для осторожных маршрутов раненых мышей)."""
    parent: dict[Cell, Cell | None] = {start: None}
    dist: dict[Cell, float] = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        d, c = heapq.heappop(heap)
        if d > dist[c] or d >= max_cost:
            continue
        for n in neighbors(c):
            if not passable(n):
                continue
            nd = d + cost(n)
            if nd < dist.get(n, float("inf")):
                dist[n] = nd
                parent[n] = c
                heapq.heappush(heap, (nd, n))
    return parent, dist


def multi_source_dijkstra(
    seeds: Iterable[tuple[float, Cell]],
    allowed: set[Cell],
    trodden: set[Cell],
    traps: set[Cell],
    fresh_cost: float = 1.5,
    trap_cost: float = 25.0,
    query_cells: set[Cell] | None = None,
    cutoff_margin: float = 40.0,
    soft_danger: set[Cell] | None = None,
    soft_cost: float = 28.0,
) -> tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]]:
    """Обратный многоисточниковый Дейкстра по всей известной карте.

    Для каждой достижимой клетки c из `allowed` считает минимальную стоимость добраться
    до одного из seed-узлов (выход или клетки границы с оценкой оставшегося пути).

    Если задан `query_cells`, поиск останавливается, как только все эти клетки (позиции
    мышей) и запас `cutoff_margin` вокруг них гарантированно рассчитаны.
    `soft_danger` (шары/временные коллизии) не разрывают граф глобально, а лишь добавляют
    стоимость ожидания `soft_cost`, чтобы мышь не разворачивалась в 50-клеточный обход
    из-за шара, который прокатится за 1 ход.
    """
    pot: dict[Cell, float] = {}
    nxt: dict[Cell, Cell | None] = {}
    src: dict[Cell, Cell] = {}
    heap: list[tuple[float, int, int]] = []
    for d0, c in seeds:
        if c in allowed and d0 < pot.get(c, float("inf")):
            pot[c] = d0
            nxt[c] = None
            src[c] = c
            heapq.heappush(heap, (d0, c[0], c[1]))

    heappop = heapq.heappop
    heappush = heapq.heappush
    pot_get = pot.get
    inf = float("inf")
    watch = (query_cells & allowed) if query_cells else set()
    remaining = len(watch)
    cutoff = inf
    soft = soft_danger or set()

    while heap:
        d, x, y = heappop(heap)
        if d > cutoff:
            break
        v = (x, y)
        if d > pot_get(v, inf):
            continue
        if remaining > 0 and v in watch:
            remaining -= 1
            if remaining == 0:
                cutoff = d + cutoff_margin
        # Стоимость входа в v (мышь делает шаг u -> v).
        if v in traps:
            step = trap_cost
        elif v in trodden:
            step = 1.0
        else:
            step = fresh_cost
        if v in soft:
            step += soft_cost
        nd = d + step
        sv = src[v]
        for u in ((x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)):
            if u in allowed and nd < pot_get(u, inf):
                pot[u] = nd
                nxt[u] = v
                src[u] = sv
                heappush(heap, (nd, u[0], u[1]))
    return pot, nxt, src
