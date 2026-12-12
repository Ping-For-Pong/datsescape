"""Память о карте между ходами.

Сервер отдаёт только *текущий* обзор отряда, поэтому всё увиденное копим сами
и сбрасываем при смене roundId.

ВНИМАНИЕ: точная схема JSON ещё не сверена с реальным сервером (issue «Сверить
схему API»). Все обращения к полям — через get() с запасными вариантами.
"""
from __future__ import annotations

import os
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .geometry import boundary_circle, center_cell, fit_circle

Cell = tuple[int, int]

# TODO(issue: схема API): проверить, куда смотрит "up" — в сторону -Y или +Y.
DIRS: dict[str, Cell] = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
VEC_TO_DIR = {v: k for k, v in DIRS.items()}

# По реплею тестового раунда шар проходит ~6 клеток за ход (в документации 4). Плюс запас.
BALL_SPEED = int(os.environ.get("DATS_BALL_SPEED", "6"))
BALL_MARGIN = 2
GHOST_BALL_TTL = 60  # сколько ходов помнить шар, которого не видим
HATCH_TELEPORT_COOLDOWN = 6  # ловушка снова активна на ходу N + 6
# Запас от внешнего края круга: внутри r < R - 25 все коридоры ≥2 клеток шириной (0 исключений на 5 раундах).
INTERIOR_RIM_MARGIN = 25.0
BASE_MOUSE_SPEED = 8
BASE_DASH_RANGE = 11


def cell(v: Iterable[Any]) -> Cell:
    it = list(v)
    return int(it[0]), int(it[1])


def neighbors(c: Cell) -> list[Cell]:
    x, y = c
    return [(x + dx, y + dy) for dx, dy in DIRS.values()]


@dataclass
class Mouse:
    id: str
    pos: Cell
    facing: str
    speed: int
    hp: float
    coins: int
    cheese: int
    equipment: dict[str, Any]
    raw: dict[str, Any]

    @classmethod
    def parse(cls, d: dict[str, Any]) -> Mouse:
        pocket = d.get("pocket") or {}
        if isinstance(pocket, list):  # на случай формата [coins, cheese]
            pocket = {"coins": pocket[0] if pocket else 0, "cheese": pocket[1] if len(pocket) > 1 else 0}
        return cls(
            id=str(d.get("id")),
            pos=cell(d.get("position", (0, 0))),
            facing=str(d.get("facing", "up")),
            speed=int(d.get("speed", BASE_MOUSE_SPEED)),
            hp=float(d.get("hp", 100)),
            coins=int(pocket.get("coins", 0) or 0),
            cheese=int(pocket.get("cheese", 0) or 0),
            equipment=d.get("equipment") or {},
            raw=d,
        )

    @property
    def has_belt(self) -> bool:
        eq = self.equipment
        return bool(eq.get("belt")) if isinstance(eq, dict) else "belt" in eq

    @property
    def has_boots(self) -> bool:
        eq = self.equipment
        return bool(eq.get("boots")) if isinstance(eq, dict) else "boots" in eq

    @property
    def has_armor(self) -> bool:
        eq = self.equipment
        return bool(eq.get("armor")) if isinstance(eq, dict) else "armor" in eq

    @property
    def has_cap(self) -> bool:
        eq = self.equipment
        return bool(eq.get("cap")) if isinstance(eq, dict) else "cap" in eq

    @property
    def immunity_turns(self) -> int:
        return int(self.raw.get("immunityTurns", 0) or 0)

    @property
    def dash_cooldown(self) -> int:
        return int(self.raw.get("dashCooldown", 0) or 0)

    @property
    def coin_capacity(self) -> int:
        return 5 + (2 if self.has_belt else 0)

    @property
    def cheese_capacity(self) -> int:
        return 2 + (2 if self.has_belt else 0)


@dataclass
class World:
    round_id: str | None = None
    turn: int = 0
    passable: set[Cell] = field(default_factory=set)
    walls: set[Cell] = field(default_factory=set)
    coins: dict[Cell, int] = field(default_factory=dict)
    cheese: dict[Cell, int] = field(default_factory=dict)
    items: dict[Cell, str] = field(default_factory=dict)  # boots/belts/armors/caps/bags
    traps: dict[Cell, int] = field(default_factory=dict)  # клетка -> ход, когда снова активна
    balls: list[dict[str, Any]] = field(default_factory=list)
    _circle: tuple[float, float, float] | None = None
    _circle_turn: int = -100
    trodden: set[Cell] = field(default_factory=set)  # клетки, где кто-то прошёл без срабатывания ловушки
    ghost_balls: list[dict[str, Any]] = field(default_factory=list)  # шары вне обзора (просчитанные)
    blocked: set[Cell] = field(default_factory=set)  # входы в спавны (сервер обрезает путь с reason=spawn)
    map_size: tuple[int, int] | None = None
    exit: Cell | None = None
    exit_zone: set[Cell] = field(default_factory=set)  # клетки зоны эвакуации (5×5 в центре по size или из API)
    exit_zone_confirmed: bool = False  # True, если зона пришла явно из API или подтверждена эвакуацией
    non_exit_cells: set[Cell] = field(default_factory=set)  # клетки, где мышь осталась живой (точно не выход)
    mice: list[Mouse] = field(default_factory=list)
    enemies: list[dict[str, Any]] = field(default_factory=list)
    visited: set[Cell] = field(default_factory=set)
    spawn_points: list[Cell] = field(default_factory=list)  # центры отряда в начале каждого похода
    _frontier_cache: set[Cell] = field(default_factory=set)  # инкрементально обновляемая граница

    def _refresh_frontier(self, changed: Iterable[Cell]) -> None:
        passable = self.passable
        walls = self.walls
        fc = self._frontier_cache
        for x, y in changed:
            for c in ((x, y), (x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)):
                if c in passable:
                    cx, cy = c
                    if (
                        ((cx, cy - 1) not in passable and (cx, cy - 1) not in walls)
                        or ((cx, cy + 1) not in passable and (cx, cy + 1) not in walls)
                        or ((cx - 1, cy) not in passable and (cx - 1, cy) not in walls)
                        or ((cx + 1, cy) not in passable and (cx + 1, cy) not in walls)
                    ):
                        fc.add(c)
                    else:
                        fc.discard(c)
                else:
                    fc.discard(c)

    def _infer_geometry(self, changed: list[Cell]) -> None:
        """Логическая дорисовка очевидных стен и проходов (проверено на 5 раундах: 0 ошибок).

        Везде:
          - 4 стены вокруг -> стена (физически недостижимо);
          - 4 прохода вокруг -> проход (одиночный теневой пиксель внутри комнаты).
        Внутри лабиринта (r < R - 25, где все коридоры строго ≥2 клеток шириной):
          - щель 1 пиксель между двумя стенами (# ? #) или ≥3 стены вокруг -> стена;
          - вторая полоса коридора за проходом напротив стены (# . ?) -> проход
            (в trodden не добавляется — там может быть люк или монета).
        """
        if not changed:
            return
        passable = self.passable
        walls = self.walls
        cx = cy = 0
        r2_lim = -1.0
        if self.map_size is not None and min(self.map_size) >= 100:
            cx, cy = self.map_size[0] // 2, self.map_size[1] // 2
            rl = min(self.map_size) / 2.0 - INTERIOR_RIM_MARGIN
            if rl > 0:
                r2_lim = rl * rl

        q: deque[Cell] = deque()
        in_q: set[Cell] = set()

        def enqueue(pt: Cell) -> None:
            px, py = pt
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n1 = (px + dx, py + dy)
                if n1 not in passable and n1 not in walls and n1 not in in_q:
                    in_q.add(n1)
                    q.append(n1)
                if r2_lim > 0:
                    n2 = (px + 2 * dx, py + 2 * dy)
                    if n2 not in passable and n2 not in walls and n2 not in in_q:
                        in_q.add(n2)
                        q.append(n2)

        for pt in changed:
            enqueue(pt)

        while q:
            pt = q.popleft()
            in_q.discard(pt)
            if pt in passable or pt in walls:
                continue
            x, y = pt
            l_w = (x - 1, y) in walls
            r_w = (x + 1, y) in walls
            u_w = (x, y - 1) in walls
            d_w = (x, y + 1) in walls
            wn = l_w + r_w + u_w + d_w
            if wn == 4:
                walls.add(pt)
                changed.append(pt)
                enqueue(pt)
                continue

            l_p = (x - 1, y) in passable
            r_p = (x + 1, y) in passable
            u_p = (x, y - 1) in passable
            d_p = (x, y + 1) in passable
            if l_p and r_p and u_p and d_p:
                passable.add(pt)
                changed.append(pt)
                enqueue(pt)
                continue

            if r2_lim > 0 and (x - cx) * (x - cx) + (y - cy) * (y - cy) < r2_lim:
                if (l_w and r_w) or (u_w and d_w) or wn >= 3:
                    walls.add(pt)
                    changed.append(pt)
                    enqueue(pt)
                    continue
                if (
                    (l_p and (x - 2, y) in walls)
                    or (r_p and (x + 2, y) in walls)
                    or (u_p and (x, y - 2) in walls)
                    or (d_p and (x, y + 2) in walls)
                ):
                    passable.add(pt)
                    changed.append(pt)
                    enqueue(pt)

    def add_wall(self, w: Cell) -> None:
        if w in self.walls and w not in self.passable:
            return
        self.walls.add(w)
        self.passable.discard(w)
        changed = [w]
        self._infer_geometry(changed)
        self._refresh_frontier(changed)

    def add_passable(self, cells: Iterable[Cell]) -> None:
        """Пометить пройденные клетки проходимыми (сервер не открывает промежуточные клетки маршрута!)."""
        changed: list[Cell] = []
        for v in cells:
            if v not in self.passable or v in self.walls:
                self.passable.add(v)
                self.walls.discard(v)
                changed.append(v)
        if changed:
            self._infer_geometry(changed)
            self._refresh_frontier(changed)

    def update(self, arena: dict[str, Any]) -> None:
        rid = str(arena.get("roundId"))
        if rid != self.round_id:
            self.__init__()  # новая карта — забываем старую
            self.round_id = rid
        self.turn = int(arena.get("turnNo", 0))

        size = arena.get("size")
        if isinstance(size, (list, tuple)) and len(size) >= 2:
            mw, mh = int(size[0]), int(size[1])
            if mw > 0 and mh > 0:
                self.map_size = (mw, mh)
                if not self.exit_zone_confirmed and not self.exit_zone:
                    cx, cy = mw // 2, mh // 2
                    self.exit_zone = {
                        (cx + dx, cy + dy)
                        for dx in range(-2, 3)
                        for dy in range(-2, 3)
                    } - self.non_exit_cells

        changed: list[Cell] = []
        for c in arena.get("cells") or []:
            v = cell(c)
            if v not in self.passable or v in self.walls:
                self.passable.add(v)
                self.walls.discard(v)  # сервер видит клетку проходимой — выученная «стена» была ошибкой
                changed.append(v)
        for c in arena.get("walls") or []:
            w = cell(c)
            if w not in self.walls or w in self.passable:
                self.walls.add(w)
                self.passable.discard(w)
                changed.append(w)

        # Добычу видим только в текущем обзоре: удаляем исчезнувшее в видимых клетках.
        visible = {cell(c) for c in arena.get("cells") or []}
        for store in (self.coins, self.cheese, self.items):
            for c in [c for c in store if c in visible]:
                del store[c]
        for c in arena.get("coins") or []:
            self.coins[cell(c)] = int(c[2]) if len(c) > 2 else 1
        for c in arena.get("cheese") or []:
            self.cheese[cell(c)] = int(c[2]) if len(c) > 2 else 1
        for kind in ("boots", "belts", "armors", "caps", "bags"):
            for c in arena.get(kind) or []:
                pos = c.get("position") if isinstance(c, dict) else c
                self.items[cell(pos)] = kind

        for key in ("exitCells", "evacuationCells", "evacuationZone", "evacuation", "exits", "exitZone"):
            val = arena.get(key)
            if isinstance(val, list) and val:
                parsed: set[Cell] = set()
                if isinstance(val[0], (int, float)) and len(val) >= 2:
                    parsed.add(cell(val))
                else:
                    for item in val:
                        pos = item.get("position") if isinstance(item, dict) else item
                        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                            parsed.add(cell(pos))
                if parsed:
                    self.exit_zone = parsed
                    self.exit_zone_confirmed = True
                    self.exit = (
                        round(sum(c[0] for c in parsed) / len(parsed)),
                        round(sum(c[1] for c in parsed) / len(parsed)),
                    )
                    break

        for key in ("exit", "center", "exitPosition"):
            if arena.get(key):
                ec = cell(arena[key])
                self.exit = ec
                if not self.exit_zone_confirmed:
                    self.exit_zone = {ec}
                    self.exit_zone_confirmed = True

        self.mice = [Mouse.parse(m) for m in arena.get("mice") or []]
        for m in self.mice:
            if m.pos not in self.passable or m.pos in self.walls:
                self.passable.add(m.pos)
                self.walls.discard(m.pos)  # где стоит мышь — там не стена
                changed.append(m.pos)
            self.visited.add(m.pos)
            if not self.exit_zone_confirmed and m.pos in self.exit_zone:
                # Мышь стоит на клетке в начале хода — значит, в конце прошлого хода эта клетка её не эвакуировала.
                self.non_exit_cells.add(m.pos)
                self.exit_zone.discard(m.pos)
        if changed:
            self._infer_geometry(changed)
            self._refresh_frontier(changed)

        for ev in arena.get("trapEvents") or []:
            pos = ev.get("position") if isinstance(ev, dict) else None
            # Шар — подвижный, его клетку не запоминаем; люк/телепорт — стационарные.
            if pos is not None and ev.get("type") in ("hatch", "teleport"):
                self.mark_trap(cell(pos), self.turn - 1)
        self.balls = list(arena.get("traps") or [])
        self._update_ghost_balls(arena)
        self.enemies = list(arena.get("enemy") or [])
        # Следы врагов (последние 4 клетки) и позиции мышей: по ним только что прошли без люка.
        enemy_walked: list[Cell] = []
        for e in self.enemies:
            for c in e.get("walked") or []:
                ec = cell(c)
                self.trodden.add(ec)
                enemy_walked.append(ec)
            if e.get("position") is not None:
                ep = cell(e["position"])
                self.trodden.add(ep)
                enemy_walked.append(ep)
        if enemy_walked:
            self.add_passable(enemy_walked)
        for m in self.mice:
            self.trodden.add(m.pos)

    # --- запросы ---
    def is_free(self, c: Cell) -> bool:
        return c in self.passable and c not in self.walls and c not in self.blocked

    def mark_trap(self, c: Cell, fired_turn: int) -> None:
        """Ловушка сработала на ходу N: выключена до N+5, снова активна с N+6."""
        self.traps[c] = fired_turn + HATCH_TELEPORT_COOLDOWN

    def trap_active(self, c: Cell, ahead: int = 2) -> bool:
        """Люк опасен, если включится к моменту, когда мышь там окажется: команда этого хода
        исполняется на следующем, плюс запас в ход (на тесте мышь трижды наступила на один люк)."""
        return c in self.traps and self.traps[c] <= self.turn + ahead

    def is_trodden(self, c: Cell) -> bool:
        """Проверенная клетка: по ней прошли, и это не известный люк."""
        return c in self.trodden and c not in self.traps

    def frontier(self) -> set[Cell]:
        """Известные проходимые клетки, у которых есть неизвестный сосед (O(1) кэш)."""
        return set(self._frontier_cache)

    # --- шары ---
    def _roll(self, pos: Cell, d: Cell, steps: int, out: set[Cell] | None = None) -> tuple[Cell, Cell]:
        """Прокатить шар на steps клеток с отскоком от известных стен. Возвращает (позиция, направление)."""
        x, y = pos
        for _ in range(steps):
            nxt = (x + d[0], y + d[1])
            if nxt in self.walls:
                d = (-d[0], -d[1])
                nxt = (x + d[0], y + d[1])
                if nxt in self.walls:
                    break
            x, y = nxt
            if out is not None:
                out.add(nxt)
        return (x, y), d

    def _roll_hits_unknown(self, pos: Cell, d: Cell, steps: int) -> int | None:
        """Возвращает номер шага (1..steps), на котором шар встречает НЕИЗВЕСТНУЮ клетку
        (может оказаться стеной с отскоком). Известные стены не считаются — от них `_roll`
        уже отражает шар точно."""
        x, y = pos
        for k in range(1, steps + 1):
            nxt = (x + d[0], y + d[1])
            if nxt in self.walls:
                return None  # известная стена: _roll уже просчитал точный отскок
            if nxt not in self.passable:
                return k
            x, y = nxt
        return None

    def _update_ghost_balls(self, arena: dict[str, Any]) -> None:
        """Шар вне обзора не пропадает: он катится 6 клеток за ход от стены до стены (по реплеям).
        Запоминаем каждый увиденный шар и двигаем его сами, пока снова не увидим или не убедимся,
        что его там нет."""
        visible_cells = {cell(c) for c in arena.get("cells") or []}
        seen = []
        for b in self.balls:
            if isinstance(b, dict) and b.get("position") is not None and b.get("type", "ball") == "ball":
                d = DIRS.get(str(b.get("facing", "")))
                if d is not None:
                    bpos = cell(b["position"])
                    seen.append((bpos, d))
                    # По уточнению организаторов: на всём пути шара нет других ловушек -> 100% trodden!
                    self.trodden.add(bpos)
                    for step_dir in (d, (-d[0], -d[1])):
                        cx, cy = bpos
                        for _ in range(40):
                            cx += step_dir[0]
                            cy += step_dir[1]
                            if (cx, cy) not in self.passable or (cx, cy) in self.walls:
                                break
                            self.trodden.add((cx, cy))
        ghosts = []
        for g in self.ghost_balls:
            dt = self.turn - g["turn"]
            uncertain = bool(g.get("uncertain", False))
            if dt <= 0:
                pos, d = g["pos"], g["dir"]
            else:
                if self._roll_hits_unknown(g["pos"], g["dir"], BALL_SPEED * dt) is not None:
                    uncertain = True
                pos, d = self._roll(g["pos"], g["dir"], BALL_SPEED * dt)
            if any(abs(pos[0] - s_[0]) + abs(pos[1] - s_[1]) <= 2 * BALL_SPEED for s_, _ in seen):
                continue  # это тот же шар, что виден сейчас
            if pos in visible_cells:
                if uncertain or (self.turn - g["since"]) >= 3:
                    continue  # долго не видим на расчётной линии — забываем
                # На 1-й ход несовпадения не удаляем сразу (шар мог отскочить — кейс 1ea750 t=808):
                # помечаем неопределённым, чтобы 1–2 хода прикрывать обе стороны коридора.
                uncertain = True
            if self.turn - g["since"] > GHOST_BALL_TTL:
                continue
            ghosts.append({
                "pos": pos,
                "dir": d,
                "turn": self.turn,
                "since": g["since"],
                "uncertain": uncertain,
                "anchor": g.get("anchor", g["pos"]),
            })
        for pos, d in seen:
            ghosts.append({
                "pos": pos,
                "dir": d,
                "turn": self.turn,
                "since": self.turn,
                "visible": True,
                "uncertain": False,
                "anchor": pos,
            })
        self.ghost_balls = ghosts

    def ball_danger(self, horizon: int = 1) -> set[Cell]:
        """Клетки, через которые прокатится шар за `horizon` ходов: видимые шары и просчитанные
        шары вне обзора. Шар катится 6 клеток за ход (DATS_BALL_SPEED) с отскоком от стен, в том
        числе с active=false. Если впереди неизвестная клетка, учитываем возможный отскок назад!
        """
        danger: set[Cell] = set()
        for g in self.ghost_balls:
            pos = g["pos"]
            d = g["dir"]
            danger.add(pos)
            is_vis = bool(g.get("visible"))
            # Видимый шар: точные 6 шагов (514/516 совпадений на реплеях), без перпендикулярных соседей
            # и без +2 ложного запаса — иначе закрываются безопасные окна прохода мимо шара!
            margin = 0 if is_vis else BALL_MARGIN
            if not is_vis:
                danger.update(neighbors(pos))
            self._roll(pos, d, BALL_SPEED * horizon + margin, danger)
            # Если на дистанции хода впереди НЕИЗВЕСТНАЯ клетка (может оказаться стеной),
            # шар способен отскочить и вернуться назад по той же линии (баг t=18 в 18518).
            hit_k = self._roll_hits_unknown(pos, d, BALL_SPEED * horizon)
            if hit_k is not None:
                back_steps = BALL_SPEED * horizon - 2 * (hit_k - 1) + 1
                if back_steps > 0:
                    self._roll(pos, (-d[0], -d[1]), back_steps, danger)
            if g.get("uncertain") and self.turn - g["since"] <= 4:
                # Шар недавно ушёл за неизвестную стену: держим опасной и обратную линию от последней точки.
                anchor = g.get("anchor", pos)
                danger.add(anchor)
                self._roll(anchor, d, BALL_SPEED * horizon + BALL_MARGIN, danger)
                self._roll(anchor, (-d[0], -d[1]), BALL_SPEED * horizon + BALL_MARGIN, danger)
        # Шары без направления (на всякий случай): крест вокруг.
        for b in self.balls:
            if isinstance(b, dict) and b.get("position") is not None and str(b.get("facing", "")) not in DIRS:
                pos = cell(b["position"])
                for dx, dy in DIRS.values():
                    for k in range(0, BALL_SPEED * horizon + BALL_MARGIN + 1):
                        danger.add((pos[0] + dx * k, pos[1] + dy * k))
        return danger

    def exit_cells(self) -> set[Cell]:
        """Известные клетки зоны эвакуации (5×5 по size / API либо подтверждённая точка self.exit)."""
        if self.exit_zone:
            return self.exit_zone - self.non_exit_cells
        if self.exit is not None:
            return {self.exit}
        return set()

    def guess_exit(self) -> Cell | None:
        """Выход — квадрат 5×5 в центре круглой карты.

        1) точный выход, если уже подтверждён эвакуацией или полем exit/exitCells (self.exit);
        2) точный центр по полю size из /api/arena: (W // 2, H // 2) — доступно с 1-го хода!;
        3) окружность по ≥3 точкам спавна — запасная оценка (±1–2 клетки) для старых записей без size;
        4) по дуге внешней стены (пересчёт раз в 10 ходов, не затирая удачную подгонку);
        иначе None — тогда мыши просто исследуют.
        """
        if self.exit:
            return self.exit
        if self.map_size is not None:
            return self.map_size[0] // 2, self.map_size[1] // 2
        if len(self.spawn_points) >= 3:
            sp_fit = fit_circle([(float(x), float(y)) for x, y in self.spawn_points])
            if sp_fit is not None and 40.0 <= sp_fit[2] <= 1000.0:
                return round(sp_fit[0]), round(sp_fit[1])
        if self.turn - self._circle_turn >= 10:
            # Не затираем найденный круг: при открытии новых сторон карты подгонка может не сойтись.
            self._circle = boundary_circle(self.passable | self.walls) or self._circle
            self._circle_turn = self.turn
        if self._circle is not None:
            return round(self._circle[0]), round(self._circle[1])
        return center_cell(self.spawn_points)
