"""Стратегия v2: глобальное поле потенциалов к выходу + умный сбор по пути + бой/защита.

Ключевые принципы:
1. Поход в DatsEscape — односторонний (спавн на краю -> сбор монет по пути -> эвакуация в центре).
2. Навигация строится ОДНИМ обратным многоисточниковым Дейкстрой (multi_source_dijkstra) по всей
   известной карте от подтверждённого выхода и/или всех клеток границы (frontier) с весом
   INWARD_K * dist(f, center). Это полностью устраняет локальные минимумы, тупики и качания
   взад-вперёд (раньше было 32–43% разворотов и 0 эвакуаций).
3. Выход в центре запоминается навсегда после первой эвакуации (и восстанавливается в warm_start).
4. Бой и защита (bot/combat.py): фаза 3 — лечение/поворот против рывка врага; фаза 4–5 —
   одиночные и скоординированные убийства гружёных врагов.
"""
from __future__ import annotations

import json
import logging
import math
import os
from collections import deque
from pathlib import Path

from .combat import defense_command, enemy_danger_zone, plan_attacks
from .expedition import Expedition
from .modes import RingRunner, ball_hunt, read_mode
from .pathfinding import bfs_dist, dijkstra_dist, multi_source_dijkstra, path_from_tree
from .world import DIRS, Cell, Mouse, World, neighbors

log = logging.getLogger("bot.strategy")

ROUND_TURNS = int(os.environ.get("DATS_ROUND_TURNS", "900"))
HEAL_BELOW = 60  # лечимся заранее: с 50 HP любой люк (−50%) убивает
LOW_HP = 50  # с таким HP и меньше мышь строго предпочитает проверенные клетки
RISK_COST = 4.0  # цена непроверенной клетки для раненой мыши (проверенная = 1)
FRESH_COST = 1.5  # то же для здоровой: отряд сам тянется по чужим и своим следам
TRAP_COOLDOWN_COST = 25.0  # штраф даже за временно выключенный люк
ENEMY_ZONE_COST = 12.0  # усиленный штраф за проход рядом с врагом с готовым рывком
STUCK_WINDOW = 10  # окно для детекта циклов (2–4 ходовых)
ROOM_STUCK_WINDOW = 16  # если 16 ходов сидим в одной комнате ≤10×10 — блокируем битую границу
IGNORED_FRONTIER_TTL = 30
CAVITY_MIN_UNKNOWN = 25  # неизвестная полость <25 клеток внутри стен не может вести к центру (отсекаем!)
SPREAD_RADIUS = 45  # радиус линейного дисконтирования Бургарда (разводим пары мышей по разным веткам!)
SPREAD_PENALTY = 120.0  # максимальный штраф в центре занятой ветки (плавно спадает до 0 на SPREAD_RADIUS)
MAX_BALL_WAIT = 2  # макс. ходов ждать у короткого шара, потом идти в обход
UNKNOWN_EXIT_ETA = 40.0  # оценка пути до выхода, если центр ещё не найден
EXIT_MARGIN = 15  # запас ходов на дорогу к выходу
UNKNOWN_DETOUR_FACTOR = 1.5  # путь по неизвестной части карты длиннее манхэттенского
LOCAL_LOOT_RADIUS = 28  # радиус локального Дейкстры для подбора добычи по пути
CENTER_SWEEP_RADIUS = 25  # радиус поиска точной клетки выхода, когда дошли до оценки центра
SPAWN_CLEAR_RADIUS = 30
TARGET_KEEP_TURNS = 40
# >2 обязательно: при 1.0 любой обход стены лабиринта вглубь оценивается хуже топтания у края.
INWARD_K = float(os.environ.get("DATS_INWARD_K", "2.8"))


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Strategy:
    def __init__(self) -> None:
        self.world = World()
        self.ring = RingRunner()
        self.expedition = Expedition()
        self.mode = "normal"
        self.last_paths: dict[str, list[Cell]] = {}
        self.last_dash_paths: dict[str, list[Cell]] = {}
        self.want_recall = False  # recall — общее поле запроса /api/move, не команда мыши
        self.targets: dict[str, tuple[Cell, int]] = {}  # мышь -> (цель разведки/выхода, ход)
        self._frontier: set[Cell] = set()
        self._history: dict[str, list[Cell]] = {}
        self._ends: set[Cell] = set()  # конечные клетки наших мышей на этом ходу
        self.temp_block: dict[Cell, int] = {}  # клетка -> до какого хода не заходить (столкновения)
        self._prev_mice: dict[str, Mouse] = {}
        self._checked_bags: dict[str, set[Cell]] = {}  # мышь -> мешки, на которых уже стояли и не взяли
        self._ignored_frontiers: dict[Cell, int] = {}  # клетка границы -> до какого хода игнорировать (анти-цикл)
        self._dead_cavities: set[Cell] = set()  # замкнутые неизвестные полости <25 клеток (никогда не станут больше)
        self._turned_last: set[str] = set()  # мыши, стоявшие в повороте на прошлом ходу
        self._ball_waits: dict[str, tuple[Cell, int]] = {}  # мышь -> (позиция, сколько ходов подряд ждёт шар)
        self._stats_round: str | None = None
        self.stats = {"evacuated": 0, "coins": 0, "dead": 0, "coins_lost": 0}
        self._exit: tuple[Cell | None, Cell | None, dict[Cell, float]] = (None, None, {})

    def warm_start(self, record_file: Path, round_id: str, before_turn: int) -> int:
        """После перезапуска восстановить память о карте, спавнах и выходе из записи раунда."""
        if not record_file.exists():
            return 0
        n = 0
        exp_log = logging.getLogger("bot.expedition")
        strat_log = logging.getLogger("bot.strategy")
        exp_lvl, strat_lvl = exp_log.level, strat_log.level
        exp_log.setLevel(logging.WARNING)
        strat_log.setLevel(logging.WARNING)
        try:
            with open(record_file, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    data = row.get("data")
                    if not isinstance(data, dict):
                        continue
                    if row.get("kind") == "move":
                        self.last_paths = {
                            str(c["id"]): [tuple(p) for p in c["path"]]
                            for c in data.get("mice") or []
                            if c.get("path") and "target" not in c
                        }
                        self.last_dash_paths = {
                            str(c["id"]): [tuple(p) for p in c["path"][:-1]]
                            for c in data.get("mice") or []
                            if c.get("path") and "target" in c and len(c["path"]) >= 2
                        }
                    elif (
                        row.get("kind") == "arena"
                        and str(data.get("roundId")) == round_id
                        and int(data.get("turnNo", 0)) < before_turn
                    ):
                        self.world.update(data)
                        self.learn_from_moves(data)
                        self._log_departures(data)
                        self.expedition.update(self.world, {}, ROUND_TURNS)
                        n += 1
        finally:
            exp_log.setLevel(exp_lvl)
            strat_log.setLevel(strat_lvl)
        self.last_paths = {}
        self.last_dash_paths = {}
        if self.world.mice and self.world.spawn_points and (self.world.turn - self.expedition.start_turn) <= 10:
            self._free_own_spawn(self.world.spawn_points[-1])
        return n

    def _free_own_spawn(self, spawn: Cell) -> None:
        """Снимаем пометки «вход в спавн» вокруг нового спавна нашего отряда."""
        w = self.world
        near = {c for c in w.blocked if abs(c[0] - spawn[0]) + abs(c[1] - spawn[1]) <= SPAWN_CLEAR_RADIUS}
        if near:
            w.blocked -= near
            log.info("Новый отряд в спавне %s: сняты пометки входа в спавн (%d клеток)", spawn, len(near))
        self.temp_block.clear()
        self.targets.clear()

    def _log_departures(self, arena: dict) -> None:
        """Учёт эвакуаций и гибели мышей + фиксация точной клетки выхода при первой эвакуации."""
        w = self.world
        if str(arena.get("roundId")) != self._stats_round:
            self._stats_round = str(arena.get("roundId"))
            self.stats = {k: 0 for k in self.stats}
            self._prev_mice = {}
            self._checked_bags.clear()
            self._ignored_frontiers.clear()
            self._dead_cavities.clear()
            self._turned_last.clear()
            self._ball_waits.clear()
        now = {m.id: m for m in w.mice}
        moves = {str(mv.get("mouseId")): mv for mv in arena.get("moves") or []}
        for mid, m in self._prev_mice.items():
            if mid in now:
                continue
            mv = moves.get(mid, {})
            if mv.get("reason") == "recalled" or mv.get("action") == "recall":
                log.info("Отозвана: мышь %s, монет %d", mid[:8], m.coins)
            elif (
                mv.get("alive") is False
                or mv.get("reason") == "dead"
                or (
                    not mv
                    and (
                        m.hp <= 10
                        or arena.get("moves") is not None
                        or (
                            w.map_size is not None
                            and manhattan(m.pos, (w.map_size[0] // 2, w.map_size[1] // 2)) > m.speed + 10
                        )
                    )
                )
            ):
                self.stats["dead"] += 1
                self.expedition.note_death()
                self.stats["coins_lost"] += m.coins
                log.info("Гибель: мышь %s в %s, потеряно монет %d", mid[:8], mv.get("position", m.pos), m.coins)
            else:
                self.stats["evacuated"] += 1
                self.stats["coins"] += m.coins
                evac_pos = None
                if mv.get("position") is not None:
                    evac_pos = (int(mv["position"][0]), int(mv["position"][1]))
                elif mid in self.last_paths and self.last_paths[mid]:
                    evac_pos = self.last_paths[mid][-1]
                else:
                    evac_pos = m.pos
                # Запоминаем/подтверждаем зону выхода 5×5 (или точную клетку) для будущих походов раунда!
                if evac_pos is not None:
                    est = w.guess_exit()
                    near_est = (
                        max(abs(evac_pos[0] - w.map_size[0] // 2), abs(evac_pos[1] - w.map_size[1] // 2)) <= 5
                        if w.map_size is not None
                        else (est is None or manhattan(evac_pos, est) <= 100)
                    )
                    if near_est:
                        if w.exit is None:
                            w.exit = evac_pos
                            log.info("ВЫХОД ПОДТВЕРЖДЁН эвакуацией: %s", w.exit)
                        if evac_pos in w.exit_zone:
                            w.exit_zone_confirmed = True
                        elif not w.exit_zone_confirmed:
                            w.exit_zone = {evac_pos}
                            w.exit_zone_confirmed = True
                        elif w.exit is not None and max(
                            abs(evac_pos[0] - w.exit[0]), abs(evac_pos[1] - w.exit[1])
                        ) <= 4:
                            w.exit_zone.add(evac_pos)
                log.info(
                    "ЭВАКУАЦИЯ: мышь %s сдала %d монет (+%d очков) в %s. Всего за раунд: %d монет",
                    mid[:8],
                    m.coins,
                    15 * m.coins + 1,
                    evac_pos,
                    self.stats["coins"],
                )
        self._prev_mice = now

    def learn_from_moves(self, arena: dict) -> None:
        """Сервер сообщает, почему путь обрезан: запоминаем входы в спавн, стены, люки и телепорты."""
        w = self.world
        ball_hits = {
            str(e.get("mouseId"))
            for e in arena.get("trapEvents") or []
            if isinstance(e, dict) and e.get("type") == "ball"
        }
        for mv in arena.get("moves") or []:
            reason = mv.get("reason")
            mid = str(mv.get("mouseId"))
            if reason == "trap" and mid in ball_hits:
                continue  # это шар, а не люк
            path = self.last_paths.get(mid)
            steps = int(mv.get("steps", 0) or 0)
            if reason == "trap" and mv.get("position") is not None:
                trap_pos = (int(mv["position"][0]), int(mv["position"][1]))
                w.mark_trap(trap_pos, w.turn - 1)
                if path and int(mv.get("requested", -1)) == len(path) and steps >= 1:
                    w.add_passable(path[:steps])
                continue
            if reason == "teleport":
                if steps == 0:
                    # По уточнению организаторов: при steps=0 телепорт сработал под мышью в фазе 1 ДО движения,
                    # а в mv["position"] указана итоговая клетка приземления.
                    prev_m = self._prev_mice.get(mid)
                    if prev_m is not None:
                        w.mark_trap(prev_m.pos, w.turn - 1)
                else:
                    tp_path = path if (path and int(mv.get("requested", -1)) == len(path)) else None
                    if tp_path is None:
                        dp = self.last_dash_paths.get(mid)
                        if dp and int(mv.get("requested", -1)) == len(dp):
                            tp_path = dp
                    if tp_path and steps >= 1:
                        w.add_passable(tp_path[:steps])
                        w.mark_trap(tp_path[min(steps, len(tp_path)) - 1], w.turn - 1)
                continue
            if path and int(mv.get("requested", -1)) == len(path):
                walked = path[:steps]
                if walked:
                    # Промежуточные клетки пути не приходят в arena["cells"] из-за 180° обзора!
                    # Если не добавлять их в passable, они остаются «неизвестными» навсегда и создают
                    # фантомную границу в центре комнаты (причина 150-ходовых циклов в 18515/18516).
                    w.add_passable(walked)
                    for c in walked:
                        w.trodden.add(c)
                if reason == "collision" and steps < len(path):
                    self.temp_block[path[steps]] = w.turn + 2
                    self.targets.pop(str(mv.get("mouseId")), None)
            if not path or steps >= len(path) or reason not in ("spawn", "wall"):
                continue
            if int(mv.get("requested", -1)) != len(path):
                continue
            bad = path[steps]
            if reason == "spawn":
                w.blocked.add(bad)
            else:
                w.add_wall(bad)

    def _usable_frontiers(
        self, allowed: set[Cell], active_traps: set[Cell], exit_cell: Cell | None
    ) -> list[Cell]:
        """Реальные открытые клетки границы с отсечением замкнутых теневых полостей (<25 клеток).

        Если неизвестная область за границей целиком окружена стенами/известными клетками и
        имеет <25 клеток (1–15 чёрных пикселей за углами в тупике), она математически не может
        вести к центру карты. Т.к. известная карта только растёт, такие полости кэшируются
        в self._dead_cavities навсегда на весь раунд.
        """
        w = self.world
        static_known = w.passable | w.walls
        temp_barriers = (w.blocked | active_traps) - static_known
        known = static_known | temp_barriers
        ignored = self._ignored_frontiers
        dead = self._dead_cavities
        turn = w.turn
        open_unk: set[Cell] = set()

        def is_open_unknown(u: Cell) -> bool:
            if u in dead:
                return False
            if u in open_unk:
                return True
            q = deque([u])
            seen = {u}
            touched_temp = False
            while q and len(seen) < CAVITY_MIN_UNKNOWN:
                cx, cy = q.popleft()
                for nb in ((cx, cy - 1), (cx, cy + 1), (cx - 1, cy), (cx + 1, cy)):
                    if nb in temp_barriers:
                        touched_temp = True
                        continue
                    if nb not in static_known and nb not in seen:
                        if nb in open_unk:
                            open_unk.update(seen)
                            return True
                        if nb in dead:
                            continue
                        seen.add(nb)
                        q.append(nb)
            if len(seen) >= CAVITY_MIN_UNKNOWN:
                open_unk.update(seen)
                return True
            if not touched_temp:
                # Кэшируем навсегда только полости, замкнутые постоянными стенами/пройденными клетками.
                dead.update(seen)
            return False

        raw_usable: list[Cell] = []
        open_frontiers: list[Cell] = []
        for f in self._frontier:
            if f not in allowed or ignored.get(f, -1) >= turn:
                continue
            fx, fy = f
            unk_nbs = [
                nb
                for nb in ((fx, fy - 1), (fx, fy + 1), (fx - 1, fy), (fx + 1, fy))
                if nb not in known
            ]
            if not unk_nbs:
                continue
            raw_usable.append(f)
            # В самой центральной зоне (≤25 клеток от оценки выхода) не отсекаем мелкие полости.
            near_center = exit_cell is not None and manhattan(f, exit_cell) <= CENTER_SWEEP_RADIUS
            if near_center or any(is_open_unknown(u) for u in unk_nbs):
                open_frontiers.append(f)
        return open_frontiers if open_frontiers else raw_usable

    def _make_seeds(
        self,
        exit_cell: Cell | None,
        allowed: set[Cell],
        usable_fr: list[Cell],
        reachable_exits: set[Cell],
        penalized_centers: list[Cell] | None = None,
    ) -> list[tuple[float, Cell]]:
        """Формируем seed-веса для multi_source_dijkstra с опциональным дисконтированием Бургарда."""
        w = self.world
        seeds: list[tuple[float, Cell]] = []
        pen = penalized_centers or []

        def spread_pen(f: Cell) -> float:
            if not pen:
                return 0.0
            total = 0.0
            fx, fy = f
            for px, py in pen:
                d = abs(fx - px) + abs(fy - py)
                if d < SPREAD_RADIUS:
                    total += SPREAD_PENALTY * (1.0 - d / SPREAD_RADIUS)
            return total

        if reachable_exits:
            for ec in reachable_exits:
                seeds.append((0.0, ec))
            ex, ey = exit_cell if exit_cell is not None else next(iter(reachable_exits))
            for f in usable_fr:
                seeds.append((INWARD_K * math.hypot(f[0] - ex, f[1] - ey) + 5.0 + spread_pen(f), f))
        elif exit_cell is not None:
            ex, ey = exit_cell
            for f in usable_fr:
                seeds.append((INWARD_K * math.hypot(f[0] - ex, f[1] - ey) + spread_pen(f), f))
            # Если зона выхода 5×5 ещё не известна (нет size / API), прочёсываем вокруг оценки центра
            # с шагом 3: сетка с шагом 3 гарантированно задевает любую 5×5 зону в 9× быстрее поштучной!
            if not w.exit_cells():
                for c in allowed:
                    if c not in w.visited:
                        dx = c[0] - ex
                        dy = c[1] - ey
                        if abs(dx) <= CENTER_SWEEP_RADIUS and abs(dy) <= CENTER_SWEEP_RADIUS:
                            if (dx % 3 == 0 and dy % 3 == 0) or abs(dx) + abs(dy) <= 3:
                                r = math.hypot(dx, dy)
                                if r <= CENTER_SWEEP_RADIUS:
                                    seeds.append((1.2 * r, c))
        else:
            for f in usable_fr:
                seeds.append((spread_pen(f), f))
        return seeds

    def _build_global_fields(
        self,
        exit_cell: Cell | None,
        allowed: set[Cell],
        trodden: set[Cell],
        trap_all: set[Cell],
        active_traps: set[Cell],
        soft_danger: set[Cell],
        reachable_exits: set[Cell],
        need_wounded: bool,
    ) -> tuple[
        list[Cell],
        tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]],
        tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]] | None,
    ]:
        """Строим базовые глобальные поля потенциалов по всей известной карте."""
        w = self.world
        usable_fr = self._usable_frontiers(allowed, active_traps, exit_cell)
        seeds = self._make_seeds(exit_cell, allowed, usable_fr, reachable_exits)

        q_healthy = {m.pos for m in w.mice if m.hp > LOW_HP} or {m.pos for m in w.mice}
        q_wounded = {m.pos for m in w.mice if m.hp <= LOW_HP}
        healthy = multi_source_dijkstra(
            seeds,
            allowed,
            trodden,
            trap_all,
            fresh_cost=FRESH_COST,
            trap_cost=TRAP_COOLDOWN_COST,
            query_cells=q_healthy,
            soft_danger=soft_danger,
        )
        wounded = (
            multi_source_dijkstra(
                seeds,
                allowed,
                trodden,
                trap_all,
                fresh_cost=RISK_COST,
                trap_cost=TRAP_COOLDOWN_COST,
                query_cells=q_wounded,
                soft_danger=soft_danger,
            )
            if need_wounded
            else None
        )
        return usable_fr, healthy, wounded

    def _build_coordinated_fields(
        self,
        exit_cell: Cell | None,
        allowed: set[Cell],
        trodden: set[Cell],
        trap_all: set[Cell],
        usable_fr: list[Cell],
        soft_danger: set[Cell],
        reachable_exits: set[Cell],
        base_healthy: tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]],
        base_wounded: tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]] | None,
    ) -> dict[str, tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]]]:
        """Координированное разделение отряда (Burgard et al.): пары мышей идут на разные ветки!

        Мыши делятся стабильно (по отсортированному id) на пары по 2 (2 + 2 + 1).
        Первая пара берёт лучшую ветку границы; для каждой следующей пары ветки в радиусе
        SPREAD_RADIUS от уже занятых получают штраф SPREAD_PENALTY, заставляя пары расходиться
        в разные проходы (например, по часовой и против часовой по кольцу).
        Если проход к зоне выхода 5×5 уже открыт (reachable_exits) или мышь несёт полный карман —
        идёт по прямому базовому полю.
        """
        w = self.world
        out: dict[str, tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]]] = {}
        if reachable_exits or len(w.mice) <= 2 or len(usable_fr) <= 2:
            for m in w.mice:
                out[m.id] = base_wounded if (m.hp <= LOW_HP and base_wounded is not None) else base_healthy
            return out

        stable = sorted(w.mice, key=lambda m: m.id)
        groups = [stable[i : i + 2] for i in range(0, len(stable), 2)]
        taken_seeds: list[Cell] = []
        taken_set: set[Cell] = set()

        def record_group_seeds(grp_mice: list[Mouse]) -> None:
            for gm in grp_mice:
                s = out[gm.id][2].get(gm.pos)
                if s is not None and s not in taken_set:
                    taken_set.add(s)
                    taken_seeds.append(s)

        for g_idx, grp in enumerate(groups):
            if g_idx == 0:
                for m in grp:
                    out[m.id] = base_wounded if (m.hp <= LOW_HP and base_wounded is not None) else base_healthy
                record_group_seeds(grp)
                continue

            seeds = self._make_seeds(exit_cell, allowed, usable_fr, reachable_exits, penalized_centers=taken_seeds)
            q_grp_h = {m.pos for m in grp if m.hp > LOW_HP}
            q_grp_w = {m.pos for m in grp if m.hp <= LOW_HP}
            grp_h = (
                multi_source_dijkstra(
                    seeds,
                    allowed,
                    trodden,
                    trap_all,
                    fresh_cost=FRESH_COST,
                    trap_cost=TRAP_COOLDOWN_COST,
                    query_cells=q_grp_h,
                    soft_danger=soft_danger,
                )
                if q_grp_h
                else base_healthy
            )
            grp_w = (
                multi_source_dijkstra(
                    seeds,
                    allowed,
                    trodden,
                    trap_all,
                    fresh_cost=RISK_COST,
                    trap_cost=TRAP_COOLDOWN_COST,
                    query_cells=q_grp_w,
                    soft_danger=soft_danger,
                )
                if q_grp_w
                else None
            )
            for m in grp:
                if m.coins >= m.coin_capacity:
                    # Полный карман — всегда кратчайшим путём без искусственного разброса.
                    out[m.id] = base_wounded if (m.hp <= LOW_HP and base_wounded is not None) else base_healthy
                else:
                    out[m.id] = grp_w if (m.hp <= LOW_HP and grp_w is not None) else grp_h
            record_group_seeds(grp)
        return out

    def _reachable_allowed(self, allowed: set[Cell]) -> set[Cell]:
        """Оставляем только связную компоненту карты, достижимую текущим отрядом.

        Отсекает оторванные островки прошлых походов (экономит 3–4× времени на поздних ходах).
        """
        w = self.world
        if not w.mice or not allowed:
            return allowed
        starts: list[Cell] = []
        for m in w.mice:
            if m.pos in allowed:
                starts.append(m.pos)
            else:
                for nb in neighbors(m.pos):
                    if nb in allowed:
                        starts.append(nb)
        if not starts:
            return allowed
        seen: set[Cell] = set(starts)
        q = deque(starts)
        while q:
            x, y = q.popleft()
            for nb in ((x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)):
                if nb in allowed and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return seen

    def decide(self, arena: dict) -> list[dict]:
        w = self.world
        w.update(arena)
        self.learn_from_moves(arena)
        self._log_departures(arena)
        self.mode = read_mode()
        self._frontier = w.frontier()
        alive = {m.id for m in w.mice}
        self.targets = {k: v for k, v in self.targets.items() if k in alive}
        self._history = {k: v for k, v in self._history.items() if k in alive}
        self._checked_bags = {k: v for k, v in self._checked_bags.items() if k in alive}
        for m in w.mice:
            if w.items.get(m.pos) == "bags":
                self._checked_bags.setdefault(m.id, set()).add(m.pos)

        danger = w.ball_danger()
        active_traps = {c for c in w.traps if w.trap_active(c)}
        trap_all = set(w.traps)
        trodden = w.trodden - trap_all
        temp_blocked = {c for c, until in self.temp_block.items() if until >= w.turn}
        soft_danger = danger | temp_blocked
        enemy_zone = enemy_danger_zone(w)

        def safe(c: Cell) -> bool:
            return w.is_free(c) and c not in danger and c not in active_traps

        exit_cell = w.guess_exit()
        exit_cells = w.exit_cells()
        # В глобальном графе шары/временные коллизии не разрывают карту, а дают штраф ожидания (soft_danger),
        # но в реальный шаг path этого хода мы на danger/temp_blocked никогда не наступаем!
        def _build_allowed() -> tuple[set[Cell], set[Cell]]:
            al = w.passable - w.walls - w.blocked - active_traps
            if w.exit_zone_confirmed:
                for ec in exit_cells:
                    if ec not in w.walls and ec not in w.blocked and ec not in active_traps:
                        al.add(ec)
            elif w.exit is not None and w.exit not in w.walls and w.exit not in active_traps:
                al.add(w.exit)
            al = self._reachable_allowed(al)
            return al, exit_cells & al

        allowed, reachable_exits = _build_allowed()

        # Проверяем, не зациклилась ли какая-то мышь в одной комнате (2–4-ходовый цикл или ≥16 ходов в ≤10×10).
        for m in w.mice:
            if self._record_and_check_stuck(m):
                prev_t = self.targets.get(m.id)
                centers_to_ignore = [m.pos]
                if prev_t is not None:
                    centers_to_ignore.append(prev_t[0])
                until = w.turn + IGNORED_FRONTIER_TTL
                for cx, cy in centers_to_ignore:
                    for f in self._frontier:
                        if abs(f[0] - cx) + abs(f[1] - cy) <= 6:
                            self._ignored_frontiers[f] = until
                self.targets.pop(m.id, None)
                self._history[m.id] = [m.pos]
                log.info("Анти-цикл: мышь %s в %s — временно игнорируем локальную границу", m.id[:8], m.pos)

        need_wounded = any(m.hp <= LOW_HP for m in w.mice)
        usable_fr, healthy_field, wounded_field = self._build_global_fields(
            exit_cell, allowed, trodden, trap_all, active_traps, soft_danger, reachable_exits, need_wounded
        )
        pot_h, nxt_h, src_h = healthy_field

        self._exit = (exit_cell, w.exit, pot_h)
        eta = {}
        for m in w.mice:
            mf = wounded_field if (m.hp <= LOW_HP and wounded_field is not None) else healthy_field
            eta[m.id] = self._exit_steps(m.pos, mf[0], mf[2], reachable_exits) / max(1, m.speed)

        exp_before = self.expedition.number
        self.expedition.update(w, eta, ROUND_TURNS)
        if self.expedition.number != exp_before and w.spawn_points:
            self._free_own_spawn(w.spawn_points[-1])
            allowed, reachable_exits = _build_allowed()
            usable_fr, healthy_field, wounded_field = self._build_global_fields(
                exit_cell, allowed, trodden, trap_all, active_traps, soft_danger, reachable_exits, need_wounded
            )
            pot_h, nxt_h, src_h = healthy_field

        mouse_fields = self._build_coordinated_fields(
            exit_cell,
            allowed,
            trodden,
            trap_all,
            usable_fr,
            soft_danger,
            reachable_exits,
            healthy_field,
            wounded_field,
        )
        self._ball_waits = {k: v for k, v in self._ball_waits.items() if k in alive}

        runner = self.ring.pick(w) if self.mode == "ring" else None
        self.want_recall = bool(self.expedition.recall_now and runner is None)

        # Сначала планируем скоординированные атаки отряда (в нормальном режиме).
        attack_cmds: dict[str, dict] = {}
        if self.mode == "normal":
            attack_cmds = plan_attacks(w, w.mice, danger)

        self._ends = set()
        claimed: set[Cell] = set()
        commands: list[dict] = []
        next_turned: set[str] = set()

        # Пре-резервация конечных клеток для атакующих рывков (stop-клетки) и обязательного лечения/защиты.
        pre_cmds: dict[str, dict] = {}
        for m in w.mice:
            if m.id in attack_cmds:
                pre_cmds[m.id] = attack_cmds[m.id]
                p = attack_cmds[m.id].get("path") or []
                stop = tuple(p[-2]) if len(p) >= 2 else m.pos
                self._ends.add(stop)
                continue
            if self.mode == "normal":
                if m.hp <= HEAL_BELOW and m.cheese > 0:
                    pre_cmds[m.id] = {"id": m.id, "heal": 1}
                    self._ends.add(m.pos)
                    continue
                def_cmd = defense_command(w, m, turned_last_turn=(m.id in self._turned_last))
                if def_cmd is not None:
                    pre_cmds[m.id] = def_cmd
                    self._ends.add(m.pos)
                    if "facing" in def_cmd:
                        next_turned.add(m.id)
                    continue

        # Сортируем оставшихся: впереди те, кто ближе к выходу (уменьшает заторы).
        ordered = sorted(
            w.mice,
            key=lambda m: pot_h.get(m.pos, manhattan(m.pos, exit_cell) if exit_cell else 0.0),
        )

        for m in ordered:
            if m.id in pre_cmds:
                commands.append(pre_cmds[m.id])
                continue
            cmd = None
            if runner is not None and m.id == runner.id and self.ring.still_running(w):
                cmd = self.ring.command(w, m, safe)
            elif self.mode == "balls":
                cmd = ball_hunt(w, m, safe, danger)
            if cmd is None:
                field = mouse_fields[m.id]
                cmd = self._decide_mouse(
                    m, field, danger, active_traps, trap_all, temp_blocked, enemy_zone, claimed, eta[m.id],
                    allowed, trodden, usable_fr, exit_cells, reachable_exits,
                )
            if cmd:
                if cmd.get("path"):
                    self._ends.add(tuple(cmd["path"][-1]))
                    self._ball_waits.pop(m.id, None)
                else:
                    self._ends.add(m.pos)
                commands.append(cmd)
            else:
                self._ends.add(m.pos)

        self._turned_last = next_turned
        self.last_paths = {
            c["id"]: [tuple(p) for p in c["path"]]
            for c in commands
            if c.get("path") and "target" not in c
        }
        self.last_dash_paths = {
            c["id"]: [tuple(p) for p in c["path"][:-1]]
            for c in commands
            if c.get("path") and "target" in c and len(c["path"]) >= 2
        }
        return commands

    def _decide_mouse(
        self,
        m: Mouse,
        field: tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]],
        danger: set[Cell],
        active_traps: set[Cell],
        trap_all: set[Cell],
        temp_blocked: set[Cell],
        enemy_zone: set[Cell],
        claimed: set[Cell],
        eta: float,
        allowed: set[Cell],
        trodden: set[Cell],
        usable_fr: list[Cell],
        exit_cells: set[Cell],
        reachable_exits: set[Cell],
    ) -> dict | None:
        w = self.world
        pot, nxt, src = field
        exit_cell = self._exit[0]

        turns_left = ROUND_TURNS - w.turn
        fresh = RISK_COST if m.hp <= LOW_HP else FRESH_COST
        cautious = m.coins >= 1 or m.hp <= 65

        def passable(c: Cell) -> bool:
            return (
                c not in w.walls
                and c not in w.blocked
                and c not in danger
                and c not in active_traps
                and c not in temp_blocked
            )

        def local_cost(c: Cell) -> float:
            if c in trap_all:
                return TRAP_COOLDOWN_COST
            base = 1.0 if w.is_trodden(c) else fresh
            if cautious and c in enemy_zone:
                base += ENEMY_ZONE_COST
            return base

        # Быстрый локальный Дейкстра (радиус ~28 клеток, <0.5 мс) для добычи и коротких манёвров.
        local_tree, local_dist = dijkstra_dist(m.pos, passable, local_cost, max_cost=LOCAL_LOOT_RADIUS * fresh)

        going_home = (
            self.expedition.returning
            or m.coins >= m.coin_capacity
            or (m.coins > 0 and turns_left < eta + EXIT_MARGIN)
            or (m.coins >= 2 and m.hp <= LOW_HP and m.cheese == 0)
        )
        tight_home = m.coins > 0 and turns_left < eta + EXIT_MARGIN

        avoid_empty_exit = (
            bool(reachable_exits)
            and m.coins == 0
            and not self.expedition.returning
            and turns_left > 80
            and min(manhattan(m.pos, ec) for ec in reachable_exits) <= m.speed + 4
        )

        def _try_evacuate_now() -> dict | None:
            """Выбираем свободную клетку зоны выхода 5×5 в пределах m.speed шагов, чтобы
            сразу несколько мышей могли эвакуироваться в один ход без коллизии конечной клетки."""
            if not reachable_exits or avoid_empty_exit:
                return None
            evac_cands: list[tuple[float, int, Cell]] = []
            for ec in reachable_exits:
                if ec == m.pos or ec in self._ends or ec not in local_tree:
                    continue
                p = path_from_tree(local_tree, ec)
                if p and len(p) <= m.speed:
                    evac_cands.append((local_dist[ec], len(p), ec))
            if not evac_cands:
                return None
            evac_cands.sort()
            return self._go_from_tree(m, local_tree, evac_cands[0][2], claimed)

        # 0. Если карман полон или времени в обрез и мы уже у двери 5×5 — сдаём монеты немедленно!
        if m.coins >= m.coin_capacity or tight_home:
            cmd = _try_evacuate_now()
            if cmd is not None:
                return cmd

        # 1. Умный подбор добычи по пути с точным расчётом крюка через глобальный потенциал pot!
        if not tight_home:
            best_loot = self._pick_loot(m, local_dist, pot, going_home, claimed)
            if best_loot is not None:
                cmd = self._go_from_tree(m, local_tree, best_loot, claimed)
                if cmd is not None:
                    return cmd

        # 1б. Если рядом нет более выгодного лута и мы дотягиваемся до свободной клетки зоны 5×5 — эвакуируемся!
        cmd = _try_evacuate_now()
        if cmd is not None:
            return cmd

        # 2. Если центр ещё не известен (первые ходы раунда) — держим выбранную цель разведки.
        if exit_cell is None:
            kept = self._kept_target(m, local_dist, w.turn, claimed)
            if kept is not None:
                cmd = self._go_from_tree(m, local_tree, kept, claimed, claim_radius=3)
                if cmd is not None:
                    return cmd
            frontier_near = [c for c in self._frontier if local_dist.get(c, 0) > 0 and c not in claimed]
            if frontier_near:
                target = min(frontier_near, key=local_dist.__getitem__)
                self.targets[m.id] = (target, w.turn)
                cmd = self._go_from_tree(m, local_tree, target, claimed, claim_radius=3)
                if cmd is not None:
                    return cmd

        # 3. Основная магистраль: идём строго по градиенту глобального поля потенциалов к выходу / лучшей границе!
        if not avoid_empty_exit:
            cmd = self._follow_potential(
                m, pot, nxt, src, exit_cell, danger, active_traps, temp_blocked, claimed,
                allowed, trodden, trap_all, usable_fr, fresh, exit_cells, reachable_exits,
            )
            if cmd is not None:
                return cmd

        # 4. Если рядом с выходом, но с пустым карманом — исследуем ближайшую границу вокруг центра.
        frontier_near = [c for c in self._frontier if local_dist.get(c, 0) > 0 and c not in claimed]
        if frontier_near:
            target = min(frontier_near, key=local_dist.__getitem__)
            self.targets[m.id] = (target, w.turn)
            cmd = self._go_from_tree(m, local_tree, target, claimed, claim_radius=3)
            if cmd is not None:
                return cmd

        # 5. Запасной шаг через неизвестность к центру (например, когда мышь в замкнутой области или на старте).
        if exit_cell is not None:
            others = [
                c
                for c in local_tree
                if c != m.pos and c not in claimed and (not avoid_empty_exit or c not in reachable_exits)
            ]
            if others:
                target = min(others, key=lambda c: (c[0] - exit_cell[0]) ** 2 + (c[1] - exit_cell[1]) ** 2)
                cmd = self._go_from_tree(m, local_tree, target, claimed)
                if cmd is not None:
                    return cmd

        # 6. Аварийный выход из-под шара: если стоим на клетке шара и все соседи тоже в danger.
        if m.pos in danger:
            return self._escape_ball(m, danger, active_traps, temp_blocked)

        # 7. Последний fallback: любой безопасный шаг, чтобы не стоять на месте.
        others = [c for c in local_tree if c != m.pos and c not in self._ends]
        if others:
            target = max(others, key=local_dist.__getitem__)
            return self._go_from_tree(m, local_tree, target, claimed)
        return None

    def _pick_loot(
        self,
        m: Mouse,
        local_dist: dict[Cell, float],
        pot: dict[Cell, float],
        going_home: bool,
        claimed: set[Cell],
    ) -> Cell | None:
        """Выбираем самую выгодную добычу по отношению ценность / реальный крюк."""
        w = self.world
        base_pot = pot.get(m.pos)
        needs_gear = not (m.has_boots and m.has_belt and m.has_cap and m.has_armor)

        best_cell: Cell | None = None
        best_score = 0.0

        def evaluate(c: Cell, val: float, max_detour: float) -> None:
            nonlocal best_cell, best_score
            if val <= 0 or c in claimed:
                return
            d = local_dist.get(c)
            if d is None or d <= 0:
                return
            if base_pot is not None and c in pot:
                detour = d + pot[c] - base_pot
            else:
                detour = d
            if detour > max_detour:
                return
            score = val / (2.5 + max(0.0, detour))
            if score > best_score:
                best_score = score
                best_cell = c

        if m.coins < m.coin_capacity:
            coin_det = 14.0 if going_home else 32.0
            for c, amt in w.coins.items():
                take = min(amt, m.coin_capacity - m.coins)
                evaluate(c, take * 15.0, coin_det)

        checked = self._checked_bags.get(m.id, set())
        for c, kind in w.items.items():
            if kind == "bags":
                if c in checked:
                    continue
                if m.coins < m.coin_capacity:
                    evaluate(c, 15.0, 9.0 if going_home else 22.0)
                elif needs_gear and not going_home:
                    evaluate(c, 9.0, 12.0)
            else:
                have = (
                    (kind == "boots" and m.has_boots)
                    or (kind == "belts" and m.has_belt)
                    or (kind == "armors" and m.has_armor)
                    or (kind == "caps" and m.has_cap)
                )
                if not have:
                    # Кепка защищает и от люков (−50 HP), и от шаров (−75..−150 HP) — высший приоритет среди вещей!
                    val = 22.0 if kind == "caps" else 16.0
                    det = (14.0 if going_home else 26.0) if kind == "caps" else (10.0 if going_home else 22.0)
                    evaluate(c, val, det)

        if m.cheese < m.cheese_capacity:
            ch_val = 12.0 if m.cheese == 0 else 5.0
            ch_det = 5.0 if going_home else (14.0 if m.cheese == 0 else 8.0)
            for c in w.cheese:
                evaluate(c, ch_val, ch_det)

        return best_cell

    def _follow_potential(
        self,
        m: Mouse,
        pot: dict[Cell, float],
        nxt: dict[Cell, Cell | None],
        src: dict[Cell, Cell],
        exit_cell: Cell | None,
        danger: set[Cell],
        active_traps: set[Cell],
        temp_blocked: set[Cell],
        claimed: set[Cell],
        allowed: set[Cell],
        trodden: set[Cell],
        trap_all: set[Cell],
        usable_fr: list[Cell],
        fresh: float,
        exit_cells: set[Cell],
        reachable_exits: set[Cell],
    ) -> dict | None:
        """Идём по глобальному полю потенциалов к выходу или лучшей границе + пробиваем неизвестность."""
        w = self.world
        path: list[Cell] = []
        seen: set[Cell] = {m.pos}
        cur = m.pos

        # Если сама мышь стоит вне allowed (например, на люке) — сходим на лучшего безопасного соседа в pot.
        if cur not in pot:
            cands = [
                nb
                for nb in neighbors(cur)
                if nb in pot and nb not in seen and nb not in danger and nb not in temp_blocked
            ]
            if not cands:
                return None
            cur = min(cands, key=pot.__getitem__)
            path.append(cur)
            seen.add(cur)

        seed = src.get(cur, cur)
        self.targets[m.id] = (seed, w.turn)

        from .world import VEC_TO_DIR  # локальный импорт без смены публичного API

        blocked_by_ball = False
        blocked_step: Cell | None = None
        while len(path) < m.speed:
            step = nxt.get(cur)
            if step is None or step in seen:
                break
            if step in danger or step in temp_blocked:
                # Шар перекрыл проход на 1 ход: подходим вплотную к линии шара и безопасно ждём,
                # вместо того чтобы разворачиваться на 50 клеток назад!
                blocked_by_ball = True
                blocked_step = step
                break
            path.append(step)
            seen.add(step)
            cur = step

        # Если мы уже вплотную к линии шара и стоим в безопасности:
        # ждём не больше MAX_BALL_WAIT (2) ходов подряд; если шар в коротком коридоре и держит
        # проход постоянно (кейс d40d18 в 18516) — пересчитываем маршрут в обход danger!
        if blocked_by_ball and not path and m.pos not in danger and blocked_step is not None:
            prev_w = self._ball_waits.get(m.id)
            waits = (prev_w[1] + 1) if (prev_w and prev_w[0] == m.pos) else 1
            self._ball_waits[m.id] = (m.pos, waits)
            if waits <= MAX_BALL_WAIT:
                face = VEC_TO_DIR.get((blocked_step[0] - m.pos[0], blocked_step[1] - m.pos[1]), m.facing)
                return {"id": m.id, "facing": face}
            # Превышен лимит ожидания: строим обходной маршрут с жёстким запретом danger.
            hard_allowed = allowed - danger - temp_blocked
            seeds = self._make_seeds(
                exit_cell,
                hard_allowed,
                [f for f in usable_fr if f in hard_allowed],
                reachable_exits & hard_allowed,
            )
            pot2, nxt2, src2 = multi_source_dijkstra(
                seeds, hard_allowed, trodden, trap_all, fresh_cost=fresh, trap_cost=TRAP_COOLDOWN_COST,
                query_cells={m.pos},
            )
            if m.pos in pot2:
                alt_path: list[Cell] = []
                alt_seen: set[Cell] = {m.pos}
                ac = m.pos
                while len(alt_path) < m.speed:
                    st_nb = nxt2.get(ac)
                    if st_nb is None or st_nb in alt_seen:
                        break
                    alt_path.append(st_nb)
                    alt_seen.add(st_nb)
                    ac = st_nb
                if alt_path:
                    self._ball_waits.pop(m.id, None)
                    self.targets[m.id] = (src2.get(m.pos, ac), w.turn)
                    return self._finalize_path(m, alt_path, claimed)
            return None

        # Достигли seed-узла до исчерпания speed:
        # 1) Если это клетка зоны выхода 5×5 — останавливаемся ровно на ней (фаза 8 эвакуирует!).
        # 2) Если это непосещённая клетка в зоне поиска центра (зона выхода ещё не известна) — останавливаемся на ней.
        # 3) Иначе это граница (frontier) — продолжаем шагать прямо в неизвестность к центру!
        stop_here = (
            blocked_by_ball
            or (cur in exit_cells and cur != m.pos)
            or (
                not exit_cells
                and exit_cell is not None
                and cur not in w.visited
                and cur != m.pos
                and manhattan(cur, exit_cell) <= CENTER_SWEEP_RADIUS
            )
        )
        if not stop_here and len(path) < m.speed:
            last_dir = (
                (path[-1][0] - (path[-2][0] if len(path) >= 2 else m.pos[0]),
                 path[-1][1] - (path[-2][1] if len(path) >= 2 else m.pos[1]))
                if path
                else DIRS.get(m.facing, (0, -1))
            )
            while len(path) < m.speed:
                unknown_cands = [
                    nb
                    for nb in neighbors(cur)
                    if nb not in seen
                    and nb not in w.passable
                    and nb not in w.walls
                    and nb not in w.blocked
                    and nb not in danger
                    and nb not in active_traps
                    and nb not in temp_blocked
                    and nb not in self._dead_cavities
                ]
                if not unknown_cands:
                    # Не сворачиваем обратно в уже известную комнату: останавливаемся на новой
                    # клетке, чтобы открыть обзор и пометить её проходимой!
                    break
                if exit_cell is not None:
                    best_nb = min(unknown_cands, key=lambda c: (c[0] - exit_cell[0]) ** 2 + (c[1] - exit_cell[1]) ** 2)
                else:
                    # Без оценки центра продолжаем движение прямо по курсу.
                    best_nb = max(
                        unknown_cands,
                        key=lambda c: (c[0] - cur[0]) * last_dir[0] + (c[1] - cur[1]) * last_dir[1],
                    )
                last_dir = (best_nb[0] - cur[0], best_nb[1] - cur[1])
                path.append(best_nb)
                seen.add(best_nb)
                cur = best_nb
                if cur in exit_cells and cur not in self._ends:
                    # Зашли в зону выхода 5×5 впервые — останавливаемся здесь, чтобы эвакуироваться!
                    break

        return self._finalize_path(m, path, claimed)

    def _escape_ball(
        self,
        m: Mouse,
        danger: set[Cell],
        active_traps: set[Cell],
        temp_blocked: set[Cell],
    ) -> dict | None:
        """Экстренный уход с линии катящегося шара (допускает транзит через danger ради спасения)."""
        w = self.world

        def can_walk(c: Cell) -> bool:
            return c not in w.walls and c not in w.blocked and c not in active_traps and c not in temp_blocked

        tree, dist = bfs_dist(m.pos, can_walk, max_dist=m.speed)
        safe_ends = [c for c in dist if c != m.pos and c not in danger and c not in self._ends]
        if not safe_ends:
            return None
        target = min(safe_ends, key=dist.__getitem__)
        path = path_from_tree(tree, target)[: m.speed]
        if not path:
            return None
        return {"id": m.id, "path": [list(c) for c in path]}

    def _record_and_check_stuck(self, m: Mouse) -> bool:
        h = self._history.setdefault(m.id, [])
        h.append(m.pos)
        del h[:-ROOM_STUCK_WINDOW]
        if len(h) >= STUCK_WINDOW and len(set(h[-STUCK_WINDOW:])) <= 4:
            return True
        if len(h) >= ROOM_STUCK_WINDOW:
            xs = [p[0] for p in h]
            ys = [p[1] for p in h]
            if max(xs) - min(xs) <= 10 and max(ys) - min(ys) <= 10:
                return True
        return False

    def _kept_target(self, m: Mouse, dist: dict, turn: int, claimed: set[Cell]) -> Cell | None:
        """Прошлая цель разведки (используется до обнаружения центра карты)."""
        prev = self.targets.get(m.id)
        if prev is None:
            return None
        target, since = prev
        w = self.world
        still_useful = target not in w.passable or target in self._frontier
        if (
            dist.get(target, 0) > 0
            and still_useful
            and target not in claimed
            and turn - since <= TARGET_KEEP_TURNS
        ):
            return target
        del self.targets[m.id]
        return None

    # --- помощники ---
    def _exit_steps(
        self, pos: Cell, pot: dict[Cell, float], src: dict[Cell, Cell], reachable_exits: set[Cell]
    ) -> float:
        exit_cell = self._exit[0]
        if exit_cell is None:
            return UNKNOWN_EXIT_ETA
        if reachable_exits and pos in pot and src.get(pos) in reachable_exits:
            return pot[pos]
        return manhattan(pos, exit_cell) * UNKNOWN_DETOUR_FACTOR

    def _go_from_tree(
        self,
        m: Mouse,
        tree: dict[Cell, Cell | None],
        target: Cell,
        claimed: set[Cell],
        claim_radius: int = 0,
    ) -> dict | None:
        path = path_from_tree(tree, target)[: m.speed]
        cmd = self._finalize_path(m, path, claimed)
        if cmd is not None and claim_radius > 0:
            tx, ty = target
            for dx in range(-claim_radius, claim_radius + 1):
                for dy in range(-claim_radius, claim_radius + 1):
                    claimed.add((tx + dx, ty + dy))
        elif cmd is not None:
            claimed.add(target)
        return cmd

    def _finalize_path(self, m: Mouse, path: list[Cell], claimed: set[Cell]) -> dict | None:
        """Обрезает конфликтную конечную клетку, чтобы две наши мыши не спорили за одну точку."""
        while path and path[-1] in self._ends:
            path.pop()
        if not path:
            return None
        claimed.add(path[-1])
        return {"id": m.id, "path": [list(c) for c in path]}
