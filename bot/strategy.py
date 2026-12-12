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
from .profiles import StrategyProfile, get_profile, mouse_risk_adjust
from .world import DIRS, Cell, Mouse, World, neighbors

log = logging.getLogger("bot.strategy")

ROUND_TURNS = int(os.environ.get("DATS_ROUND_TURNS", "900"))
HEAL_BELOW = 75  # лечимся даже с 75 HP: любой шар (−75 HP) иначе убивает мгновенно с сыром в кармане!
LOW_HP = 50  # с таким HP и меньше мышь строго предпочитает проверенные клетки
SHELTER_COINS = 4  # с ≥4 монет (даже в поясе на 7) мышь бережём в эскорте позади сапёра
BALL_REROUTE_TTL = 16  # на сколько ходов ЖЁСТКО исключать запертый шаром проход из allowed (анти-пинг-понг)
COMMIT_RADIUS = 18  # радиус бонуса верности выбранной ветке сапёра (убирает качание между 2 ветками)
COMMIT_BONUS = 18.0
RISK_COST = 6.0  # цена непроверенной клетки для одиночной раненой мыши (проверенная = 1)
FRESH_COST = 1.8  # цена непроверенной клетки для сапёра-первопроходца
FOLLOWER_FRESH_COST = 8.0  # здоровые ведомые идут строго по trodden-следу за сапёром
WOUNDED_FRESH_COST = 40.0  # раненые/гружёные ведомые практически никогда не сходят с trodden
PELOTON_SIZE = int(os.environ.get("DATS_PELOTON_SIZE", "5"))  # 5 мышей = 1 колонна (тест), 10 = 2 колонны (финал)
ESCORT_MIN_DIST = 2  # минимальный зазор колонны за сапёром (избегаем коллизий в узком коридоре)
ESCORT_MAX_DIST = 14  # максимальная дистанция эскорта позади сапёра (под speed=8)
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
INWARD_K = float(os.environ.get("DATS_INWARD_K", "3.5"))


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Strategy:
    def __init__(self, profile: str | StrategyProfile | None = None) -> None:
        self.profile: StrategyProfile = profile if isinstance(profile, StrategyProfile) else get_profile(profile)
        self.world = World()
        self.ring = RingRunner()
        self.expedition = Expedition(
            return_done_share=self.profile.return_done_share,
            max_expedition_turns=self.profile.max_expedition_turns,
            max_recall_coins=self.profile.max_recall_coins,
        )
        self.mode = "normal"
        self.last_paths: dict[str, list[Cell]] = {}
        self.last_dash_paths: dict[str, list[Cell]] = {}
        self.want_recall = False  # recall — общее поле запроса /api/move, не команда мыши
        self.targets: dict[str, tuple[Cell, int]] = {}  # мышь -> (цель разведки/выхода, ход)
        self._frontier: set[Cell] = set()
        self._history: dict[str, list[Cell]] = {}
        self._ends: set[Cell] = set()  # конечные клетки наших мышей на этом ходу
        self._step_occ: set[tuple[int, Cell]] = set()  # занятость (шаг i, клетка) — анти-коллизия в горлышках!
        self.temp_block: dict[Cell, int] = {}  # клетка -> до какого хода не заходить (столкновения)
        self.ball_block: dict[Cell, int] = {}  # клетка частого шара -> до какого хода ЖЁСТКО исключать из allowed
        self._prev_mice: dict[str, Mouse] = {}
        self._checked_bags: dict[str, set[Cell]] = {}  # мышь -> мешки, на которых уже стояли и не взяли
        self._ignored_frontiers: dict[Cell, int] = {}  # клетка границы -> до какого хода игнорировать (анти-цикл)
        self._dead_cavities: set[Cell] = set()  # замкнутые неизвестные полости <25 клеток (никогда не станут больше)
        self._turned_last: set[str] = set()  # мыши, стоявшие в повороте на прошлом ходу
        self._ball_block_hits: dict[Cell, tuple[int, int]] = {}  # клетка шара -> (сколько раз мешала, последний ход)
        self._sappers: dict[int, str] = {}  # номер колонны -> id текущего сапёра (гистерезис ротации)
        self._sapper_seed: dict[int, Cell] = {}  # номер колонны -> прошлая ветка границы (бонус верности курсу)
        self._sheltered_last: set[str] = set()  # раненые/гружёные ведомые в укрытии на trodden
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
            self._ball_block_hits.clear()
            self.ball_block.clear()
            self._sappers.clear()
            self._sapper_seed.clear()
            self._sheltered_last.clear()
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
                    if steps >= 2:
                        for c in path[: steps - 1]:
                            w.trodden.add(c)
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
                        if steps >= 2:
                            for c in tp_path[: steps - 1]:
                                w.trodden.add(c)
                        w.mark_trap(tp_path[min(steps, len(tp_path)) - 1], w.turn - 1)
                continue
            if path and 0 <= steps <= len(path) and (int(mv.get("requested", -1)) == len(path) or steps >= 1):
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
            elif mid in self.last_dash_paths and steps >= 1:
                dp = self.last_dash_paths[mid]
                if int(mv.get("requested", -1)) == len(dp):
                    walked = dp[:steps]
                    w.add_passable(walked)
                    for c in walked:
                        w.trodden.add(c)
            if not path or steps >= len(path) or reason not in ("spawn", "wall"):
                continue
            if int(mv.get("requested", -1)) != len(path):
                continue
            bad = path[steps]
            if reason == "spawn":
                # Не замуровываем выход из СОБСТВЕННОГО спавна, когда мышь пытается шагнуть ОБРАТНО
                # в сторону нашего спавна, пока внутри ещё есть союзники (баг Exp #1 в 18518)!
                prev_m = self._prev_mice.get(mid)
                cur_m = next((m for m in w.mice if m.id == mid), None)
                prev_c = (
                    path[steps - 1]
                    if steps > 0
                    else (prev_m.pos if prev_m is not None else (cur_m.pos if cur_m is not None else None))
                )
                sp = w.spawn_points[-1] if w.spawn_points else None
                stepping_into_own_spawn = (
                    sp is not None
                    and prev_c is not None
                    and manhattan(bad, sp) <= 8
                    and manhattan(bad, sp) < manhattan(prev_c, sp)
                    and any(m.id != mid and manhattan(m.pos, sp) <= 5 for m in w.mice)
                )
                if stepping_into_own_spawn:
                    self.temp_block[bad] = w.turn + 2
                else:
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
        prefer_center: Cell | None = None,
    ) -> list[tuple[float, Cell]]:
        """Формируем seed-веса для multi_source_dijkstra с дисконтированием Бургарда и верностью ветке."""
        w = self.world
        seeds: list[tuple[float, Cell]] = []
        pen = penalized_centers or []

        def spread_pen(f: Cell) -> float:
            total = 0.0
            fx, fy = f
            for px, py in pen:
                d = abs(fx - px) + abs(fy - py)
                if d < SPREAD_RADIUS:
                    total += SPREAD_PENALTY * (1.0 - d / SPREAD_RADIUS)
            if prefer_center is not None:
                dc = abs(fx - prefer_center[0]) + abs(fy - prefer_center[1])
                if dc < COMMIT_RADIUS:
                    total -= COMMIT_BONUS * (1.0 - dc / COMMIT_RADIUS)
            return total

        if reachable_exits:
            for ec in reachable_exits:
                seeds.append((0.0, ec))
            ex, ey = exit_cell if exit_cell is not None else next(iter(reachable_exits))
            for f in usable_fr:
                seeds.append((self.profile.inward_k * math.hypot(f[0] - ex, f[1] - ey) + 5.0 + spread_pen(f), f))
        elif exit_cell is not None:
            ex, ey = exit_cell
            for f in usable_fr:
                seeds.append((self.profile.inward_k * math.hypot(f[0] - ex, f[1] - ey) + spread_pen(f), f))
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
        seeds = self._make_seeds(
            exit_cell, allowed, usable_fr, reachable_exits, prefer_center=self._sapper_seed.get(0)
        )

        q_healthy = {m.pos for m in w.mice if m.hp > LOW_HP} or {m.pos for m in w.mice}
        q_wounded = {m.pos for m in w.mice if m.hp <= LOW_HP}
        healthy = multi_source_dijkstra(
            seeds,
            allowed,
            trodden,
            trap_all,
            fresh_cost=self.profile.fresh_cost,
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
                fresh_cost=self.profile.risk_cost,
                trap_cost=TRAP_COOLDOWN_COST,
                query_cells=q_wounded,
                soft_danger=soft_danger,
            )
            if need_wounded
            else None
        )
        return usable_fr, healthy, wounded

    def _pick_sapper(
        self, g_idx: int, grp: list[Mouse], pot: dict[Cell, float]
    ) -> Mouse:
        """Выбираем одного «сапёра»-первопроходца для колонны с автоматической ротацией.

        Приоритет:
        1) Мышь, способная пережить скрытый люк (hp > 50, либо сыр, либо кепка).
        2) Не полный карман монет (гружёную 5/5 монетами мышь бережём на trodden!).
        3) Меньше монет, больше HP/сыра/кепки и ближе к границе (с гистерезисом текущего сапёра).
        """
        prev_id = self._sappers.get(g_idx)

        def score(m: Mouse) -> tuple[int, int, float]:
            can_tank_trap = 1 if (m.hp > LOW_HP or m.cheese > 0 or m.has_cap) else 0
            not_loaded = 1 if (m.coins < m.coin_capacity and m.coins < self.profile.shelter_coins) else 0
            dist_front = pot.get(m.pos, 9999.0)
            keep_bonus = 60.0 if (m.id == prev_id and can_tank_trap and not_loaded) else 0.0
            val = (
                -m.coins * 35.0
                + m.hp * 0.6
                + m.cheese * 30.0
                + (40.0 if m.has_cap else 0.0)
                - dist_front * 0.8
                + keep_bonus
            )
            return (can_tank_trap, not_loaded, val)

        best = max(grp, key=score)
        self._sappers[g_idx] = best.id
        return best

    def _build_coordinated_fields(
        self,
        exit_cell: Cell | None,
        allowed: set[Cell],
        trodden: set[Cell],
        trap_all: set[Cell],
        usable_fr: list[Cell],
        soft_danger: set[Cell],
        enemy_zone: set[Cell],
        reachable_exits: set[Cell],
        base_healthy: tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]],
        base_wounded: tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]] | None,
    ) -> tuple[
        dict[str, tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]]],
        set[str],
        set[str],
        dict[str, Cell],
    ]:
        """Колонна с ротацией сапёра (Peloton Convoy) + Бургард между колоннами (на финале из 10 мышей).

        * При отряде ≤6 мышей (тест: 5 мышей) — ОДНА единая колонна: 1 сапёр (100 HP, минимум монет)
          пробивает неизвестные клетки, остальные 4 мыши идут строго по его проверенному trodden-следу!
          Как только сапёр ловит люк (≤50 HP, 0 сыра) или набивает полный карман — роль мгновенно
          переходит следующей здоровой мыши, а раненый/гружёный уходит в безопасный эскорт на trodden.
        * При отряде 7–10 мышей (финал: 10 мышей) — ДВЕ самодостаточные колонны по 4–5 мышей,
          разведённые по разным веткам плавным дисконтированием Бургарда.
        * Когда проход до зоны выхода 5×5 открыт (reachable_exits) — все идут напрямую на эвакуацию.
        """
        w = self.world
        out: dict[str, tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]]] = {}
        sapper_ids: set[str] = set()
        sheltered_ids: set[str] = set()
        sapper_pos_map: dict[str, Cell] = {}

        if reachable_exits or len(w.mice) <= 1:
            for m in w.mice:
                out[m.id] = base_wounded if (m.hp <= LOW_HP and base_wounded is not None) else base_healthy
                if not reachable_exits:
                    sapper_ids.add(m.id)
            return out, sapper_ids, sheltered_ids, sapper_pos_map

        stable = sorted(w.mice, key=lambda m: m.id)
        peloton_size = self.profile.peloton_size
        if len(stable) <= peloton_size + 1:
            pelotons = [stable]
        else:
            n_pel = max(2, (len(stable) + peloton_size - 1) // peloton_size)
            pelotons = [stable[i::n_pel] for i in range(n_pel)]

        taken_seeds: list[Cell] = []
        taken_set: set[Cell] = set()
        trodden_allowed = trodden & allowed

        for g_idx, grp in enumerate(pelotons):
            if g_idx == 0:
                pel_sapper_field = base_healthy
            else:
                pel_seeds = self._make_seeds(
                    exit_cell,
                    allowed,
                    usable_fr,
                    reachable_exits,
                    penalized_centers=taken_seeds,
                    prefer_center=self._sapper_seed.get(g_idx),
                )
                pel_sapper_field = multi_source_dijkstra(
                    pel_seeds,
                    allowed,
                    trodden,
                    trap_all,
                    fresh_cost=self.profile.fresh_cost,
                    trap_cost=TRAP_COOLDOWN_COST,
                    query_cells={m.pos for m in grp},
                    soft_danger=soft_danger,
                )

            sapper = self._pick_sapper(g_idx, grp, pel_sapper_field[0])
            sapper_ids.add(sapper.id)
            sapper_healthy = sapper.hp > LOW_HP or sapper.cheese > 0 or sapper.has_cap
            if sapper.hp <= LOW_HP and g_idx == 0 and base_wounded is not None:
                out[sapper.id] = base_wounded
            else:
                out[sapper.id] = pel_sapper_field

            # Запоминаем выбранную ветку сапёра (для бонуса верности курсу и разведения 2-й колонны).
            s_seed = out[sapper.id][2].get(sapper.pos)
            if s_seed is not None:
                self._sapper_seed[g_idx] = s_seed
                if s_seed not in taken_set:
                    taken_set.add(s_seed)
                    taken_seeds.append(s_seed)

            followers = [m for m in grp if m.id != sapper.id]
            for fm in followers:
                sapper_pos_map[fm.id] = sapper.pos

            sheltered_fol = [
                fm
                for fm in followers
                if (fm.hp <= LOW_HP and fm.cheese == 0)
                or (sapper_healthy and (fm.coins >= fm.coin_capacity or fm.coins >= self.profile.shelter_coins))
            ]
            healthy_fol = [fm for fm in followers if fm not in sheltered_fol]

            # Здоровые ведомые идут строго в хвост сапёру по его trodden-следу (не к чужой границе!),
            # чтобы не уходить в 40-клеточные обратные петли (кейс t=566..575 в 18520).
            if healthy_fol:
                sx, sy = sapper.pos
                fol_seeds: list[tuple[float, Cell]] = []
                if sapper.pos in allowed:
                    fol_seeds.append((0.0, sapper.pos))
                elif trodden_allowed:
                    nearest_tr = min(trodden_allowed, key=lambda c: abs(c[0] - sx) + abs(c[1] - sy))
                    fol_seeds.append((0.0, nearest_tr))
                if fol_seeds:
                    fol_field = multi_source_dijkstra(
                        fol_seeds,
                        allowed,
                        trodden,
                        trap_all,
                        fresh_cost=self.profile.follower_fresh_cost,
                        trap_cost=TRAP_COOLDOWN_COST,
                        query_cells={fm.pos for fm in healthy_fol},
                        soft_danger=soft_danger,
                    )
                    for fm in healthy_fol:
                        if fm.pos in fol_field[0]:
                            out[fm.id] = fol_field
                        else:
                            # После телепорта в другую компоненту — идём самостоятельно по глобальному полю.
                            out[fm.id] = pel_sapper_field
                            sapper_ids.add(fm.id)
                            sapper_pos_map.pop(fm.id, None)
                else:
                    for fm in healthy_fol:
                        out[fm.id] = pel_sapper_field
                        sapper_ids.add(fm.id)
                        sapper_pos_map.pop(fm.id, None)

            # Раненые (≤50 HP, 0 сыра) и гружёные (≥4 монет) держатся в безопасном эскорте на trodden!
            if sheltered_fol:
                sx, sy = sapper.pos
                enemy_cells = {
                    (int(e["position"][0]), int(e["position"][1]))
                    for e in w.enemies
                    if e.get("position") is not None
                }
                escort_allowed = allowed - enemy_cells
                escort_seeds: list[tuple[float, Cell]] = []
                max_escort_d = ESCORT_MAX_DIST + 10 if enemy_zone else ESCORT_MAX_DIST
                for c in trodden_allowed:
                    if c in enemy_cells:
                        continue
                    d = abs(c[0] - sx) + abs(c[1] - sy)
                    if ESCORT_MIN_DIST <= d <= max_escort_d:
                        # Предпочитаем ~4 клетки позади сапёра и строго ВНЕ зоны рывка врага!
                        en_pen = 400.0 if c in enemy_zone else 0.0
                        escort_seeds.append((abs(d - 4) * 1.5 + d * 0.2 + en_pen, c))
                if not escort_seeds:
                    safe_tr = [c for c in trodden_allowed if c not in enemy_cells]
                    if safe_tr:
                        nearest_tr = min(safe_tr, key=lambda c: abs(c[0] - sx) + abs(c[1] - sy))
                        escort_seeds.append((0.0, nearest_tr))
                    elif sapper.pos in escort_allowed:
                        escort_seeds.append((0.0, sapper.pos))
                if escort_seeds:
                    escort_field = multi_source_dijkstra(
                        escort_seeds,
                        escort_allowed,
                        trodden,
                        trap_all,
                        fresh_cost=self.profile.wounded_fresh_cost,
                        trap_cost=TRAP_COOLDOWN_COST,
                        query_cells={fm.pos for fm in sheltered_fol},
                        soft_danger=soft_danger | enemy_zone,
                    )
                    for fm in sheltered_fol:
                        if fm.pos in escort_field[0]:
                            out[fm.id] = escort_field
                            sheltered_ids.add(fm.id)
                        else:
                            # Ведомый оторван от сапёра (после телепорта — разные компоненты связности):
                            # отвязываем от недостижимого сапёра и ведём по глобальному осторожному полю!
                            out[fm.id] = base_wounded if base_wounded is not None else pel_sapper_field
                            sapper_ids.add(fm.id)
                            sapper_pos_map.pop(fm.id, None)
                else:
                    for fm in sheltered_fol:
                        out[fm.id] = base_wounded if base_wounded is not None else pel_sapper_field
                        sapper_ids.add(fm.id)
                        sapper_pos_map.pop(fm.id, None)

        return out, sapper_ids, sheltered_ids, sapper_pos_map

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

        danger = w.ball_danger(horizon=1)
        danger_next = w.ball_danger(horizon=2)
        active_traps = {c for c in w.traps if w.trap_active(c)}
        trap_all = set(w.traps)
        trodden = w.trodden - trap_all
        ball_blocked = {c for c, until in self.ball_block.items() if until >= w.turn}
        temp_blocked = {c for c, until in self.temp_block.items() if until >= w.turn} | ball_blocked
        soft_danger = danger | temp_blocked
        # При 8-ходовом иммунитете после спавна не тратим время на обход врагов, пока все мыши неуязвимы!
        all_immune = bool(w.mice) and all(m.immunity_turns > 0 for m in w.mice)
        enemy_zone = set() if all_immune else enemy_danger_zone(w)

        def safe(c: Cell) -> bool:
            return w.is_free(c) and c not in danger and c not in active_traps

        exit_cell = w.guess_exit()
        exit_cells = w.exit_cells()
        # ЖЁСТКО исключаем ball_blocked (частые шары после MAX_BALL_WAIT) из allowed,
        # чтобы отряд реально уходил в обход, а не пинг-понгил 25 ходов у одной линии шара (баг 18521 t=295..320)!
        # Если исключение отрезает ВСЕ границы/выходы (единственный узкий проход), мягко откатываемся.
        def _build_allowed() -> tuple[set[Cell], set[Cell]]:
            base = w.passable - w.walls - w.blocked - active_traps
            if w.exit_zone_confirmed:
                for ec in exit_cells:
                    if ec not in w.walls and ec not in w.blocked and ec not in active_traps:
                        base.add(ec)
            elif w.exit is not None and w.exit not in w.walls and w.exit not in active_traps:
                base.add(w.exit)
            if ball_blocked:
                al_no_ball = self._reachable_allowed(base - ball_blocked)
                if (self._frontier & al_no_ball) or (exit_cells & al_no_ball):
                    return al_no_ball, exit_cells & al_no_ball
            al = self._reachable_allowed(base)
            return al, exit_cells & al

        # Предохранитель от запирания в своём спавне: если мышь в первые 25 ходов похода всё ещё у спавна,
        # принудительно снимаем любые ошибочные пометки w.blocked вокруг неё (фикс гибели в Exp #1 18518).
        if w.spawn_points and self.expedition.number > 0:
            age = w.turn - self.expedition.start_turn
            if 5 <= age <= 25:
                sp = w.spawn_points[-1]
                for m in w.mice:
                    if manhattan(m.pos, sp) <= 10:
                        w.blocked -= {c for c in w.blocked if manhattan(c, m.pos) <= 8}

        allowed, reachable_exits = _build_allowed()

        # Проверяем, не зациклилась ли какая-то мышь в одной комнате (2–4-ходовый цикл или ≥16 ходов в ≤10×10).
        # Мыши, намеренно стоящие в безопасном эскорте за сапёром, не считаются застрявшими.
        for m in w.mice:
            if m.id in self._sheltered_last:
                continue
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

        mouse_fields, sapper_ids, sheltered_ids, sapper_pos_map = self._build_coordinated_fields(
            exit_cell,
            allowed,
            trodden,
            trap_all,
            usable_fr,
            soft_danger,
            enemy_zone,
            reachable_exits,
            healthy_field,
            wounded_field,
        )
        self._sheltered_last = sheltered_ids
        self._ball_block_hits = {
            k: v for k, v in self._ball_block_hits.items() if w.turn - v[1] <= BALL_REROUTE_TTL + 4
        }

        runner = self.ring.pick(w) if self.mode == "ring" else None
        self.want_recall = bool(self.expedition.recall_now and runner is None)

        # Сначала планируем скоординированные атаки отряда (в нормальном режиме).
        attack_cmds: dict[str, dict] = {}
        if self.mode == "normal":
            attack_cmds = plan_attacks(w, w.mice, danger, aggression=self.profile.combat_aggression)

        self._ends = set()
        self._step_occ = set()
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
                if m.hp <= self.profile.heal_below and m.cheese > 0:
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
                m_enemy_zone = set() if m.immunity_turns > 0 else enemy_zone
                cmd = self._decide_mouse(
                    m, field, danger, active_traps, trap_all, temp_blocked, m_enemy_zone, claimed, eta[m.id],
                    allowed, trodden, usable_fr, exit_cells, reachable_exits,
                    is_sapper=(m.id in sapper_ids),
                    is_sheltered=(m.id in sheltered_ids),
                    sapper_pos=sapper_pos_map.get(m.id),
                    danger_next=danger_next,
                )
            if cmd:
                if cmd.get("path"):
                    for step_idx, pt in enumerate(cmd["path"]):
                        self._step_occ.add((step_idx, tuple(pt)))
                    self._ends.add(tuple(cmd["path"][-1]))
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
        is_sapper: bool = True,
        is_sheltered: bool = False,
        sapper_pos: Cell | None = None,
        danger_next: set[Cell] | None = None,
    ) -> dict | None:
        w = self.world
        pot, nxt, src = field
        exit_cell = self._exit[0]

        turns_left = ROUND_TURNS - w.turn
        pf = self.profile
        if is_sheltered:
            fresh = pf.wounded_fresh_cost
        elif not is_sapper and not reachable_exits:
            fresh = pf.follower_fresh_cost
        else:
            fresh = pf.risk_cost if m.hp <= LOW_HP else pf.fresh_cost
        fresh_mult, detour_mult = mouse_risk_adjust(pf, m)
        fresh *= fresh_mult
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
        max_local = max(LOCAL_LOOT_RADIUS * min(fresh, 6.0), 50.0)
        local_tree, local_dist = dijkstra_dist(m.pos, passable, local_cost, max_cost=max_local)

        going_home = (
            self.expedition.returning
            or m.coins >= m.coin_capacity
            or (m.coins > 0 and turns_left < eta + pf.exit_margin)
            or (m.coins >= 2 and m.hp <= LOW_HP and m.cheese == 0)
        )
        tight_home = m.coins > 0 and turns_left < eta + pf.exit_margin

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
            best_loot = self._pick_loot(
                m, local_dist, pot, going_home, claimed, detour_mult=detour_mult, danger_next=danger_next
            )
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
                is_sapper=is_sapper, is_sheltered=is_sheltered, sapper_pos=sapper_pos,
            )
            if cmd is not None:
                return cmd

        # 3б. Если ведомый (раненый, гружёный или здоровый вплотную к сапёру) уже на позиции позади сапёра:
        #   - если в зоне рывка врага (enemy_zone) и укрытый — НЕМЕДЛЕННО отступаем по trodden!
        #   - иначе НЕ проваливаемся в шаги по неизвестности: прикрываем тыл обзором 360°.
        near_sapper = sapper_pos is not None and manhattan(m.pos, sapper_pos) <= ESCORT_MAX_DIST + 4
        hold_behind_sapper = (
            (is_sheltered and near_sapper)
            or (not is_sapper and sapper_pos is not None and manhattan(m.pos, sapper_pos) <= 4)
        )
        if hold_behind_sapper and not reachable_exits and m.pos not in danger and m.pos not in active_traps:
            if m.pos in enemy_zone:
                enemy_cells = {
                    (int(e["position"][0]), int(e["position"][1]))
                    for e in w.enemies
                    if e.get("position") is not None
                }
                safe_retreats = [
                    c
                    for c in local_tree
                    if c != m.pos
                    and c in trodden
                    and c not in enemy_zone
                    and c not in danger
                    and c not in self._ends
                    and not (enemy_cells and any(pt in enemy_cells for pt in path_from_tree(local_tree, c)))
                ]
                if safe_retreats:
                    target = min(safe_retreats, key=local_dist.__getitem__)
                    cmd = self._go_from_tree(m, local_tree, target, claimed)
                    if cmd is not None:
                        return cmd
            from .world import VEC_TO_DIR

            if sapper_pos is not None:
                dx = m.pos[0] - sapper_pos[0]
                dy = m.pos[1] - sapper_pos[1]
                if abs(dx) >= abs(dy) and dx != 0:
                    back_dir = VEC_TO_DIR.get((1 if dx > 0 else -1, 0), m.facing)
                elif dy != 0:
                    back_dir = VEC_TO_DIR.get((0, 1 if dy > 0 else -1), m.facing)
                else:
                    back_dir = m.facing
            else:
                back_dir = m.facing
            return {"id": m.id, "facing": back_dir}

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
        detour_mult: float = 1.0,
        danger_next: set[Cell] | None = None,
    ) -> Cell | None:
        """Выбираем самую выгодную добычу по отношению ценность / реальный крюк."""
        w = self.world
        pf = self.profile
        detour_mult *= pf.home_detour_scale if going_home else pf.loot_detour_scale
        base_pot = pot.get(m.pos)
        needs_gear = not (m.has_boots and m.has_belt and m.has_cap and m.has_armor)

        best_cell: Cell | None = None
        best_score = 0.0

        def evaluate(c: Cell, val: float, max_detour: float) -> None:
            nonlocal best_cell, best_score
            if val <= 0 or c in claimed or (danger_next is not None and c in danger_next):
                return
            d = local_dist.get(c)
            if d is None or d <= 0:
                return
            if base_pot is not None and c in pot:
                detour = d + pot[c] - base_pot
            else:
                detour = d
            if detour > max_detour * detour_mult:
                return
            score = val / (2.5 + max(0.0, detour))
            if score > best_score:
                best_score = score
                best_cell = c

        if m.coins < m.coin_capacity:
            coin_det = 16.0 if going_home else 28.0
            for c, amt in w.coins.items():
                take = min(amt, m.coin_capacity - m.coins)
                evaluate(c, take * 15.0, coin_det)

        checked = self._checked_bags.get(m.id, set())
        for c, kind in w.items.items():
            if kind == "bags":
                if c in checked:
                    continue
                if m.coins < m.coin_capacity:
                    evaluate(c, 15.0, 10.0 if going_home else 22.0)
                elif needs_gear and not going_home:
                    evaluate(c, 10.0, 14.0)
            else:
                have = (
                    (kind == "boots" and m.has_boots)
                    or (kind == "belts" and m.has_belt)
                    or (kind == "armors" and m.has_armor)
                    or (kind == "caps" and m.has_cap)
                )
                if not have:
                    # Кепка спасает от люков и шаров, сапоги дают +40% скорости до центра!
                    if kind == "caps":
                        val, det = 36.0, (20.0 if going_home else 28.0)
                    elif kind == "boots":
                        val, det = 26.0, (16.0 if going_home else 26.0)
                    elif kind == "belts":
                        val, det = 22.0 * pf.belt_value_mult, (12.0 if going_home else 24.0)
                    else:
                        val, det = 20.0, (12.0 if going_home else 22.0)
                    evaluate(c, val, det)

        if m.cheese < m.cheese_capacity:
            # 1 сыр = +1 пережитый люк! В 18518 выживали только мыши с сыром — даём ему высший приоритет!
            if m.hp <= pf.heal_below:
                ch_val = 45.0
                ch_det = 46.0  # допускаем даже 1 свежий шаг до сыра ради спасения раненой мыши
            elif m.cheese == 0:
                ch_val = 28.0
                ch_det = 20.0 if going_home else 28.0
            else:
                ch_val = 20.0
                ch_det = 14.0 if going_home else 22.0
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
        is_sapper: bool = True,
        is_sheltered: bool = False,
        sapper_pos: Cell | None = None,
        danger_next: set[Cell] | None = None,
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
        near_sapper = sapper_pos is not None and manhattan(m.pos, sapper_pos) <= ESCORT_MAX_DIST + 4
        strict_trodden = (
            is_sheltered
            and near_sapper
            and not reachable_exits
            and m.hp <= LOW_HP
            and m.cheese == 0
            and m.pos in trodden
        )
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
            if strict_trodden and step not in trodden and step not in exit_cells:
                # Раненая ведомая мышь на trodden не сходит на непроверенные клетки (защита от 2-го люка).
                break
            if is_sheltered and not reachable_exits and sapper_pos is not None and step == sapper_pos and m.pos not in danger:
                # Укрытый ведомый не наступает прямо на клетку сапёра — держит безопасный зазор.
                break
            path.append(step)
            seen.add(step)
            cur = step

        # Анти-цикл для отскока с линии шара (кейс t=504..507 в 18520): если мышь снова и снова
        # оказывается на danger и вынуждена отскакивать назад — ЖЁСТКО блокируем эту линию в ball_block.
        if m.pos in danger:
            prev_cnt, prev_turn = self._ball_block_hits.get(m.pos, (0, -100))
            hits = (prev_cnt + 1) if (w.turn - prev_turn <= self.profile.ball_reroute_ttl) else 1
            self._ball_block_hits[m.pos] = (hits, w.turn)
            if hits >= self.profile.max_ball_wait:
                until = w.turn + self.profile.ball_reroute_ttl
                self.ball_block[m.pos] = until
                for nb in neighbors(m.pos):
                    if nb in danger:
                        self.ball_block[nb] = until

        if blocked_by_ball and blocked_step is not None and blocked_step in danger and 0 < len(path) <= 2:
            prev_cnt, prev_turn = self._ball_block_hits.get(blocked_step, (0, -100))
            hits = (prev_cnt + 1) if (w.turn - prev_turn <= self.profile.ball_reroute_ttl) else 1
            self._ball_block_hits[blocked_step] = (hits, w.turn)
            if hits > self.profile.max_ball_wait:
                until = w.turn + self.profile.ball_reroute_ttl
                self.ball_block[blocked_step] = until
                for nb in neighbors(blocked_step):
                    if nb in danger:
                        self.ball_block[nb] = until

        # Если мы уже вплотную к линии шара и стоим в безопасности:
        # ждём не больше MAX_BALL_WAIT (2) раз на этой линии шара; если короткий шар держит проход
        # постоянно — ЖЁСТКО блокируем клетку в ball_block на BALL_REROUTE_TTL ходов и идём в обход!
        if blocked_by_ball and not path and m.pos not in danger and blocked_step is not None:
            prev_cnt, prev_turn = self._ball_block_hits.get(blocked_step, (0, -100))
            waits = (prev_cnt + 1) if (w.turn - prev_turn <= self.profile.ball_reroute_ttl) else 1
            self._ball_block_hits[blocked_step] = (waits, w.turn)
            if waits <= self.profile.max_ball_wait:
                face = VEC_TO_DIR.get((blocked_step[0] - m.pos[0], blocked_step[1] - m.pos[1]), m.facing)
                return {"id": m.id, "facing": face}
            # Превышен лимит ожидания: ЖЁСТКО исключаем проход из allowed на 16 ходов (анти-пинг-понг!).
            until = w.turn + self.profile.ball_reroute_ttl
            self.ball_block[blocked_step] = until
            for nb in neighbors(blocked_step):
                if nb in danger:
                    self.ball_block[nb] = until
            hard_allowed = allowed - danger - temp_blocked - {blocked_step}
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
                    self.targets[m.id] = (src2.get(m.pos, ac), w.turn)
                    return self._finalize_path(m, alt_path, claimed)
            return None

        # Достигли seed-узла до исчерпания speed:
        # 1) Если это клетка зоны выхода 5×5 — останавливаемся ровно на ней (фаза 8 эвакуирует!).
        # 2) Если это непосещённая клетка в зоне поиска центра (зона выхода ещё не известна) — останавливаемся на ней.
        # 3) Шагать в неизвестность (unknown_cands) разрешено только сапёру (или если ведомый здоров и далеко от сапёра).
        allow_unknown = (
            bool(reachable_exits)
            or is_sapper
            or (not is_sheltered and (sapper_pos is None or manhattan(m.pos, sapper_pos) > 12))
        )
        stop_here = (
            blocked_by_ball
            or not allow_unknown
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
        """Обрезает пошаговые и конечные коллизии, чтобы две наши мыши не замирали на одном шаге."""
        p = list(path)
        for idx, c in enumerate(p):
            if (idx, c) in self._step_occ:
                p = p[:idx]
                break
        while p and p[-1] in self._ends:
            p.pop()
        if not p:
            return None
        claimed.add(p[-1])
        return {"id": m.id, "path": [list(c) for c in p]}
