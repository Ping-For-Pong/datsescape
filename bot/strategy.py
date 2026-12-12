"""Стратегия «Кольцевой каток»: плотная стая охотится на внешнем кольце.

1. Семь мышей держатся группой и фокусируют доступных врагов.
2. Раненые лечатся сыром; стая не уходит глубоко в лабиринт за монетами.
3. Подбираем рядом лежащие сыр, броню, сапоги и мешки, монеты — только без крюка.
4. Не отзываем отряд без крайней необходимости; одиночную раненую мышь можно отозвать.
"""
from __future__ import annotations

import json
import logging
import math
import os
from collections import deque
from pathlib import Path

from .combat import _in_fov_halfplane, defense_command, plan_attacks, plan_chase
from .expedition import Expedition
from .modes import RingRunner, ball_hunt, read_mode
from .pathfinding import bfs_dist, dijkstra_dist, multi_source_dijkstra, path_from_tree
from .world import DIRS, VEC_TO_DIR, Cell, Mouse, World, cell, neighbors

log = logging.getLogger("bot.strategy")

ROUND_TURNS = int(os.environ.get("DATS_ROUND_TURNS", "900"))
HEAL_BELOW = 60  # лечимся, если есть сыр: 50 HP убивает любой люк
LOW_HP = 50
LOW_COMBAT_HP = 45  # с таким HP и меньше (без брони) выходим из драки, ищем сыр и держимся проверенных клеток
FRESH_COST = 1.4  # слегка предпочитаем проверенные клетки, но не боимся идти вперёд
RISK_COST = 2.1  # < INWARD_K * 0.707 (2.26): раненая мышь тянется к проверенным путям, но всегда идёт к центру!
TRAP_COOLDOWN_COST = 25.0
BALL_SOFT_COST = 18.0
MAX_BALL_WAIT = 3  # покрывает полный 3-ходовый цикл короткого шара, потом жёстко обходим
BALL_REROUTE_TTL = 20  # на сколько ходов жёстко закрывать наглухо перекрытый шаром проход
ENEMY_MEMORY_TTL = 8  # сколько ходов помним врага, скрывшегося за углом
CAVITY_MIN_UNKNOWN = 20  # отсекаем мелкие замкнутые теневые карманы
LOCAL_LOOT_RADIUS = 18
CENTER_SWEEP_RADIUS = 25
SPAWN_CLEAR_RADIUS = 30
STUCK_WINDOW = 8
IGNORED_FRONTIER_TTL = 20
EXIT_MARGIN = 15
UNKNOWN_EXIT_ETA = 40.0
INWARD_K = float(os.environ.get("DATS_INWARD_K", "3.2"))
RING_PATROL = os.environ.get("DATS_RING_PATROL", "1") != "0"
RING_TARGET_DEPTH = 18.0
BRANCH_LOYALTY_BONUS = 28.0  # не бросаем открытую ветку перед носом ради разворота назад без явного выигрыша
BRANCH_LOYALTY_TTL = 20
BRANCH_NEAR_RADIUS = 4


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Strategy:
    def __init__(self) -> None:
        self.world = World()
        self.ring = RingRunner()
        self.expedition = Expedition()
        self.mode = "ring"
        self._ring_dir: int = 1
        self._ring_flip_turn: int = -100
        self.last_paths: dict[str, list[Cell]] = {}
        self.last_dash_paths: dict[str, list[Cell]] = {}
        self.want_recall = False
        self.targets: dict[str, tuple[Cell, int]] = {}
        self.temp_block: dict[Cell, int] = {}
        self._frontier: set[Cell] = set()
        self._ends: set[Cell] = set()
        self._step_occ: set[tuple[int, Cell]] = set()
        self._prev_mice: dict[str, Mouse] = {}
        self._checked_bags: dict[str, set[Cell]] = {}
        self._history: dict[str, list[Cell]] = {}
        self._ignored_frontiers: dict[Cell, int] = {}
        self._dead_cavities: set[Cell] = set()
        self._turned_last: set[str] = set()
        self._ball_waits: dict[str, tuple[Cell, int]] = {}
        # Память о недавно увиденных врагах: eid -> (pos, facing, hp, coins, imm, seen_turn)
        self._enemy_mem: dict[str, tuple[Cell, str, float, int, int, int]] = {}
        self._stats_round: str | None = None
        self.stats = {"evacuated": 0, "coins": 0, "dead": 0, "coins_lost": 0, "attacks": 0, "kills_est": 0}

    # --- восстановление памяти после перезапуска ---
    def warm_start(self, record_file: Path, round_id: str, before_turn: int) -> int:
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
        w = self.world
        near = {c for c in w.blocked if abs(c[0] - spawn[0]) + abs(c[1] - spawn[1]) <= SPAWN_CLEAR_RADIUS}
        if near:
            w.blocked -= near
        self.temp_block.clear()
        self.targets.clear()

    # --- обучение из ответов сервера ---
    def _log_departures(self, arena: dict) -> None:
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
            self._enemy_mem.clear()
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
                evac_pos = (
                    (int(mv["position"][0]), int(mv["position"][1]))
                    if mv.get("position") is not None
                    else (self.last_paths[mid][-1] if self.last_paths.get(mid) else m.pos)
                )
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
                    elif w.exit is not None and max(abs(evac_pos[0] - w.exit[0]), abs(evac_pos[1] - w.exit[1])) <= 4:
                        w.exit_zone.add(evac_pos)
                log.info(
                    "ЭВАКУАЦИЯ: мышь %s сдала %d монет (+%d очков) в %s",
                    mid[:8], m.coins, 15 * m.coins + 1, evac_pos,
                )
        self._prev_mice = now

    def learn_from_moves(self, arena: dict) -> None:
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
                continue
            path = self.last_paths.get(mid)
            steps = int(mv.get("steps", 0) or 0)
            if reason == "trap" and mv.get("position") is not None:
                w.mark_trap((int(mv["position"][0]), int(mv["position"][1])), w.turn - 1)
                if path and int(mv.get("requested", -1)) == len(path) and steps >= 1:
                    w.add_passable(path[:steps])
                continue
            if reason == "teleport":
                if steps == 0:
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
                    w.add_passable(walked)
                    w.trodden.update(walked)
                if reason == "collision" and steps < len(path):
                    self.temp_block[path[steps]] = w.turn + 2
                if steps < len(path) and reason in ("spawn", "wall"):
                    bad = path[steps]
                    if reason == "spawn":
                        sp = w.spawn_points[-1] if w.spawn_points else None
                        prev_m = self._prev_mice.get(mid)
                        stepping_inward_to_spawn = (
                            sp is not None
                            and prev_m is not None
                            and manhattan(bad, sp) < manhattan(prev_m.pos, sp)
                        )
                        own_spawn_exit = (
                            sp is not None
                            and (w.turn - self.expedition.start_turn) <= 10
                            and manhattan(bad, sp) <= 4
                            and (stepping_inward_to_spawn or prev_m is None)
                            and any(manhattan(m.pos, sp) <= 2 for m in w.mice)
                        )
                        if own_spawn_exit:
                            # Пока союзники ещё выходят из нашего спавна — не замуровываем выход навсегда!
                            self.temp_block[bad] = w.turn + 2
                        else:
                            w.blocked.add(bad)
                    else:
                        w.add_wall(bad)

    def _update_enemy_memory(self) -> list[tuple[Cell, str, float, int, int]]:
        """Обновляем память о врагах и возвращаем актуальный список целей для охоты."""
        w = self.world
        turn = w.turn
        visible_cells = {c for c in w.passable if any(abs(c[0] - m.pos[0]) + abs(c[1] - m.pos[1]) <= 6 for m in w.mice)}
        seen_ids: set[str] = set()
        for e in w.enemies:
            if e.get("position") is None:
                continue
            eid = str(e.get("id"))
            seen_ids.add(eid)
            ep = cell(e["position"])
            ef = str(e.get("facing", "up"))
            ehp = float(e.get("hp", 100))
            ecoins = int((e.get("pocket") or {}).get("coins", 0) or 0)
            eimm = int(e.get("immunityTurns", 0) or 0)
            self._enemy_mem[eid] = (ep, ef, ehp, ecoins, eimm, turn)

        # Забываем старых врагов или тех, на чьей клетке мы уже стоим/видим пустоту.
        prey: list[tuple[Cell, str, float, int, int]] = []
        expired: list[str] = []
        for eid, (ep, ef, ehp, ecoins, eimm, seen_t) in self._enemy_mem.items():
            age = turn - seen_t
            if age > ENEMY_MEMORY_TTL:
                expired.append(eid)
                continue
            if eid not in seen_ids and ep in visible_cells and age >= 1:
                expired.append(eid)
                continue
            prey.append((ep, ef, ehp, ecoins, max(0, eimm - age)))
        for eid in expired:
            del self._enemy_mem[eid]
        return prey

    # --- карта, полости и глобальное поле ---
    def _reachable_allowed(self, allowed: set[Cell]) -> set[Cell]:
        w = self.world
        if not w.mice or not allowed:
            return allowed
        starts = [m.pos for m in w.mice if m.pos in allowed]
        if not starts:
            for m in w.mice:
                starts.extend(nb for nb in neighbors(m.pos) if nb in allowed)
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

    def _usable_frontiers(self, allowed: set[Cell], active_traps: set[Cell], exit_cell: Cell | None) -> list[Cell]:
        w = self.world
        static_known = w.passable | w.walls
        known = static_known | ((w.blocked | active_traps) - static_known)
        ignored = self._ignored_frontiers
        dead = self._dead_cavities
        turn = w.turn
        checked_open: set[Cell] = set()

        def is_open_unknown(start: Cell) -> bool:
            if start in dead:
                return False
            if start in checked_open:
                return True
            seen: set[Cell] = {start}
            q = deque([start])
            touched_temp = False
            while q and len(seen) < CAVITY_MIN_UNKNOWN:
                x, y = q.popleft()
                for nb in ((x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)):
                    if nb in seen:
                        continue
                    if nb in known:
                        if nb not in static_known:
                            touched_temp = True
                        continue
                    if nb in checked_open:
                        checked_open.update(seen)
                        return True
                    seen.add(nb)
                    q.append(nb)
            if len(seen) >= CAVITY_MIN_UNKNOWN:
                checked_open.update(seen)
                return True
            if not touched_temp:
                dead.update(seen)
            return False

        raw: list[Cell] = []
        opened: list[Cell] = []
        for f in self._frontier:
            if f not in allowed or ignored.get(f, -1) >= turn:
                continue
            fx, fy = f
            unk = [nb for nb in ((fx, fy - 1), (fx, fy + 1), (fx - 1, fy), (fx + 1, fy)) if nb not in known]
            if not unk:
                continue
            raw.append(f)
            if (exit_cell is not None and manhattan(f, exit_cell) <= CENTER_SWEEP_RADIUS) or any(
                is_open_unknown(u) for u in unk
            ):
                opened.append(f)
        return opened if opened else raw

    def _make_seeds(
        self, exit_cell: Cell | None, allowed: set[Cell], usable_fr: list[Cell], reachable_exits: set[Cell]
    ) -> list[tuple[float, Cell]]:
        w = self.world
        seeds: list[tuple[float, Cell]] = []
        if RING_PATROL and self.mode == "ring" and exit_cell is not None and w.map_size is not None and w.mice:
            cx, cy = w.map_size[0] // 2, w.map_size[1] // 2
            radius = float(min(cx, cy))
            pack_x = sum(m.pos[0] for m in w.mice) / len(w.mice)
            pack_y = sum(m.pos[1] for m in w.mice) / len(w.mice)
            theta = math.atan2(pack_y - cy, pack_x - cx) + self._ring_dir * 0.22
            target_r = max(40.0, radius - RING_TARGET_DEPTH)
            tx, ty = cx + target_r * math.cos(theta), cy + target_r * math.sin(theta)
            candidates = {f for f in usable_fr if f in allowed}
            candidates.update(
                c for c in allowed
                if math.hypot(c[0] - cx, c[1] - cy) >= radius - 24.0
            )
            ranked = sorted(
                candidates,
                key=lambda c: (
                    math.hypot(c[0] - tx, c[1] - ty) * 2.5
                    + max(0.0, (radius - 22.0) - math.hypot(c[0] - cx, c[1] - cy)) * 3.5
                ),
            )
            seeds = [
                (
                    math.hypot(c[0] - tx, c[1] - ty) * 2.5
                    + max(0.0, (radius - 22.0) - math.hypot(c[0] - cx, c[1] - cy)) * 3.5,
                    c,
                )
                for c in ranked[:15]
            ]
            if seeds:
                return seeds
        if reachable_exits:
            for ec in reachable_exits:
                seeds.append((0.0, ec))
            ex, ey = exit_cell if exit_cell is not None else next(iter(reachable_exits))
            for f in usable_fr:
                seeds.append((INWARD_K * math.hypot(f[0] - ex, f[1] - ey) + 5.0, f))
        elif exit_cell is not None:
            ex, ey = exit_cell
            for f in usable_fr:
                seeds.append((INWARD_K * math.hypot(f[0] - ex, f[1] - ey), f))
            if not w.exit_cells():
                for c in allowed:
                    if c not in w.visited:
                        dx, dy = c[0] - ex, c[1] - ey
                        if abs(dx) <= CENTER_SWEEP_RADIUS and abs(dy) <= CENTER_SWEEP_RADIUS:
                            if (dx % 3 == 0 and dy % 3 == 0) or abs(dx) + abs(dy) <= 3:
                                r = math.hypot(dx, dy)
                                if r <= CENTER_SWEEP_RADIUS:
                                    seeds.append((1.2 * r, c))
        else:
            for f in usable_fr:
                seeds.append((0.0, f))
        return seeds

    # --- главный цикл принятия решений ---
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
        self._ball_waits = {k: v for k, v in self._ball_waits.items() if k in alive}
        for m in w.mice:
            if w.items.get(m.pos) == "bags":
                self._checked_bags.setdefault(m.id, set()).add(m.pos)

        danger = w.ball_danger(horizon=1)
        danger_next = w.ball_danger(horizon=2)
        active_traps = {c for c in w.traps if w.trap_active(c)}
        trap_all = set(w.traps)
        trodden = w.trodden - trap_all
        temp_blocked = {c for c, until in self.temp_block.items() if until >= w.turn}
        soft_danger = danger

        exit_cell = w.guess_exit()
        exit_cells = w.exit_cells()

        def build_allowed() -> tuple[set[Cell], set[Cell]]:
            # temp_blocked (заблокированные короткими шарами и коллизиями проходы) жёстко исключаем
            # из глобального графа, чтобы мышь уверенно уходила в обход и не пинг-понгила туда-сюда!
            al = w.passable - w.walls - w.blocked - active_traps - temp_blocked
            if w.exit_zone_confirmed:
                for ec in exit_cells:
                    if ec not in w.walls and ec not in w.blocked and ec not in active_traps:
                        al.add(ec)
            elif w.exit is not None and w.exit not in w.walls and w.exit not in active_traps:
                al.add(w.exit)
            al = self._reachable_allowed(al)
            return al, exit_cells & al

        allowed, reachable_exits = build_allowed()

        # Простой анти-залип: если мышь 8 ходов топчется в квадрате ≤6×6 — игнорируем локальную границу.
        for m in w.mice:
            h = self._history.setdefault(m.id, [])
            h.append(m.pos)
            del h[:-STUCK_WINDOW]
            if len(h) >= STUCK_WINDOW:
                xs = [p[0] for p in h]
                ys = [p[1] for p in h]
                if max(xs) - min(xs) <= 6 and max(ys) - min(ys) <= 6:
                    until = w.turn + IGNORED_FRONTIER_TTL
                    for f in self._frontier:
                        if abs(f[0] - m.pos[0]) + abs(f[1] - m.pos[1]) <= 6:
                            self._ignored_frontiers[f] = until
                    self._history[m.id] = [m.pos]

        usable_fr = self._usable_frontiers(allowed, active_traps, exit_cell)
        seeds = self._make_seeds(exit_cell, allowed, usable_fr, reachable_exits)
        query = {m.pos for m in w.mice}
        pot, nxt, src = multi_source_dijkstra(
            seeds, allowed, trodden, trap_all,
            fresh_cost=FRESH_COST, trap_cost=TRAP_COOLDOWN_COST,
            query_cells=query, soft_danger=soft_danger, soft_cost=BALL_SOFT_COST,
        )
        need_wounded = any(m.hp <= LOW_HP for m in w.mice)
        wounded_field = (
            multi_source_dijkstra(
                seeds, allowed, trodden, trap_all,
                fresh_cost=RISK_COST, trap_cost=TRAP_COOLDOWN_COST,
                query_cells={m.pos for m in w.mice if m.hp <= LOW_HP},
                soft_danger=soft_danger, soft_cost=BALL_SOFT_COST,
            )
            if need_wounded
            else None
        )

        # Оценка пути до выхода и обновление похода/отзыва.
        eta: dict[str, float] = {}
        for m in w.mice:
            if exit_cell is None:
                steps = UNKNOWN_EXIT_ETA
            elif reachable_exits and m.pos in pot and src.get(m.pos) in reachable_exits:
                steps = pot[m.pos]
            else:
                steps = manhattan(m.pos, exit_cell) * 1.4
            eta[m.id] = steps / max(1, m.speed)

        exp_before = self.expedition.number
        self.expedition.update(w, eta, ROUND_TURNS)
        if self.expedition.number != exp_before:
            self._ring_dir = 1 if self.expedition.number % 2 == 1 else -1
        if self.expedition.number != exp_before and w.spawn_points:
            self._free_own_spawn(w.spawn_points[-1])
            allowed, reachable_exits = build_allowed()
            usable_fr = self._usable_frontiers(allowed, active_traps, exit_cell)
            seeds = self._make_seeds(exit_cell, allowed, usable_fr, reachable_exits)
            pot, nxt, src = multi_source_dijkstra(
                seeds, allowed, trodden, trap_all,
                fresh_cost=FRESH_COST, trap_cost=TRAP_COOLDOWN_COST,
                query_cells=query, soft_danger=soft_danger, soft_cost=BALL_SOFT_COST,
            )
            wounded_field = (
                multi_source_dijkstra(
                    seeds, allowed, trodden, trap_all,
                    fresh_cost=RISK_COST, trap_cost=TRAP_COOLDOWN_COST,
                    query_cells={m.pos for m in w.mice if m.hp <= LOW_HP},
                    soft_danger=soft_danger, soft_cost=BALL_SOFT_COST,
                )
                if need_wounded
                else None
            )

        prey = self._update_enemy_memory()
        fighters = sum(
            (1.0 if (m.dash_cooldown <= 1 or m.immunity_turns > 0) else 0.35)
            for m in w.mice
            if m.hp > LOW_COMBAT_HP or m.has_armor or m.immunity_turns > 0
        )
        near_enemies = sum(
            1
            for ep, _, _, _, eimm in prey
            if eimm <= 3 and any(abs(ep[0] - m.pos[0]) + abs(ep[1] - m.pos[1]) <= 14 for m in w.mice)
        )
        outnumbered = near_enemies >= fighters + 2
        if RING_PATROL and self.mode == "ring" and outnumbered and w.turn - self._ring_flip_turn >= 12 and near_enemies >= 5:
            self._ring_dir = -self._ring_dir
            self._ring_flip_turn = w.turn
            seeds = self._make_seeds(exit_cell, allowed, usable_fr, reachable_exits)
            pot, nxt, src = multi_source_dijkstra(
                seeds, allowed, trodden, trap_all,
                fresh_cost=FRESH_COST, trap_cost=TRAP_COOLDOWN_COST,
                query_cells=query, soft_danger=soft_danger, soft_cost=BALL_SOFT_COST,
            )
        enemy_nearby = any(
            eimm <= 3 and abs(ep[0] - m.pos[0]) + abs(ep[1] - m.pos[1]) <= 18
            for ep, _, _, _, eimm in prey
            for m in w.mice
        )
        all_wounded = bool(w.mice) and all(m.hp <= LOW_HP and m.immunity_turns == 0 for m in w.mice)
        runner = self.ring.pick(w) if self.mode == "ring" and not RING_PATROL else None
        # В режиме кольца отзыв дополнительно ограничен одной раненой мышью без сыра.
        keep_fighting = enemy_nearby and not outnumbered and not all_wounded
        if RING_PATROL and self.mode == "ring":
            turns_left = ROUND_TURNS - w.turn
            recall_allowed = len(w.mice) == 1 and w.mice[0].hp <= 50 and w.mice[0].cheese == 0 and turns_left > 150
        else:
            recall_allowed = runner is None
        self.want_recall = bool(self.expedition.recall_now and recall_allowed and not keep_fighting)

        # --- ШАГ 1: АТАКУЮЩИЕ РЫВКИ СТАИ (ПРИОРИТЕТ №1!) ---
        attack_cmds: dict[str, dict] = {}
        if self.mode == "normal" or (RING_PATROL and self.mode == "ring"):
            attack_cmds, est_kills = plan_attacks(w, w.mice, danger)
            if attack_cmds:
                self.stats["attacks"] += len(attack_cmds)
                self.stats["kills_est"] += est_kills
                log.info(
                    "АТАКА ход %d: %d рывков (ожид. убийств: %d, всего за раунд ~%d)",
                    w.turn, len(attack_cmds), est_kills, self.stats["kills_est"],
                )

        self._ends = set()
        self._step_occ = set()
        claimed: set[Cell] = set()
        claimed_flanks: set[tuple[Cell, int]] = set()
        commands: list[dict] = []
        next_turned: set[str] = set()

        # Резервируем конечные клетки атак, лечения и экстренной защиты.
        pre_cmds: dict[str, dict] = {}
        for m in w.mice:
            if m.id in attack_cmds:
                pre_cmds[m.id] = attack_cmds[m.id]
                p = attack_cmds[m.id].get("path") or []
                self._ends.add(tuple(p[-2]) if len(p) >= 2 else m.pos)
                continue
            if self.mode == "normal" or (RING_PATROL and self.mode == "ring"):
                if (m.hp <= HEAL_BELOW and m.cheese > 0) or (m.hp <= 75 and m.cheese >= 2):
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

        def safe_simple(c: Cell) -> bool:
            return w.is_free(c) and c not in danger and c not in active_traps

        # Сначала ходят мыши ближе к врагам/выходу — меньше заторов.
        ordered = sorted(w.mice, key=lambda m: pot.get(m.pos, 9999.0))
        pack_center = (
            (sum(m.pos[0] for m in w.mice) / len(w.mice), sum(m.pos[1] for m in w.mice) / len(w.mice))
            if w.mice else None
        )
        ready_enemy_positions = [
            cell(e["position"])
            for e in w.enemies
            if e.get("position") is not None and int(e.get("dashCooldown", 0) or 0) <= 1
        ]
        for m in ordered:
            if m.id in pre_cmds:
                commands.append(pre_cmds[m.id])
                continue
            cmd = None
            under_threat = (
                m.immunity_turns == 0
                and any(manhattan(m.pos, ep) <= 13 for ep in ready_enemy_positions)
            )
            skip_cohesion = under_threat and (
                (m.hp <= LOW_COMBAT_HP and not m.has_armor) or m.dash_cooldown >= 2
            )
            if (
                RING_PATROL
                and self.mode == "ring"
                and not skip_cohesion
                and not enemy_nearby
                and pack_center is not None
                and len(w.mice) >= 2
                and math.hypot(m.pos[0] - pack_center[0], m.pos[1] - pack_center[1]) > 7.5
            ):
                safe_cells = [c for c in allowed if w.is_free(c) and c not in danger and c not in active_traps]
                if safe_cells:
                    cohesion_tree, _ = bfs_dist(
                        m.pos,
                        lambda c: c in allowed and c not in danger and c not in active_traps,
                        max_dist=40,
                    )
                    target = min(
                        (c for c in safe_cells if c in cohesion_tree),
                        key=lambda c: math.hypot(c[0] - pack_center[0], c[1] - pack_center[1]),
                        default=None,
                    )
                    if target is not None:
                        cmd = self._go_from_tree(m, cohesion_tree, target, claimed)
            if cmd is None and runner is not None and m.id == runner.id and self.ring.still_running(w):
                cmd = self.ring.command(w, m, safe_simple)
            elif cmd is None and self.mode == "balls":
                cmd = ball_hunt(w, m, safe_simple, danger)
            if cmd is None:
                m_pot, m_nxt, m_src = (
                    wounded_field if (m.hp <= LOW_HP and wounded_field is not None) else (pot, nxt, src)
                )
                cmd = self._decide_mouse(
                    m, m_pot, m_nxt, m_src, exit_cell, exit_cells, reachable_exits,
                    prey, outnumbered, danger, danger_next, active_traps, trap_all, temp_blocked,
                    allowed, trodden, usable_fr, claimed, claimed_flanks, eta[m.id],
                )
            if cmd:
                if cmd.get("path"):
                    for step_idx, pt in enumerate(cmd["path"]):
                        self._step_occ.add((step_idx, tuple(pt)))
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
        pot: dict[Cell, float],
        nxt: dict[Cell, Cell | None],
        src: dict[Cell, Cell],
        exit_cell: Cell | None,
        exit_cells: set[Cell],
        reachable_exits: set[Cell],
        prey: list[tuple[Cell, str, float, int, int]],
        outnumbered: bool,
        danger: set[Cell],
        danger_next: set[Cell],
        active_traps: set[Cell],
        trap_all: set[Cell],
        temp_blocked: set[Cell],
        allowed: set[Cell],
        trodden: set[Cell],
        usable_fr: list[Cell],
        claimed: set[Cell],
        claimed_flanks: set[tuple[Cell, int]],
        eta: float,
    ) -> dict | None:
        w = self.world
        turns_left = ROUND_TURNS - w.turn
        fresh = RISK_COST if m.hp <= LOW_HP else FRESH_COST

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
            return 1.0 if w.is_trodden(c) else fresh

        local_tree, local_dist = dijkstra_dist(m.pos, passable, local_cost, max_cost=LOCAL_LOOT_RADIUS * fresh)
        tight_home = m.coins > 0 and turns_left < eta + EXIT_MARGIN
        full_home = m.coins >= m.coin_capacity and bool(reachable_exits)

        avoid_empty_exit = (
            bool(reachable_exits)
            and m.coins == 0
            and not self.expedition.returning
            and turns_left > 60
            and min(manhattan(m.pos, ec) for ec in reachable_exits) <= m.speed + 4
        )

        # 1. Мгновенная эвакуация в 5×5, если мышь с монетами (или отряд возвращается) у двери центра!
        if reachable_exits and not avoid_empty_exit and (m.coins > 0 or self.expedition.returning or turns_left <= 60):
            evac_cands: list[tuple[float, int, Cell]] = []
            for ec in reachable_exits:
                if ec == m.pos or ec in self._ends or ec not in local_tree:
                    continue
                p = path_from_tree(local_tree, ec)
                if p and len(p) <= m.speed:
                    evac_cands.append((local_dist[ec], len(p), ec))
            if evac_cands:
                evac_cands.sort()
                cmd = self._go_from_tree(m, local_tree, evac_cands[0][2], claimed)
                if cmd is not None:
                    return cmd

        # 1б. РАНЕНАЯ МЫШЬ (<=50 HP, нет сыра): сначала ищем ближайший сыр/мешок для отхила!
        if m.hp <= LOW_HP and m.cheese == 0 and not tight_home and not full_home:
            cheese_target = self._pick_cheese_for_heal(m, local_dist, claimed, danger_next)
            if cheese_target is not None:
                cmd = self._go_from_tree(m, local_tree, cheese_target, claimed)
                if cmd is not None:
                    return cmd

        # 1в. Кайтинг / отход для раненых (<=45 HP без брони) И перезаряжающихся мышей (cd >= 2) под угрозой!
        if m.immunity_turns == 0 and w.enemies:
            near_threat_info = [
                (cell(e["position"]), str(e.get("facing", "")))
                for e in w.enemies
                if e.get("position") is not None
                and manhattan(m.pos, cell(e["position"])) <= 13
                and int(e.get("dashCooldown", 0) or 0) <= 1
            ]
            wounded_retreat = m.hp <= LOW_COMBAT_HP and not m.has_armor
            reloading_kite = m.dash_cooldown >= 2 and (
                (m.hp <= 75 and not m.has_armor)
                or len(near_threat_info) >= 2
                or any(
                    manhattan(m.pos, ep) <= 11 and _in_fov_halfplane(ep, ef, m.pos)
                    for ep, ef in near_threat_info
                )
            )
            if near_threat_info and (wounded_retreat or reloading_kite):
                near_threats = [ep for ep, _ in near_threat_info]
                retreat_cands = [
                    c for c in local_tree
                    if c in w.passable and c != m.pos and c not in self._ends and c not in danger_next
                ]
                if retreat_cands:
                    best_retreat = max(
                        retreat_cands,
                        key=lambda c: (
                            min(manhattan(c, ep) for ep in near_threats)
                            + (4.0 if min(manhattan(c, ep) for ep in near_threats) >= 12 else 0.0)
                            + (3.0 if w.is_trodden(c) else 0.0)
                            - local_dist[c] * 0.1
                        ),
                    )
                    if min(manhattan(best_retreat, ep) for ep in near_threats) > min(
                        manhattan(m.pos, ep) for ep in near_threats
                    ):
                        cmd = self._go_from_tree(m, local_tree, best_retreat, claimed)
                        if cmd is not None:
                            return cmd

        # 2. Срочно подбираем мешок убитого врага прямо под ногами (≤5 шагов), прежде чем гнаться дальше!
        if not tight_home and not full_home:
            bag_near = self._pick_loot(
                m, local_dist, pot, claimed, danger_next, max_range=5.0, bags_and_coins_only=True
            )
            if bag_near is not None:
                cmd = self._go_from_tree(m, local_tree, bag_near, claimed)
                if cmd is not None:
                    return cmd

        # 3. ОХОТА СТАИ НА ВРАГОВ: только готовые к рывку (cd <= 1) или неуязвимые скауты; на КД не фидим!
        can_hunt = (
            (m.hp > LOW_COMBAT_HP or m.has_armor or m.immunity_turns >= 2)
            and (m.dash_cooldown <= 1 or m.immunity_turns >= 2)
        )
        hunt_prey = [p for p in prey if p[2] <= 50] if outnumbered else prey
        if can_hunt and hunt_prey and not tight_home and not full_home:
            chase_cmd = plan_chase(
                w, m, hunt_prey, danger, active_traps, temp_blocked, self._ends, claimed_flanks,
                step_occ=self._step_occ,
            )
            if chase_cmd is not None:
                return chase_cmd

        # 4. Подбор мешков, монет, кепок/брони/сапог и сыра по пути.
        if not tight_home:
            loot = self._pick_loot(
                m, local_dist, pot, claimed, danger_next, max_range=16.0, bags_and_coins_only=False
            )
            if loot is not None:
                cmd = self._go_from_tree(m, local_tree, loot, claimed)
                if cmd is not None:
                    return cmd

        # 5. Верность текущей ветке (гистерезис): если мышь уже почти дошла до выбранной границы
        #    перед собой, не разворачиваем её назад ради чуть лучшей ветки вдалеке (бонус BRANCH_LOYALTY_BONUS).
        if not avoid_empty_exit and not reachable_exits and exit_cell is not None and m.id in self.targets:
            prev_t, since = self.targets[m.id]
            if w.turn - since <= BRANCH_LOYALTY_TTL:
                best_keep: tuple[float, Cell] | None = None
                ex, ey = exit_cell
                for f in usable_fr:
                    if manhattan(f, prev_t) <= BRANCH_NEAR_RADIUS and f in local_dist and f != m.pos:
                        sc = local_dist[f] + INWARD_K * math.hypot(f[0] - ex, f[1] - ey)
                        if best_keep is None or sc < best_keep[0]:
                            best_keep = (sc, f)
                if best_keep is not None and best_keep[0] <= pot.get(m.pos, 1e9) + BRANCH_LOYALTY_BONUS:
                    keep_f = best_keep[1]
                    kpath = path_from_tree(local_tree, keep_f)[: m.speed]
                    if kpath:
                        self.targets[m.id] = (keep_f, since)
                        kseen = {m.pos, *kpath}
                        self._extend_unknown(
                            m, kpath, kseen, exit_cell, exit_cells, danger, active_traps, temp_blocked
                        )
                        cmd = self._finalize_path(m, kpath, claimed)
                        if cmd is not None:
                            return cmd
            self.targets.pop(m.id, None)

        # 5б. Единый марш стаи к центру (туда стекаются все враги и монеты!).
        if not avoid_empty_exit:
            cmd = self._follow_potential(
                m, pot, nxt, src, exit_cell, exit_cells, reachable_exits,
                danger, active_traps, temp_blocked, allowed, trodden, trap_all, usable_fr, fresh, claimed,
            )
            if cmd is not None:
                return cmd

        # 6. Если пустая мышь у центра (или засада) — идём на ближайшую границу вокруг центра искать врагов/монеты.
        fr_near = [c for c in self._frontier if local_dist.get(c, 0) > 0 and c not in claimed]
        if fr_near:
            target = min(fr_near, key=local_dist.__getitem__)
            cmd = self._go_from_tree(m, local_tree, target, claimed)
            if cmd is not None:
                return cmd

        # 7. Аварийный уход из-под катящегося шара.
        if m.pos in danger:
            return self._escape_ball(m, danger, active_traps, temp_blocked)

        # 8. Запасной шаг, чтобы не стоять на месте.
        others = [
            c for c in local_tree
            if c != m.pos and c not in self._ends and (not avoid_empty_exit or c not in reachable_exits)
        ]
        if others:
            target = (
                min(others, key=lambda c: (c[0] - exit_cell[0]) ** 2 + (c[1] - exit_cell[1]) ** 2)
                if exit_cell is not None
                else max(others, key=local_dist.__getitem__)
            )
            return self._go_from_tree(m, local_tree, target, claimed)
        return None

    def _pick_cheese_for_heal(
        self,
        m: Mouse,
        local_dist: dict[Cell, float],
        claimed: set[Cell],
        danger_next: set[Cell],
    ) -> Cell | None:
        """Для раненой мыши без сыра: ищем ближайший видимый сыр (приоритет выше охоты и монет)."""
        w = self.world
        best: tuple[float, Cell] | None = None
        for c in w.cheese:
            if c in claimed or c in danger_next:
                continue
            d = local_dist.get(c)
            if d is not None and d > 0:
                if best is None or d < best[0]:
                    best = (d, c)
        return best[1] if best is not None else None

    def _pick_loot(
        self,
        m: Mouse,
        local_dist: dict[Cell, float],
        pot: dict[Cell, float],
        claimed: set[Cell],
        danger_next: set[Cell],
        max_range: float,
        bags_and_coins_only: bool,
    ) -> Cell | None:
        w = self.world
        base_pot = pot.get(m.pos)
        needs_gear = not (m.has_boots and m.has_belt and m.has_cap and m.has_armor)
        best_cell: Cell | None = None
        best_score = 0.0

        def evaluate(c: Cell, val: float, max_detour: float) -> None:
            nonlocal best_cell, best_score
            # Не останавливаемся ради лута на клетке, по которой шар проедет уже на следующем ходу!
            if val <= 0 or c in claimed or c in danger_next:
                return
            d = local_dist.get(c)
            if d is None or d <= 0 or d > max_range:
                return
            detour = (d + pot[c] - base_pot) if (base_pot is not None and c in pot) else d
            if detour > min(max_detour, max_range):
                return
            score = val / (2.0 + max(0.0, detour))
            if score > best_score:
                best_score = score
                best_cell = c

        if m.coins < m.coin_capacity:
            for c, amt in w.coins.items():
                coin_detour = 2.0 if RING_PATROL and self.mode == "ring" else 16.0
                evaluate(c, min(amt, m.coin_capacity - m.coins) * 15.0, coin_detour)

        checked = self._checked_bags.get(m.id, set())
        for c, kind in w.items.items():
            if kind == "bags":
                if c in checked:
                    continue
                if m.coins < m.coin_capacity or needs_gear or m.cheese < m.cheese_capacity:
                    evaluate(c, 22.0, 14.0)
            elif not bags_and_coins_only:
                have = (
                    (kind == "boots" and m.has_boots)
                    or (kind == "belts" and m.has_belt)
                    or (kind == "armors" and m.has_armor)
                    or (kind == "caps" and m.has_cap)
                )
                if not have:
                    evaluate(c, 24.0 if kind == "caps" else 18.0, 16.0)

        if not bags_and_coins_only and m.cheese < m.cheese_capacity:
            # Сыр = лечение (+50 HP) и +3 дальности к атакующему рывку!
            ch_val = 16.0 if m.cheese == 0 else 8.0
            for c in w.cheese:
                evaluate(c, ch_val, 12.0 if m.cheese == 0 else 7.0)

        return best_cell

    def _extend_unknown(
        self,
        m: Mouse,
        path: list[Cell],
        seen: set[Cell],
        exit_cell: Cell | None,
        exit_cells: set[Cell],
        danger: set[Cell],
        active_traps: set[Cell],
        temp_blocked: set[Cell],
    ) -> None:
        """Если путь закончился на границе до исчерпания m.speed — пробиваем неизвестность вперёд."""
        if len(path) >= m.speed:
            return
        w = self.world
        cur = path[-1] if path else m.pos
        last_dir = (
            (path[-1][0] - (path[-2][0] if len(path) >= 2 else m.pos[0]),
             path[-1][1] - (path[-2][1] if len(path) >= 2 else m.pos[1]))
            if path
            else DIRS.get(m.facing, (0, -1))
        )
        while len(path) < m.speed:
            unknown_cands = [
                nb for nb in neighbors(cur)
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
                break
            if exit_cell is not None:
                best_nb = min(unknown_cands, key=lambda c: (c[0] - exit_cell[0]) ** 2 + (c[1] - exit_cell[1]) ** 2)
            else:
                best_nb = max(
                    unknown_cands,
                    key=lambda c: (c[0] - cur[0]) * last_dir[0] + (c[1] - cur[1]) * last_dir[1],
                )
            last_dir = (best_nb[0] - cur[0], best_nb[1] - cur[1])
            path.append(best_nb)
            seen.add(best_nb)
            cur = best_nb
            if cur in exit_cells and cur not in self._ends:
                break

    def _follow_potential(
        self,
        m: Mouse,
        pot: dict[Cell, float],
        nxt: dict[Cell, Cell | None],
        src: dict[Cell, Cell],
        exit_cell: Cell | None,
        exit_cells: set[Cell],
        reachable_exits: set[Cell],
        danger: set[Cell],
        active_traps: set[Cell],
        temp_blocked: set[Cell],
        allowed: set[Cell],
        trodden: set[Cell],
        trap_all: set[Cell],
        usable_fr: list[Cell],
        fresh: float,
        claimed: set[Cell],
    ) -> dict | None:
        w = self.world
        path: list[Cell] = []
        seen: set[Cell] = {m.pos}
        cur = m.pos

        if cur not in pot:
            cands = [nb for nb in neighbors(cur) if nb in pot and nb not in danger and nb not in temp_blocked]
            if not cands:
                return None
            cur = min(cands, key=pot.__getitem__)
            path.append(cur)
            seen.add(cur)

        seed = src.get(cur)
        if seed is not None:
            self.targets[m.id] = (seed, w.turn)

        blocked_by_ball = False
        blocked_step: Cell | None = None
        while len(path) < m.speed:
            step = nxt.get(cur)
            if step is None or step in seen:
                break
            if step in danger or step in temp_blocked:
                blocked_by_ball = True
                blocked_step = step
                break
            path.append(step)
            seen.add(step)
            cur = step

        # Ждём шар не дольше MAX_BALL_WAIT ходов, потом жёстко закрываем этот проход в temp_block
        # на BALL_REROUTE_TTL ходов, чтобы мышь ушла в настоящий обход без пинг-понга туда-сюда!
        if blocked_by_ball and not path and m.pos not in danger and blocked_step is not None:
            prev_w = self._ball_waits.get(m.id)
            waits = (prev_w[1] + 1) if (prev_w and prev_w[0] == m.pos) else 1
            self._ball_waits[m.id] = (m.pos, waits)
            if waits <= MAX_BALL_WAIT:
                face = VEC_TO_DIR.get((blocked_step[0] - m.pos[0], blocked_step[1] - m.pos[1]), m.facing)
                return {"id": m.id, "facing": face}
            self.temp_block[blocked_step] = w.turn + BALL_REROUTE_TTL
            hard_allowed = allowed - danger - temp_blocked - {blocked_step}
            alt_seeds = self._make_seeds(
                exit_cell, hard_allowed, [f for f in usable_fr if f in hard_allowed], reachable_exits & hard_allowed
            )
            pot2, nxt2, _ = multi_source_dijkstra(
                alt_seeds, hard_allowed, trodden, trap_all,
                fresh_cost=fresh, trap_cost=TRAP_COOLDOWN_COST, query_cells={m.pos},
            )
            if m.pos in pot2:
                alt_path: list[Cell] = []
                ac = m.pos
                alt_seen = {m.pos}
                while len(alt_path) < m.speed:
                    st_nb = nxt2.get(ac)
                    if st_nb is None or st_nb in alt_seen:
                        break
                    alt_path.append(st_nb)
                    alt_seen.add(st_nb)
                    ac = st_nb
                if alt_path:
                    self._ball_waits.pop(m.id, None)
                    return self._finalize_path(m, alt_path, claimed)
            return None

        # Пробиваем неизвестность вперёд к центру, но останавливаемся на клетках зоны выхода 5×5!
        stop_here = blocked_by_ball or (cur in exit_cells and cur != m.pos)
        if not stop_here:
            self._extend_unknown(m, path, seen, exit_cell, exit_cells, danger, active_traps, temp_blocked)

        return self._finalize_path(m, path, claimed)

    def _escape_ball(
        self, m: Mouse, danger: set[Cell], active_traps: set[Cell], temp_blocked: set[Cell]
    ) -> dict | None:
        w = self.world

        def can_walk(c: Cell) -> bool:
            return c not in w.walls and c not in w.blocked and c not in active_traps and c not in temp_blocked

        tree, dist = bfs_dist(m.pos, can_walk, max_dist=m.speed)
        safe_ends = [c for c in dist if c != m.pos and c not in danger and c not in self._ends]
        if not safe_ends:
            return None
        target = min(safe_ends, key=dist.__getitem__)
        path = path_from_tree(tree, target)[: m.speed]
        return {"id": m.id, "path": [list(c) for c in path]} if path else None

    def _go_from_tree(self, m: Mouse, tree: dict[Cell, Cell | None], target: Cell, claimed: set[Cell]) -> dict | None:
        path = path_from_tree(tree, target)[: m.speed]
        cmd = self._finalize_path(m, path, claimed)
        if cmd is not None:
            claimed.add(target)
        return cmd

    def _finalize_path(self, m: Mouse, path: list[Cell], claimed: set[Cell]) -> dict | None:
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
