"""Стратегия v1: исследование + сбор + синхронный поход (#17). Без боя.

Это базовая линия, которую мы улучшаем по issues. Правило: каждая новая идея —
отдельная функция/класс, чтобы её можно было включать/выключать флагом и
сравнивать по записанным раундам.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from .expedition import Expedition
from .modes import RingRunner, ball_hunt, read_mode
from .pathfinding import bfs_dist, dijkstra_dist, path_from_tree
from .world import Cell, Mouse, World

log = logging.getLogger("bot.strategy")

ROUND_TURNS = int(os.environ.get("DATS_ROUND_TURNS", "900"))
HEAL_BELOW = 60  # лечимся заранее: с 50 HP любой люк (−50%) убивает
LOW_HP = 50  # с таким HP и меньше мышь ходит по проверенным клеткам
RISK_COST = 4  # цена непроверенной клетки для раненой мыши (проверенная = 1)
FRESH_COST = 1.5  # то же для здоровой: отряд сам тянется по чужим и своим следам
STUCK_WINDOW = 8  # мышь, побывавшая за столько ходов не более чем в 2 клетках, — застряла
UNKNOWN_EXIT_ETA = 40.0  # оценка пути до выхода, если центр ещё не найден
EXIT_MARGIN = 15  # запас ходов на дорогу к выходу
RETURN_DETOUR = 4  # на сколько шагов можно отклониться за добычей по дороге к выходу
UNKNOWN_DETOUR_FACTOR = 1.5  # путь по неизвестной части карты длиннее манхэттенского
SEARCH_RADIUS = 60  # глубина поиска пути от мыши (по известным и неизвестным клеткам)
SPAWN_CLEAR_RADIUS = 30
TARGET_KEEP_TURNS = 40  # сколько ходов держать цель разведки
# >1 обязательно: при 1.0 любой обход стены вглубь оценивается хуже, чем топтание по краю
# (dist + r(c) >= r(start)), и мыши за 3 раунда ни разу не подошли к центру ближе 330 клеток.
INWARD_K = float(os.environ.get("DATS_INWARD_K", "2.5"))  # тяга разведки к центру карты


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Strategy:
    def __init__(self) -> None:
        self.world = World()
        self.ring = RingRunner()
        self.expedition = Expedition()
        self.mode = "normal"
        self.last_paths: dict[str, list[Cell]] = {}
        self.want_recall = False  # recall — общее поле запроса /api/move, не команда мыши
        self.targets: dict[str, tuple[Cell, int]] = {}  # мышь -> (цель разведки, ход выбора)
        self._frontier: set[Cell] = set()
        self._history: dict[str, list[Cell]] = {}
        self._ends: set[Cell] = set()  # конечные клетки наших мышей на этом ходу
        self.temp_block: dict[Cell, int] = {}  # клетка -> до какого хода не заходить (столкновения)
        self._prev_mice: dict[str, Mouse] = {}
        self.stats = {"evacuated": 0, "coins": 0, "dead": 0, "coins_lost": 0}

    def warm_start(self, record_file: Path, round_id: str, before_turn: int) -> int:
        """После перезапуска восстановить память о карте из записи текущего раунда.

        Прогоняем записанные арены (стены, клетки, люки, входы в спавн) без принятия решений.
        Возвращает число восстановленных ходов.
        """
        if not record_file.exists():
            return 0
        n = 0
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
                    self.last_paths = {str(c["id"]): [tuple(p) for p in c["path"]]
                                       for c in data.get("mice") or [] if c.get("path")}
                elif row.get("kind") == "arena" and str(data.get("roundId")) == round_id \
                        and int(data.get("turnNo", 0)) < before_turn:
                    self.world.update(data)
                    self.learn_from_moves(data)
                    # Поход тоже восстанавливаем: точки спавна (запасная оценка центра), номер похода.
                    exp_log = logging.getLogger("bot.expedition")
                    level = exp_log.level
                    exp_log.setLevel(logging.WARNING)
                    try:
                        self.expedition.update(self.world, {}, ROUND_TURNS)
                    finally:
                        exp_log.setLevel(level)
                    n += 1
        self.last_paths = {}
        return n

    def _free_own_spawn(self, spawn: Cell) -> None:
        """Отряд появился в спавне. Клетки этого спавна могли быть помечены как «вход в спавн»
        (когда наши мыши пытались зайти в него снаружи) — тогда мыши заперты внутри и гибнут
        от урона спавна (на тесте погиб весь отряд). Снимаем пометки вокруг спавна."""
        w = self.world
        near = {c for c in w.blocked if abs(c[0] - spawn[0]) + abs(c[1] - spawn[1]) <= SPAWN_CLEAR_RADIUS}
        if near:
            w.blocked -= near
            log.info("Новый отряд в спавне %s: сняты пометки входа в спавн (%d клеток)", spawn, len(near))
        self.temp_block.clear()
        self.targets.clear()

    def _log_departures(self, arena: dict) -> None:
        """Пишем в лог, какие мыши ушли с карты: эвакуация (сдала монеты) или гибель."""
        w = self.world
        if str(arena.get("roundId")) != getattr(self, "_stats_round", None):
            self._stats_round = str(arena.get("roundId"))
            self.stats = {k: 0 for k in self.stats}
            self._prev_mice = {}
        now = {m.id: m for m in w.mice}
        moves = {str(mv.get("mouseId")): mv for mv in arena.get("moves") or []}
        for mid, m in self._prev_mice.items():
            if mid in now:
                continue
            mv = moves.get(mid, {})
            if mv.get("reason") == "recalled" or mv.get("action") == "recall":
                log.info("Отозвана: мышь %s, монет %d", mid[:8], m.coins)
            elif mv.get("alive") is False or mv.get("reason") == "dead" or (not mv and m.hp <= 10):
                self.stats["dead"] += 1
                self.expedition.note_death()
                self.stats["coins_lost"] += m.coins
                log.info("Гибель: мышь %s в %s, потеряно монет %d", mid[:8], mv.get("position", m.pos), m.coins)
            else:
                self.stats["evacuated"] += 1
                self.stats["coins"] += m.coins
                log.info("ЭВАКУАЦИЯ: мышь %s сдала %d монет (+%d очков) в %s. Всего за раунд: %d монет",
                         mid[:8], m.coins, 15 * m.coins + 1, mv.get("position", m.pos), self.stats["coins"])
        self._prev_mice = now

    def learn_from_moves(self, arena: dict) -> None:
        """Сервер сообщает, почему путь обрезан: запоминаем входы в спавн и стены."""
        w = self.world
        ball_hits = {str(e.get("mouseId")) for e in arena.get("trapEvents") or []
                     if isinstance(e, dict) and e.get("type") == "ball"}
        for mv in arena.get("moves") or []:
            reason = mv.get("reason")
            if reason == "trap" and str(mv.get("mouseId")) in ball_hits:
                continue  # это шар, а не люк
            path = self.last_paths.get(str(mv.get("mouseId")))
            steps = int(mv.get("steps", 0) or 0)
            # Люк сервер сообщает только здесь (reason=trap), а не в trapEvents: мышь стоит на нём.
            if reason == "trap" and mv.get("position") is not None:
                w.mark_trap(tuple(mv["position"]), w.turn - 1)
                continue
            # Телепорт переносит мышь, его вход — последняя пройденная клетка пути.
            if reason == "teleport":
                if path and int(mv.get("requested", -1)) == len(path) and steps >= 1:
                    w.mark_trap(path[min(steps, len(path)) - 1], w.turn - 1)
                continue
            if path and int(mv.get("requested", -1)) == len(path):
                # Пройденные клетки проверены (кроме клетки сработавшей ловушки — её помечает mark_trap).
                for c in path[:steps]:
                    w.trodden.add(c)
                if reason == "collision" and steps < len(path):
                    # Клетку заняли — пару ходов туда не идём и меняем цель.
                    self.temp_block[path[steps]] = w.turn + 2
                    self.targets.pop(str(mv.get("mouseId")), None)
            if not path or steps >= len(path) or reason not in ("spawn", "wall"):
                continue
            if int(mv.get("requested", -1)) != len(path):
                continue  # ответ не про наш последний маршрут (move не дошёл) — не учимся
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
        self._log_departures(arena)
        self.mode = read_mode()
        self._frontier = w.frontier()
        # Стоящие на месте мыши (лечение, поворот, нет команды) держат клетку — её тоже считаем занятой.
        self._ends = {m.pos for m in w.mice}
        alive = {m.id for m in w.mice}
        self.targets = {k: v for k, v in self.targets.items() if k in alive}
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

        exp_before = self.expedition.number
        self.expedition.update(w, eta, ROUND_TURNS)
        if self.expedition.number != exp_before and w.spawn_points:
            self._free_own_spawn(w.spawn_points[-1])
        runner = self.ring.pick(w) if self.mode == "ring" else None
        # Команды мышам считаем всегда: если сервер откажет в отзыве, main.py переотправит их без него.
        self.want_recall = bool(self.expedition.recall_now and runner is None)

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
            # Неизвестные клетки тоже можно включать в путь: сервер обрежет его у стены, а мы
            # запомним стену. Без этого мышь, у которой сзади неизвестность, считает себя запертой.
            if c in w.walls or c in w.blocked or c in danger or w.trap_active(c):
                return False
            if self.temp_block.get(c, -1) >= w.turn:
                return False
            return True

        # Предпочитаем клетки, где уже кто-то прошёл (люков там нет); раненая — тем более:
        # люк (−50% HP) её убьёт.
        fresh = RISK_COST if m.hp <= LOW_HP else FRESH_COST

        def cost(c: Cell) -> float:
            return 1.0 if w.is_trodden(c) else fresh
        tree, dist = dijkstra_dist(m.pos, passable, cost, max_cost=SEARCH_RADIUS * fresh)
        stuck = self._is_stuck(m)
        if stuck:
            self.targets.pop(m.id, None)
        turns_left = ROUND_TURNS - w.turn
        exit_cell, exit_anchor, exit_dist = self._exit

        loot: list[Cell] = []
        if m.coins < m.coin_capacity:
            loot += w.coins.keys()
        if m.cheese < m.cheese_capacity:
            loot += w.cheese.keys()
        loot += w.items.keys()
        loot = [c for c in loot if dist.get(c, 0) > 0 and c not in claimed]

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
            if exit_cell in tree and exit_cell != m.pos:
                return self._go(m, tree, exit_cell, claimed)
            # Выход дальше радиуса поиска: идём к самой близкой к центру достижимой клетке, в том
            # числе через неизвестность. Не к «якорю» (ближайшей к центру известной клетке): он
            # бывает тупиком, и мышь с 7 монетами 80 ходов качалась между якорем и дорогой дальше.
            if exit_cell is not None:
                cmd = self._toward(m, tree, exit_cell, claimed)
                if cmd:
                    return cmd

        # Застряла (качается между 2 клетками): сбрасываем цель и пробиваемся к центру.
        if stuck and exit_cell is not None:
            cmd = self._toward(m, tree, exit_cell, claimed)
            if cmd:
                log.info("Мышь %s застряла в %s — иду к центру", m.id[:8], m.pos)
                return cmd

        # 2. Ближайшая добыча, на которую ещё никто не претендует.
        if loot:
            return self._go(m, tree, min(loot, key=dist.__getitem__), claimed)

        # 3. Исследование: граница известной карты, с уклоном к центру (там выход и, судя по
        #    тестам, добыча). Своя клетка не цель: путь к ней пустой и мышь стоит.
        #    Цель держим, пока не дойдём (иначе мышь качается туда-обратно: на тесте 120 ходов).
        kept = self._kept_target(m, dist, w.turn, claimed)
        if kept is not None:
            return self._go(m, tree, kept, claimed, claim_radius=3)
        frontier = [c for c in self._frontier if dist.get(c, 0) > 0 and c not in claimed]
        if frontier:
            center = exit_cell
            if center is None:
                key = dist.__getitem__
            else:
                def key(c: Cell) -> float:
                    return dist[c] + INWARD_K * ((c[0] - center[0]) ** 2 + (c[1] - center[1]) ** 2) ** 0.5
            target = min(frontier, key=key)
            self.targets[m.id] = (target, w.turn)
            return self._go(m, tree, target, claimed, claim_radius=3)

        # 4. Запасной вариант: идти через неизвестность к центру (или как можно дальше).
        others = [c for c in tree if c != m.pos and c not in claimed]
        if others:
            if exit_cell is not None:
                target = min(others, key=lambda c: (c[0] - exit_cell[0]) ** 2 + (c[1] - exit_cell[1]) ** 2)
            else:
                target = max(others, key=dist.__getitem__)
            self.targets[m.id] = (target, w.turn)
            return self._go(m, tree, target, claimed)
        return None

    def _toward(self, m: Mouse, tree: dict, goal: Cell, claimed: set[Cell]) -> dict | None:
        others = [c for c in tree if c != m.pos and c not in claimed]
        if not others:
            return None
        target = min(others, key=lambda c: (c[0] - goal[0]) ** 2 + (c[1] - goal[1]) ** 2)
        return self._go(m, tree, target, claimed)

    def _is_stuck(self, m: Mouse) -> bool:
        h = self._history.setdefault(m.id, [])
        h.append(m.pos)
        del h[:-STUCK_WINDOW]
        return len(h) == STUCK_WINDOW and len(set(h)) <= 2

    def _kept_target(self, m: Mouse, dist: dict, turn: int, claimed: set[Cell]) -> Cell | None:
        """Прошлая цель разведки, если она ещё имеет смысл и её не заняла другая наша мышь."""
        prev = self.targets.get(m.id)
        if prev is None:
            return None
        target, since = prev
        w = self.world
        still_useful = target not in w.passable or target in self._frontier  # неизвестная или граница
        if (dist.get(target, 0) > 0 and still_useful and target not in claimed
                and turn - since <= TARGET_KEEP_TURNS):
            return target
        del self.targets[m.id]
        return None

    # --- помощники ---
    def _exit_steps(self, pos: Cell) -> float:
        exit_cell, anchor, exit_dist = self._exit
        if exit_cell is None:
            return UNKNOWN_EXIT_ETA  # иначе eta=0 и отзыв никогда не выгоден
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
        # Две наши мыши не должны заканчивать ход в одной клетке: сервер укоротит пути обеим
        # (на тесте две мыши так простояли 9 ходов в спавне и потеряли по 90 HP).
        while path and path[-1] in self._ends:
            path.pop()
        if not path:
            return None
        self._ends.add(path[-1])
        tx, ty = target
        for dx in range(-claim_radius, claim_radius + 1):
            for dy in range(-claim_radius, claim_radius + 1):
                claimed.add((tx + dx, ty + dy))
        claimed.add(path[-1])
        return {"id": m.id, "path": [list(c) for c in path]}
