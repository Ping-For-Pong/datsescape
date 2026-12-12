"""Параметризованная ML-стратегия (Genome + TinyMLP) с точным учётом результатов каждого похода."""
from __future__ import annotations

import json
import logging
import math
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bot.combat import (
    _enemy_cheese,
    _enemy_coins,
    _eq_has,
    _find_dash,
    _in_fov_halfplane,
    _total_damage,
    defense_command,
    plan_chase,
    retaliation_risk,
    strike_damage,
)
from bot.expedition import Expedition
from bot.pathfinding import bfs_dist, dijkstra_dist, multi_source_dijkstra, path_from_tree
from bot.world import DIRS, VEC_TO_DIR, Cell, Mouse, World, cell, neighbors

from .genome import Genome, TinyMLP

log = logging.getLogger("ml.policy")

ROUND_TURNS = 900
TRAP_COOLDOWN_COST = 25.0
MAX_BALL_WAIT = 3
BALL_REROUTE_TTL = 20
CAVITY_MIN_UNKNOWN = 20
CENTER_SWEEP_RADIUS = 25
SPAWN_CLEAR_RADIUS = 30
STUCK_WINDOW = 8
IGNORED_FRONTIER_TTL = 20
EXIT_MARGIN = 15
UNKNOWN_EXIT_ETA = 40.0
RING_PATROL = os.environ.get("DATS_RING_PATROL", "1") != "0"
RING_TARGET_DEPTH = 18.0


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _retaliation_risk(
    world: World,
    mouse: Mouse,
    stop: Cell,
    target_id: str,
    target_dies: bool,
    *,
    after_attack: bool = False,
    max_cd: int = 1,
) -> int:
    """Estimate enemy strike damage to a mouse after its dash ends at ``stop``."""
    return retaliation_risk(
        world, mouse, stop, target_id, target_dies, after_attack=after_attack, max_cd=max_cd
    )


@dataclass
class ExpeditionResult:
    genome_id: str
    round_id: str
    expedition_no: int
    start_turn: int
    end_turn: int
    turns: int
    kills: int
    hits: int
    evacuated: int
    coins_evacuated: int
    coins_looted: int
    deaths: int
    recalls: int
    heals: int
    inward_progress: float
    real_points: float
    fitness: float
    traps: int = 0
    coin_depth: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "round_id": self.round_id,
            "expedition_no": self.expedition_no,
            "start_turn": self.start_turn,
            "end_turn": self.end_turn,
            "turns": self.turns,
            "kills": self.kills,
            "hits": self.hits,
            "evacuated": self.evacuated,
            "coins_evacuated": self.coins_evacuated,
            "coins_looted": self.coins_looted,
            "deaths": self.deaths,
            "recalls": self.recalls,
            "heals": self.heals,
            "traps": self.traps,
            "coin_depth": round(self.coin_depth, 2),
            "inward_progress": round(self.inward_progress, 1),
            "real_points": round(self.real_points, 2),
            "fitness": round(self.fitness, 3),
        }


def compute_fitness(
    kills: int,
    hits: int,
    evacuated: int,
    coins_evacuated: int,
    coins_looted: int,
    deaths: int,
    recalls: int,
    inward_progress: float,
    traps: int = 0,
    turns: int = 100,
    coin_depth: float = 0.0,
) -> tuple[float, float]:
    """Вычисляет реальные очки и fitness по штрафу за погибших и отозванных мышей."""
    gross = 15.0 * coins_evacuated + 1.0 * evacuated + 1.0 * kills
    lost = deaths + recalls
    loss_penalty = float(math.ceil(gross * 0.005 * lost)) if gross > 0 and lost > 0 else 0.0
    real_points = max(0.0, gross - loss_penalty)
    eff_turns = max(30, turns)
    pace_bonus = (real_points / eff_turns) * 90.0
    kd_ratio = kills / max(1, lost)
    fitness = (
        real_points
        + 1.2 * kills
        + pace_bonus
        + 2.5 * min(kd_ratio, 3.0)
        + 0.12 * hits
        - 1.10 * deaths
        - 0.70 * recalls
    )
    return real_points, fitness


class MLStrategy:
    """Стратегия, полностью управляемая активным геномом (20 генов + TinyMLP)."""

    def __init__(self, genome: Genome) -> None:
        self.genome: Genome = genome
        self._mlp: TinyMLP = genome.mlp()
        self.world = World()
        self.expedition = Expedition()
        self.want_recall = False
        self._ring_dir = 1
        self._ring_flip_turn = -100
        self.last_paths: dict[str, list[Cell]] = {}
        self.last_dash_paths: dict[str, list[Cell]] = {}
        self._last_dash_targets: dict[str, str] = {}
        self._last_move_turn: int = -1
        self.targets: dict[str, tuple[Cell, int]] = {}
        self.temp_block: dict[Cell, int] = {}
        self._frontier: set[Cell] = set()
        self._ends: set[Cell] = set()
        self._step_occ: set[tuple[int, Cell]] = set()
        self._prev_mice: dict[str, Mouse] = {}
        self._prev_enemies: dict[str, dict[str, Any]] = {}
        self._prev_bags: set[Cell] = set()
        self._checked_bags: dict[str, set[Cell]] = {}
        self._history: dict[str, list[Cell]] = {}
        self._ignored_frontiers: dict[Cell, int] = {}
        self._dead_cavities: set[Cell] = set()
        self._turned_last: set[str] = set()
        self._ball_waits: dict[str, tuple[Cell, int]] = {}
        self._enemy_mem: dict[str, tuple[Cell, str, float, int, int, int]] = {}
        self._stats_round: str | None = None
        self.stats = {"evacuated": 0, "coins": 0, "dead": 0, "coins_lost": 0, "kills": 0, "hits": 0, "traps": 0}

        # Трекинг текущего похода (1 поход = 1 оценка генома в эволюции!)
        self._exp_active = False
        self._exp_no = 0
        self._exp_round = ""
        self._exp_start_turn = 0
        self._exp_turns = 0
        self._exp_kills = 0
        self._exp_hits = 0
        self._exp_evac = 0
        self._exp_coins_evac = 0
        self._exp_coins_peak: dict[str, int] = {}
        self._exp_deaths = 0
        self._exp_recalls = 0
        self._exp_heals = 0
        self._exp_traps = 0
        self._exp_coin_depth = 0.0
        self._exp_start_r: float | None = None
        self._exp_min_r: float | None = None
        self._completed_queue: deque[ExpeditionResult] = deque()

    def set_genome(self, genome: Genome) -> None:
        """Переключить активный геном (вызывается перед новым походом)."""
        self.genome = genome
        self._mlp = genome.mlp()
        self.targets.clear()

    def pop_completed_expedition(self) -> ExpeditionResult | None:
        return self._completed_queue.popleft() if self._completed_queue else None

    def _finish_expedition(self, end_turn: int) -> None:
        if not self._exp_active:
            return
        self._exp_active = False
        if self._exp_turns < 3:
            return  # обрывок при перезапуске не портит статистику генома
        coins_looted = sum(self._exp_coins_peak.values())
        inward = (
            max(0.0, self._exp_start_r - self._exp_min_r)
            if (self._exp_start_r is not None and self._exp_min_r is not None)
            else 0.0
        )
        real_pts, fit = compute_fitness(
            kills=self._exp_kills,
            hits=self._exp_hits,
            evacuated=self._exp_evac,
            coins_evacuated=self._exp_coins_evac,
            coins_looted=coins_looted,
            deaths=self._exp_deaths,
            recalls=self._exp_recalls,
            inward_progress=inward,
            traps=self._exp_traps,
            turns=self._exp_turns,
            coin_depth=self._exp_coin_depth,
        )
        self._completed_queue.append(
            ExpeditionResult(
                genome_id=self.genome.id,
                round_id=self._exp_round,
                expedition_no=self._exp_no,
                start_turn=self._exp_start_turn,
                end_turn=end_turn,
                turns=self._exp_turns,
                kills=self._exp_kills,
                hits=self._exp_hits,
                evacuated=self._exp_evac,
                coins_evacuated=self._exp_coins_evac,
                coins_looted=coins_looted,
                deaths=self._exp_deaths,
                recalls=self._exp_recalls,
                heals=self._exp_heals,
                inward_progress=inward,
                real_points=real_pts,
                fitness=fit,
                traps=self._exp_traps,
                coin_depth=self._exp_coin_depth,
            )
        )

    def _start_expedition(self, round_id: str, turn: int) -> None:
        self._exp_active = True
        self._exp_no += 1
        self._ring_dir = 1 if self._exp_no % 2 == 1 else -1
        self._exp_round = round_id
        self._exp_start_turn = turn
        self._exp_turns = 0
        self._exp_kills = 0
        self._exp_hits = 0
        self._exp_evac = 0
        self._exp_coins_evac = 0
        self._exp_coins_peak = {}
        self._exp_deaths = 0
        self._exp_recalls = 0
        self._exp_heals = 0
        self._exp_traps = 0
        self._exp_coin_depth = 0.0
        ec = self.world.guess_exit()
        if ec is not None and self.world.mice:
            rs = [math.hypot(m.pos[0] - ec[0], m.pos[1] - ec[1]) for m in self.world.mice]
            self._exp_start_r = sum(rs) / len(rs)
            self._exp_min_r = min(rs)
        else:
            self._exp_start_r = None
            self._exp_min_r = None

    def warm_start(self, record_file: Path, round_id: str, before_turn: int) -> int:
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
                    self._learn_from_moves(data)
                    self._prev_mice = {m.id: m for m in self.world.mice}
                    self.expedition.update(self.world, {}, ROUND_TURNS)
                    n += 1
        self.last_paths = {}
        self.last_dash_paths = {}
        self._completed_queue.clear()
        self._exp_active = False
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

    def _account_turn(self, arena: dict) -> None:
        w = self.world
        rid = str(arena.get("roundId"))
        if rid != self._stats_round:
            if self._exp_active:
                self._finish_expedition(w.turn)
            self._stats_round = rid
            self.stats = {k: 0 for k in self.stats}
            self._prev_mice = {}
            self._prev_enemies = {}
            self._prev_bags = set()
            self._checked_bags.clear()
            self._ignored_frontiers.clear()
            self._dead_cavities.clear()
            self._turned_last.clear()
            self._ball_waits.clear()
            self._enemy_mem.clear()
            self._last_dash_targets.clear()

        now = {m.id: m for m in w.mice}
        moves = {str(mv.get("mouseId")): mv for mv in arena.get("moves") or []}
        cur_enemies = {str(e["id"]): e for e in w.enemies if e.get("id")}
        cur_bags = {c for c, k in w.items.items() if k == "bags"}

        # Точный подсчёт попаданий и подтверждённых убийств по прошлым рывкам!
        if self._last_dash_targets and self._last_move_turn == w.turn - 1:
            targeted: dict[str, list[tuple[str, dict[str, Any]]]] = {}
            for mid, eid in self._last_dash_targets.items():
                mv = moves.get(mid, {})
                if mv.get("completed"):
                    targeted.setdefault(eid, []).append((mid, mv))
            for eid, att in targeted.items():
                self.stats["hits"] += len(att)
                if self._exp_active:
                    self._exp_hits += len(att)
                pe = self._prev_enemies.get(eid)
                if not pe or pe.get("position") is None:
                    continue
                ef = str(pe.get("facing", "up"))
                ehp = float(pe.get("hp", 100))
                earmor = _eq_has(pe, "armor")
                dmgs = sorted(
                    [
                        strike_damage(
                            str(mv.get("facing") or (self._prev_mice[mid].facing if mid in self._prev_mice else "up")),
                            ef,
                        )
                        for mid, mv in att
                    ],
                    reverse=True,
                )
                tot = sum(dmgs[1:] if earmor else dmgs)
                ep = cell(pe["position"])
                new_bag = ep in cur_bags and ep not in self._prev_bags
                if eid not in cur_enemies and (tot >= ehp or new_bag):
                    self.stats["kills"] += 1
                    if self._exp_active:
                        self._exp_kills += 1

        # Учёт уходов (отзыв, гибель, эвакуация)
        for mid, m in self._prev_mice.items():
            if mid in now:
                if now[mid].hp > m.hp and self._exp_active:
                    self._exp_heals += 1
                continue
            mv = moves.get(mid, {})
            if mv.get("reason") == "recalled" or mv.get("action") == "recall":
                if self._exp_active:
                    self._exp_recalls += 1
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
                if self._exp_active:
                    self._exp_deaths += 1
            else:
                self.stats["evacuated"] += 1
                self.stats["coins"] += m.coins
                if self._exp_active:
                    self._exp_evac += 1
                    self._exp_coins_evac += m.coins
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
                    if evac_pos in w.exit_zone:
                        w.exit_zone_confirmed = True
                    elif not w.exit_zone_confirmed:
                        w.exit_zone = {evac_pos}
                        w.exit_zone_confirmed = True
                    elif w.exit is not None and max(abs(evac_pos[0] - w.exit[0]), abs(evac_pos[1] - w.exit[1])) <= 4:
                        w.exit_zone.add(evac_pos)

        # Обновление границ похода
        if now and not self._exp_active:
            self._start_expedition(rid, w.turn)
        if self._exp_active:
            if now:
                self._exp_turns += 1
                ec = w.guess_exit()
                cur_coin_depth = 0.0
                for m in w.mice:
                    if m.coins > self._exp_coins_peak.get(m.id, 0):
                        self._exp_coins_peak[m.id] = m.coins
                    if ec is not None:
                        r = math.hypot(m.pos[0] - ec[0], m.pos[1] - ec[1])
                        if self._exp_min_r is None or r < self._exp_min_r:
                            self._exp_min_r = r
                        if m.coins > 0 and self._exp_start_r is not None and self._exp_start_r > 1.0:
                            prog = max(0.0, self._exp_start_r - r) / self._exp_start_r
                            cur_coin_depth += m.coins * prog
                if cur_coin_depth > self._exp_coin_depth:
                    self._exp_coin_depth = cur_coin_depth
            else:
                self._finish_expedition(w.turn)

        self._prev_mice = now
        self._prev_enemies = cur_enemies
        self._prev_bags = cur_bags

    def _learn_from_moves(self, arena: dict) -> None:
        w = self.world
        rid = str(arena.get("roundId"))
        ball_hits = {
            str(e.get("mouseId"))
            for e in arena.get("trapEvents") or []
            if isinstance(e, dict) and e.get("type") == "ball"
        }
        for mv in arena.get("moves") or []:
            reason = mv.get("reason")
            mid = str(mv.get("mouseId"))
            if reason in ("trap", "teleport"):
                self.stats["traps"] += 1
                if self._exp_active and rid == self._exp_round:
                    self._exp_traps += 1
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
            if path and 0 <= steps <= len(path) and (int(mv.get("requested", -1)) == len(path) or steps >= 1):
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
                        stepping_in = (
                            sp is not None
                            and prev_m is not None
                            and manhattan(bad, sp) < manhattan(prev_m.pos, sp)
                        )
                        if (
                            sp is not None
                            and (w.turn - self.expedition.start_turn) <= 10
                            and manhattan(bad, sp) <= 4
                            and (stepping_in or prev_m is None)
                            and any(manhattan(m.pos, sp) <= 2 for m in w.mice)
                        ):
                            self.temp_block[bad] = w.turn + 2
                        else:
                            w.blocked.add(bad)
                    else:
                        w.add_wall(bad)
            elif mv.get("action") == "dash" and reason in ("spawn", "wall"):
                dp = self.last_dash_paths.get(mid)
                if dp and 0 <= steps < len(dp):
                    bad = dp[steps]
                    if reason == "spawn":
                        w.blocked.add(bad)
                    else:
                        w.add_wall(bad)

    def _plan_attacks_ml(self, danger: set[Cell]) -> dict[str, dict]:
        """Атакующие рывки, управляемые генами low_combat_hp, harass_min_dmg, boost_for_kill."""
        w = self.world
        if not w.enemies:
            return {}
        g = self.genome.genes
        low_combat_hp = g["low_combat_hp"]
        harass_min_dmg = g["harass_min_dmg"]
        boost_any_kill = g["boost_for_kill"] >= 0.5

        cmds: dict[str, dict] = {}
        used_stops: set[Cell] = set()
        used_mice: set[str] = set()
        killed_eids: set[str] = set()

        def _eff_hp(e: dict[str, Any]) -> float:
            hp = float(e.get("hp", 100))
            return min(100.0, hp + 50.0) if (_enemy_cheese(e) > 0 and hp <= 75) else hp

        targets = sorted(
            w.enemies,
            key=lambda e: (
                _eq_has(e, "armor"),
                _eff_hp(e),
                int(e.get("dashCooldown", 0) or 0) > 0,
                -_enemy_coins(e),
            ),
        )

        def make_cmd(m: Mouse, eid: str, ep: Cell, steps: list[Cell], need_boost: bool) -> dict[str, Any]:
            cmd: dict[str, Any] = {"id": m.id, "target": eid, "path": [list(c) for c in steps] + [[ep[0], ep[1]]]}
            if need_boost:
                cmd["boost"] = True
            return cmd

        # В фазе 4 враги с cd > 0 И наши мыши с cd > 0 гарантированно не двигаются -> их клетки = 100% dash:collision!
        all_stationary: list[tuple[str, Cell]] = [
            (str(oe.get("id")), cell(oe["position"]))
            for oe in w.enemies
            if oe.get("position") is not None and int(oe.get("dashCooldown", 0) or 0) > 0
        ]
        stationary_allies: set[Cell] = {m.pos for m in w.mice if m.dash_cooldown > 0}
        all_enemy_pos: list[tuple[str, Cell]] = [
            (str(oe.get("id")), cell(oe["position"]))
            for oe in w.enemies
            if oe.get("position") is not None
        ]

        # Проход 1: гарантированные убийства с учётом хила врага сыром, поворота врага в фазе 3 и РЕАЛЬНОГО риска ответки.
        for e in targets:
            if int(e.get("immunityTurns", 0) or 0) > 0 or e.get("position") is None:
                continue
            eid = str(e["id"])
            ep = cell(e["position"])
            eff_hp = _eff_hp(e)
            e_armor = _eq_has(e, "armor")
            e_coins = _enemy_coins(e)
            e_cd = int(e.get("dashCooldown", 0) or 0)
            blk_stops = {p for oeid, p in all_stationary if oeid != eid} | stationary_allies
            other_e_pos = {p for oeid, p in all_enemy_pos if oeid != eid}
            safe_options: list[tuple[Mouse, list[Cell], bool, int, int, int, int]] = []
            for m in w.mice:
                if m.id in used_mice:
                    continue
                res = _find_dash(w, m, e, danger, used_stops, blocked_stops=blk_stops)
                if res is None:
                    continue
                steps, need_boost, dmg = res
                if need_boost and not boost_any_kill and e_coins < 2:
                    continue
                stop = steps[-1] if steps else m.pos
                risk_now = _retaliation_risk(w, m, stop, eid, target_dies=True, after_attack=True, max_cd=0)
                if risk_now >= m.hp:
                    continue  # не идём в суицидальный размен 1-в-1 (лучше развернуться и выжить!)
                risk_2t = _retaliation_risk(w, m, stop, eid, target_dies=True, after_attack=True, max_cd=1)
                # Не срываем свежий длинный иммунитет спавна (4+ ходов) под мгновенный фокус >=70 HP ради пустого килла.
                if m.immunity_turns >= 4 and risk_now >= 70 and e_coins < 2:
                    continue
                stop_crowded = 1 if (stop != m.pos and stop in other_e_pos) else 0
                safe_options.append((m, steps, need_boost, dmg, risk_now, risk_2t, stop_crowded))
            if not safe_options:
                continue
            safe_options.sort(key=lambda o: (o[6], o[4] > 0, -o[3], o[4], o[5], o[2], len(o[1])))
            if e_armor and len(safe_options) >= 2:
                weakest = min(safe_options, key=lambda o: (o[6], o[4] > 0, o[3], o[4], o[2]))
                ordered_opts = [weakest] + [o for o in safe_options if o is not weakest]
            else:
                ordered_opts = safe_options
            chosen: list[tuple[Mouse, list[Cell], bool, int, int, int, int]] = []
            stops_local: set[Cell] = set()
            total_dmg = 0
            armor_left = e_armor
            for opt in ordered_opts:
                m, steps, need_boost, dmg, _, _, _ = opt
                stop = steps[-1] if steps else m.pos
                if stop in stops_local:
                    continue
                chosen.append(opt)
                stops_local.add(stop)
                if armor_left:
                    armor_left = False
                else:
                    total_dmg += dmg
                if total_dmg >= eff_hp:
                    break

            # Анти-поворот в фазе 3: враг с cd > 0 и >20 HP часто режет 1 удар (30->20 / 50->20);
            # добавляем 2-ю безопасную мышь, чтобы убийство было 100% неблокируемым!
            if total_dmg >= eff_hp and chosen and e_cd > 0 and eff_hp > 20:
                facings = [o[0].facing for o in chosen]
                worst_after_turn = min(_total_damage(facings, f, e_armor) for f in DIRS)
                if worst_after_turn < eff_hp:
                    for opt in ordered_opts:
                        if opt in chosen:
                            continue
                        m2, steps2, need_boost2, _, risk_now2, _, crowded2 = opt
                        stop2 = steps2[-1] if steps2 else m2.pos
                        if stop2 in stops_local or need_boost2 or risk_now2 >= m2.hp or crowded2:
                            continue
                        new_worst = min(_total_damage(facings + [m2.facing], f, e_armor) for f in DIRS)
                        if new_worst > worst_after_turn:
                            chosen.append(opt)
                            stops_local.add(stop2)
                            facings.append(m2.facing)
                            worst_after_turn = new_worst
                            if worst_after_turn >= eff_hp:
                                break

            if total_dmg >= eff_hp and chosen:
                for m, steps, need_boost, _, _, _, _ in chosen:
                    stop = steps[-1] if steps else m.pos
                    cmds[m.id] = make_cmd(m, eid, ep, steps, need_boost)
                    used_mice.add(m.id)
                    used_stops.add(stop)
                killed_eids.add(eid)

        # Проход 2: БЕСПОЩАДНЫЙ ФОКУС-ОГОНЬ всех оставшихся здоровых cd==0 мышей в ОДНУ цель!
        # В 50-командном FFA нельзя ждать risk_now == 0 (иначе команда стоит и умирает без урона):
        # запрещаем только прямой суицид (risk_now >= m.hp) и срыв длинного иммунитета (>=2).
        courier_coins = int(round(g.get("courier_coins", 3.0)))
        rem_hp: dict[str, float] = {
            str(e["id"]): _eff_hp(e) for e in targets if str(e["id"]) not in killed_eids and e.get("position") is not None
        }
        focused_eids: set[str] = set()
        for m in w.mice:
            if m.id in used_mice or m.dash_cooldown > 0:
                continue
            if m.immunity_turns >= 2:
                continue  # не тратим длинный иммунитет спавна на нелетальный харасс!
            if m.hp <= low_combat_hp and not m.has_armor:
                continue
            if m.coins >= courier_coins or m.coins >= m.coin_capacity:
                continue
            best: tuple[float, dict[str, Any], Cell, str, int] | None = None
            for e in targets:
                eid = str(e["id"])
                if eid in killed_eids or int(e.get("immunityTurns", 0) or 0) > 0 or e.get("position") is None:
                    continue
                blk_stops = {p for oeid, p in all_stationary if oeid != eid} | stationary_allies
                res = _find_dash(w, m, e, danger, used_stops, blocked_stops=blk_stops)
                if res is None:
                    continue
                steps, need_boost, dmg = res
                if need_boost or dmg < harass_min_dmg:
                    continue
                ep = cell(e["position"])
                stop = steps[-1] if steps else m.pos
                risk_now = _retaliation_risk(w, m, stop, eid, target_dies=False, after_attack=True, max_cd=0)
                if risk_now >= m.hp:
                    continue
                e_armor = _eq_has(e, "armor")
                other_e_pos = {p for oeid, p in all_enemy_pos if oeid != eid}
                crowded = 1 if (stop != m.pos and stop in other_e_pos) else 0
                eff_dmg = 15 if e_armor else dmg
                focus_bonus = 65.0 if eid in focused_eids else 0.0
                score = (
                    eff_dmg + focus_bonus + (100.0 - rem_hp.get(eid, 100.0)) * 0.7
                    + _enemy_coins(e) * 10.0 - crowded * 35.0 - len(steps) * 0.4 - risk_now * 0.35
                )
                if best is None or score > best[0]:
                    best = (score, make_cmd(m, eid, ep, steps, False), stop, eid, eff_dmg)
            if best is not None:
                cmds[m.id] = best[1]
                used_mice.add(m.id)
                used_stops.add(best[2])
                focused_eids.add(best[3])
                rem_hp[best[3]] = max(0.0, rem_hp.get(best[3], 100.0) - best[4])
                if rem_hp[best[3]] <= 0.0:
                    killed_eids.add(best[3])
        return cmds

    def _update_enemy_memory(self) -> list[tuple[Cell, str, float, int, int]]:
        w = self.world
        turn = w.turn
        ttl = int(round(self.genome.genes["enemy_mem_ttl"]))
        vis_near = {c for c in w.passable if any(abs(c[0] - m.pos[0]) + abs(c[1] - m.pos[1]) <= 6 for m in w.mice)}
        seen_ids: set[str] = set()
        for e in w.enemies:
            if e.get("position") is None:
                continue
            eid = str(e.get("id"))
            seen_ids.add(eid)
            self._enemy_mem[eid] = (
                cell(e["position"]),
                str(e.get("facing", "up")),
                float(e.get("hp", 100)),
                _enemy_coins(e),
                int(e.get("immunityTurns", 0) or 0),
                turn,
            )
        prey: list[tuple[Cell, str, float, int, int]] = []
        expired: list[str] = []
        for eid, (ep, ef, ehp, ecoins, eimm, seen_t) in self._enemy_mem.items():
            age = turn - seen_t
            if age > ttl or (eid not in seen_ids and ep in vis_near and age >= 1):
                expired.append(eid)
                continue
            prey.append((ep, ef, ehp, ecoins, max(0, eimm - age)))
        for eid in expired:
            del self._enemy_mem[eid]
        return prey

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

        raw, opened = [], []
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
        inward_k = self.genome.genes["inward_k"]
        seeds: list[tuple[float, Cell]] = []
        w = self.world
        if RING_PATROL and exit_cell is not None and w.map_size is not None and w.mice:
            cx, cy = w.map_size[0] // 2, w.map_size[1] // 2
            radius = float(min(cx, cy))
            pack_x = sum(m.pos[0] for m in w.mice) / len(w.mice)
            pack_y = sum(m.pos[1] for m in w.mice) / len(w.mice)
            theta = math.atan2(pack_y - cy, pack_x - cx) + self._ring_dir * 0.22
            ring_depth = min(RING_TARGET_DEPTH, radius * 0.045)
            target_r = max(40.0, radius - ring_depth)
            tx, ty = cx + target_r * math.cos(theta), cy + target_r * math.sin(theta)
            candidates = {f for f in usable_fr if f in allowed}
            candidates.update(
                c for c in allowed
                if math.hypot(c[0] - cx, c[1] - cy) >= radius - ring_depth - 12.0
            )

            def ring_cost(c: Cell) -> float:
                r_cell = math.hypot(c[0] - cx, c[1] - cy)
                return math.hypot(c[0] - tx, c[1] - ty) * 2.5 + max(0.0, target_r - 6.0 - r_cell) * 3.5 + max(0.0, r_cell - (target_r + 5.0)) * 3.5

            seeds = [(ring_cost(c), c) for c in sorted(candidates, key=ring_cost)[:15]]
            if seeds:
                return seeds
        if reachable_exits:
            for ec in reachable_exits:
                seeds.append((0.0, ec))
            ex, ey = exit_cell if exit_cell is not None else next(iter(reachable_exits))
            for f in usable_fr:
                seeds.append((inward_k * math.hypot(f[0] - ex, f[1] - ey) + 5.0, f))
        elif exit_cell is not None:
            ex, ey = exit_cell
            for f in usable_fr:
                seeds.append((inward_k * math.hypot(f[0] - ex, f[1] - ey), f))
        else:
            for f in usable_fr:
                seeds.append((0.0, f))
        return seeds

    def _score_candidate(
        self,
        m: Mouse,
        exit_cell: Cell | None,
        ally_ratio: float,
        min_enemy_dist: float,
        base_utility: float,
        risk_flag: float,
    ) -> float:
        """Комбинирует базовый тактический приоритет с оценкой нейросети TinyMLP."""
        d_center = math.hypot(m.pos[0] - exit_cell[0], m.pos[1] - exit_cell[1]) if exit_cell else 300.0
        feats = [
            m.hp / 100.0,
            m.coins / 7.0,
            m.cheese / 4.0,
            1.0 if m.has_armor else 0.0,
            1.0 if m.has_cap else 0.0,
            min(1.0, d_center / 450.0),
            max(-1.0, min(1.0, ally_ratio)),
            min(1.0, min_enemy_dist / 25.0),
            max(-2.0, min(2.0, base_utility)),
            risk_flag,
        ]
        return base_utility + self._mlp.forward(feats)

    def decide(self, arena: dict) -> list[dict]:
        w = self.world
        w.update(arena)
        self._learn_from_moves(arena)
        self._account_turn(arena)
        self._frontier = w.frontier()

        g = self.genome.genes
        fresh_cost = g["fresh_cost"]
        risk_cost = self.genome.risk_cost()
        follower_fresh = self.genome.follower_fresh_cost()
        courier_coins = int(round(g.get("courier_coins", 3.0)))
        ball_soft_cost = g["ball_soft_cost"]
        heal_below = g["heal_below"]
        low_combat_hp = g["low_combat_hp"]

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

        exit_cell = w.guess_exit()
        exit_cells = w.exit_cells()

        def build_allowed() -> tuple[set[Cell], set[Cell]]:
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
            fresh_cost=fresh_cost, trap_cost=TRAP_COOLDOWN_COST,
            query_cells=query, soft_danger=danger, soft_cost=ball_soft_cost,
        )

        def pick_scout_and_fields() -> tuple[
            str | None,
            tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]] | None,
            tuple[dict[Cell, float], dict[Cell, Cell | None], dict[Cell, Cell]] | None,
        ]:
            # Точка-разведчик (1 здоровая мышь, приоритет кепке): открывает новые клетки;
            # остальные (ведомые + раненые + курьеры) идут гуськом по проверенной колее trodden!
            scout_cands = [
                m for m in w.mice
                if m.hp > low_combat_hp + 5 and m.coins < courier_coins and m.coins < m.coin_capacity
            ]
            sid = (
                min(scout_cands, key=lambda m: (not m.has_cap, pot.get(m.pos, 9999.0))).id
                if scout_cands
                else None
            )
            cautious_mice = {
                m.pos for m in w.mice
                if m.hp <= low_combat_hp + 5 or m.coins >= courier_coins or m.coins >= m.coin_capacity
            }
            follower_mice = {
                m.pos for m in w.mice
                if m.id != sid and m.pos not in cautious_mice
            }
            use_follower = bool(follower_mice) and follower_fresh > fresh_cost + 0.05
            merge_fields = bool(cautious_mice) and use_follower and abs(follower_fresh - risk_cost) <= 0.12
            if merge_fields:
                shared = multi_source_dijkstra(
                    seeds, allowed, trodden, trap_all,
                    fresh_cost=risk_cost, trap_cost=TRAP_COOLDOWN_COST,
                    query_cells=cautious_mice | follower_mice,
                    soft_danger=danger, soft_cost=ball_soft_cost,
                )
                return sid, shared, shared
            w_field = (
                multi_source_dijkstra(
                    seeds, allowed, trodden, trap_all,
                    fresh_cost=risk_cost, trap_cost=TRAP_COOLDOWN_COST,
                    query_cells=cautious_mice,
                    soft_danger=danger, soft_cost=ball_soft_cost,
                )
                if cautious_mice
                else None
            )
            f_field = (
                multi_source_dijkstra(
                    seeds, allowed, trodden, trap_all,
                    fresh_cost=follower_fresh, trap_cost=TRAP_COOLDOWN_COST,
                    query_cells=follower_mice,
                    soft_danger=danger, soft_cost=ball_soft_cost,
                )
                if use_follower
                else None
            )
            return sid, w_field, f_field

        scout_id, wounded_field, follower_field = pick_scout_and_fields()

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
        if self.expedition.number != exp_before and w.spawn_points:
            self._free_own_spawn(w.spawn_points[-1])
            allowed, reachable_exits = build_allowed()
            usable_fr = self._usable_frontiers(allowed, active_traps, exit_cell)
            seeds = self._make_seeds(exit_cell, allowed, usable_fr, reachable_exits)
            pot, nxt, src = multi_source_dijkstra(
                seeds, allowed, trodden, trap_all,
                fresh_cost=fresh_cost, trap_cost=TRAP_COOLDOWN_COST,
                query_cells=query, soft_danger=danger, soft_cost=ball_soft_cost,
            )
            scout_id, wounded_field, follower_field = pick_scout_and_fields()

        prey = self._update_enemy_memory()
        fighters = sum(
            (1.0 if (m.dash_cooldown <= 1 or m.immunity_turns > 0) else 0.35)
            for m in w.mice
            if m.hp > low_combat_hp or m.has_armor or m.immunity_turns > 0
        )
        near_enemies = sum(
            1
            for ep, _, _, _, eimm in prey
            if eimm <= 3 and any(abs(ep[0] - m.pos[0]) + abs(ep[1] - m.pos[1]) <= 14 for m in w.mice)
        )
        outnumbered = near_enemies >= fighters + int(round(g["outnumbered_margin"]))
        enemy_nearby = any(
            eimm <= 3 and abs(ep[0] - m.pos[0]) + abs(ep[1] - m.pos[1]) <= 18
            for ep, _, _, _, eimm in prey
            for m in w.mice
        )
        all_wounded = bool(w.mice) and all(m.hp <= low_combat_hp + 5 and m.immunity_turns == 0 for m in w.mice)
        # Ген recall_aggression управляет, насколько охотно мы отзываем слабый огрызок отряда.
        extra_recall = (
            g["recall_aggression"] >= 0.65
            and 0 < len(w.mice) < self.expedition.recall_threshold
            and sum(m.coins for m in w.mice) == 0
            and all_wounded
            and (ROUND_TURNS - w.turn) > 120
        )
        keep_fighting = enemy_nearby and not outnumbered and not all_wounded
        if RING_PATROL:
            doomed_remnant = (
                0 < len(w.mice) < self.expedition.recall_threshold
                and sum(m.coins for m in w.mice) == 0
                and all(m.hp <= (50 if len(w.mice) == 1 else 35) and m.cheese == 0 and not m.has_armor for m in w.mice)
                and ROUND_TURNS - w.turn > 120
            )
            self.want_recall = bool((self.expedition.recall_now or extra_recall or doomed_remnant) and doomed_remnant)
        else:
            self.want_recall = bool((self.expedition.recall_now or extra_recall) and not keep_fighting)

        attack_cmds = self._plan_attacks_ml(danger)
        self._ends = set()
        self._step_occ = set()
        claimed: set[Cell] = set()
        claimed_flanks: set[tuple[Cell, int]] = set()
        commands: list[dict] = []
        next_turned: set[str] = set()
        pre_cmds: dict[str, dict] = {}

        for m in w.mice:
            if m.id in attack_cmds:
                pre_cmds[m.id] = attack_cmds[m.id]
                p = attack_cmds[m.id].get("path") or []
                self._ends.add(tuple(p[-2]) if len(p) >= 2 else m.pos)
                continue
            if (m.hp <= heal_below and m.cheese > 0) or (m.hp <= 75 and m.cheese >= 2):
                pre_cmds[m.id] = {"id": m.id, "heal": 1}
                self._ends.add(m.pos)
                continue
            def_cmd = defense_command(w, m, turned_last_turn=(m.id in self._turned_last))
            if def_cmd is not None:
                pre_cmds[m.id] = def_cmd
                self._ends.add(m.pos)
                if "facing" in def_cmd:
                    next_turned.add(m.id)

        pack_center: Cell | None = None
        ready_center: Cell | None = None
        if w.mice:
            pack_center = (
                round(sum(m.pos[0] for m in w.mice) / len(w.mice)),
                round(sum(m.pos[1] for m in w.mice) / len(w.mice)),
            )
            ready_allies = [m for m in w.mice if m.dash_cooldown <= 1 and (m.hp > low_combat_hp or m.has_armor)]
            if ready_allies:
                ready_center = (
                    round(sum(m.pos[0] for m in ready_allies) / len(ready_allies)),
                    round(sum(m.pos[1] for m in ready_allies) / len(ready_allies)),
                )
        squad_norm = max(5.0, float(self.expedition.initial or 7))
        ally_ratio = (fighters - near_enemies) / squad_norm

        ready_enemy_positions = [
            cell(e["position"])
            for e in w.enemies
            if e.get("position") is not None and int(e.get("dashCooldown", 0) or 0) <= 1
        ]

        ordered = sorted(w.mice, key=lambda m: pot.get(m.pos, 9999.0))
        for m in ordered:
            if m.id in pre_cmds:
                commands.append(pre_cmds[m.id])
                continue
            under_threat = (
                m.immunity_turns == 0
                and any(manhattan(m.pos, ep) <= 13 for ep in ready_enemy_positions)
            )
            skip_cohesion = under_threat and (
                (m.hp <= low_combat_hp and not m.has_armor) or m.dash_cooldown >= 2
            )
            if (
                RING_PATROL
                and not skip_cohesion
                and not enemy_nearby
                and pack_center is not None
                and len(w.mice) >= 2
                and math.hypot(m.pos[0] - pack_center[0], m.pos[1] - pack_center[1]) > 7.5
            ):
                cohesion_tree, _ = bfs_dist(
                    m.pos,
                    lambda c: c in allowed and c not in danger and c not in active_traps and c not in temp_blocked,
                    max_dist=40,
                )
                safe_cells = [
                    c for c in cohesion_tree
                    if c != m.pos and c not in self._ends and c not in danger_next and w.is_free(c)
                ]
                target = min(
                    safe_cells,
                    key=lambda c: math.hypot(c[0] - pack_center[0], c[1] - pack_center[1]),
                    default=None,
                )
                cmd = self._go_from_tree(m, cohesion_tree, target, claimed) if target is not None else None
                if cmd is not None:
                    for step_idx, pt in enumerate(cmd["path"]):
                        self._step_occ.add((step_idx, tuple(pt)))
                    self._ends.add(tuple(cmd["path"][-1]))
                    commands.append(cmd)
                    continue
            is_courier = not RING_PATROL and (m.coins >= courier_coins or m.coins >= m.coin_capacity)
            is_cautious = m.hp <= low_combat_hp + 5 or is_courier
            if is_cautious and wounded_field is not None:
                m_pot, m_nxt, m_src = wounded_field
                m_fresh = risk_cost
            elif m.id != scout_id and follower_field is not None:
                m_pot, m_nxt, m_src = follower_field
                m_fresh = follower_fresh
            else:
                m_pot, m_nxt, m_src = (pot, nxt, src)
                m_fresh = fresh_cost
            cmd = self._decide_mouse(
                m, m_pot, m_nxt, m_src, exit_cell, exit_cells, reachable_exits,
                prey, outnumbered, ally_ratio, ready_center or pack_center, danger, danger_next,
                active_traps, trap_all, temp_blocked, allowed, trodden, usable_fr,
                claimed, claimed_flanks, eta[m.id], m_fresh, is_courier,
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
        self._last_move_turn = w.turn
        self.last_paths = {
            c["id"]: [tuple(p) for p in c["path"]] for c in commands if c.get("path") and "target" not in c
        }
        self.last_dash_paths = {
            c["id"]: [tuple(p) for p in c["path"][:-1]]
            for c in commands
            if c.get("path") and "target" in c and len(c["path"]) >= 2
        }
        self._last_dash_targets = {c["id"]: str(c["target"]) for c in commands if "target" in c}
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
        ally_ratio: float,
        pack_center: Cell | None,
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
        mouse_fresh: float,
        is_courier: bool,
    ) -> dict | None:
        w = self.world
        g = self.genome.genes
        turns_left = ROUND_TURNS - w.turn
        low_combat_hp = g["low_combat_hp"]
        fresh = mouse_fresh
        loot_radius = g["loot_radius"]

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

        local_tree, local_dist = dijkstra_dist(m.pos, passable, local_cost, max_cost=max(18.0, loot_radius) * fresh)
        evac_coins_min = int(round(g["evac_coins_min"]))
        tight_home = not RING_PATROL and m.coins > 0 and turns_left < eta + EXIT_MARGIN
        full_home = not RING_PATROL and (
            (m.coins >= m.coin_capacity or m.coins >= evac_coins_min + 3) and bool(reachable_exits)
        )

        avoid_empty_exit = (
            not RING_PATROL
            and bool(reachable_exits)
            and m.coins < evac_coins_min
            and not self.expedition.returning
            and turns_left > 60
            and min(manhattan(m.pos, ec) for ec in reachable_exits) <= m.speed + 4
        )

        # 1. Мгновенная сдача монет на свободную клетку зоны 5×5 (безусловный максимум очков!)
        want_evac_now = not RING_PATROL and (
            m.coins >= evac_coins_min or self.expedition.returning or turns_left <= 60
        )
        if reachable_exits and not avoid_empty_exit and want_evac_now:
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

        # 2. Генерируем кандидатов-действий и оцениваем их через гены + TinyMLP!
        min_enemy_dist = (
            min(manhattan(m.pos, ep) for ep, _, _, _, _ in prey) if prey else 30.0
        )
        candidates: list[tuple[float, dict[str, Any], Cell | None]] = []

        # Кандидат A: Сыр для отхила (если ранен)
        if m.hp <= low_combat_hp + 10 and m.cheese == 0 and not tight_home:
            best_ch = None
            for c in w.cheese:
                if c not in claimed and c not in danger_next and c in local_dist and local_dist[c] > 0:
                    if best_ch is None or local_dist[c] < best_ch[0]:
                        best_ch = (local_dist[c], c)
            if best_ch is not None:
                p = path_from_tree(local_tree, best_ch[1])[: m.speed]
                cmd = self._preview_path(m, p)
                if cmd is not None:
                    base_u = 1.8 - best_ch[0] * 0.04
                    sc = self._score_candidate(m, exit_cell, ally_ratio, min_enemy_dist, base_u, 0.0)
                    candidates.append((sc, cmd, best_ch[1]))

        # Кандидат B: Кайтинг / отход при критическом HP ИЛИ на перезарядке рывка (cd >= 2)!
        if m.immunity_turns == 0 and w.enemies:
            near_threat_info = [
                (cell(e["position"]), str(e.get("facing", "")))
                for e in w.enemies
                if e.get("position") is not None
                and manhattan(m.pos, cell(e["position"])) <= 13
                and int(e.get("dashCooldown", 0) or 0) <= 1
            ]
            wounded_retreat = m.hp <= low_combat_hp and not m.has_armor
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
                rcands = [
                    c for c in local_tree if c in w.passable and c != m.pos and c not in self._ends and c not in danger_next
                ]
                if rcands:
                    def _kite_score(c: Cell) -> float:
                        md = min(manhattan(c, ep) for ep in near_threats)
                        ally_pull = (
                            -0.45 * manhattan(c, pack_center)
                            if (pack_center is not None and md >= 6)
                            else 0.0
                        )
                        out_bonus = 4.0 if md >= 12 else 0.0
                        return md + out_bonus + (2.5 if w.is_trodden(c) else 0.0) + ally_pull

                    best_r = max(rcands, key=_kite_score)
                    if min(manhattan(best_r, ep) for ep in near_threats) > min(manhattan(m.pos, ep) for ep in near_threats):
                        cmd = self._preview_path(m, path_from_tree(local_tree, best_r)[: m.speed])
                        if cmd is not None:
                            if wounded_retreat:
                                # Критически раненая мышь под угрозой отступает БЕЗУСЛОВНО (TinyMLP не должен
                                # тащить 20-HP мышь обратно в врага!).
                                claimed.add(tuple(cmd["path"][-1]))
                                return cmd
                            sc = self._score_candidate(m, exit_cell, ally_ratio, min_enemy_dist, 1.55, -0.5)
                            candidates.append((sc, cmd, None))

        # Кандидат C: Охота и окружение врага (ТОЛЬКО готовые к рывку cd <= 1 или неуязвимые скауты!).
        can_hunt = (
            (m.hp > low_combat_hp or m.has_armor or m.immunity_turns >= 2)
            and (m.dash_cooldown <= 1 or m.immunity_turns >= 2)
            and not is_courier
        )
        hunt_prey = [p for p in prey if p[2] <= 50] if outnumbered else prey
        chase_rad = g["chase_radius"]
        hunt_prey = [p for p in hunt_prey if manhattan(m.pos, p[0]) <= chase_rad]
        if can_hunt and hunt_prey and not tight_home and not full_home:
            chase_cmd = plan_chase(
                w, m, hunt_prey, danger, active_traps, temp_blocked, self._ends, claimed_flanks,
                step_occ=self._step_occ,
            )
            if chase_cmd is not None:
                base_u = g["chase_weight"] * (1.2 - min_enemy_dist / max(10.0, chase_rad) * 0.5)
                sc = self._score_candidate(m, exit_cell, ally_ratio, min_enemy_dist, base_u, 0.7)
                candidates.append((sc, chase_cmd, None))

        # Кандидат D: Подбор боевого лута (броня, сапоги, сыр, мешки, монеты; курьер берёт только попутный!)
        if not tight_home:
            loot_res = self._pick_loot(
                m, local_dist, pot, claimed, danger_next, max_detour=(3.5 if is_courier else None)
            )
            if loot_res is not None:
                loot_c, loot_val = loot_res
                cmd = self._preview_path(m, path_from_tree(local_tree, loot_c)[: m.speed])
                if cmd is not None:
                    base_u = min(1.85, loot_val / (5.0 if RING_PATROL else 10.0))
                    sc = self._score_candidate(m, exit_cell, ally_ratio, min_enemy_dist, base_u, 0.1)
                    candidates.append((sc, cmd, loot_c))

        # Кандидат E: Марш к центру / верность текущей ветке (плюс спринт курьера и притяжение к стае)
        if not avoid_empty_exit:
            march_cmd = self._march_inward(
                m, pot, nxt, src, local_tree, local_dist, exit_cell, exit_cells, reachable_exits,
                danger, active_traps, temp_blocked, allowed, trodden, trap_all, usable_fr, fresh,
            )
            if march_cmd is not None:
                # Плотный строй фаланги (как у топ-команд с 85-92 avgHP и sprd=2.2..3.9!):
                # передняя мышь не убегает далеко от стаи (чтобы не попадать 2v6 в чужую фалангу!).
                if RING_PATROL and len(w.mice) >= 3 and pack_center is not None and march_cmd.get("path"):
                    mp = [tuple(pt) for pt in march_cmd["path"]]
                    d_now_c = math.hypot(m.pos[0] - pack_center[0], m.pos[1] - pack_center[1])
                    while len(mp) > 2:
                        d_end_c = math.hypot(mp[-1][0] - pack_center[0], mp[-1][1] - pack_center[1])
                        if d_end_c <= 5.5 or d_end_c <= d_now_c:
                            break
                        if mp[-2] not in self._ends:
                            mp.pop()
                        else:
                            break
                    march_cmd = {"id": m.id, "path": [list(pt) for pt in mp]}
                cohesion_bonus = 0.0
                if not is_courier and pack_center is not None and march_cmd.get("path"):
                    end = tuple(march_cmd["path"][-1])
                    d_now = manhattan(m.pos, pack_center)
                    d_end = manhattan(end, pack_center)
                    if d_now > 10 and d_end < d_now:
                        cohesion_bonus = g["pack_cohesion"] * 0.25
                base_u = (1.65 if (full_home or tight_home or is_courier) else 0.75) + cohesion_bonus
                sc = self._score_candidate(m, exit_cell, ally_ratio, min_enemy_dist, base_u, 0.2)
                candidates.append((sc, march_cmd, None))

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            _, best_cmd, claim_target = candidates[0]
            if claim_target is not None:
                claimed.add(claim_target)
            if best_cmd.get("path"):
                claimed.add(tuple(best_cmd["path"][-1]))
            return best_cmd

        # Запасные шаги: ближайшая граница / уход от шара / любой безопасный шаг.
        fr_near = [c for c in self._frontier if local_dist.get(c, 0) > 0 and c not in claimed]
        if fr_near:
            target = min(fr_near, key=local_dist.__getitem__)
            cmd = self._go_from_tree(m, local_tree, target, claimed)
            if cmd is not None:
                return cmd
        if m.pos in danger:
            return self._escape_ball(m, danger, active_traps, temp_blocked)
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

    def _pick_loot(
        self,
        m: Mouse,
        local_dist: dict[Cell, float],
        pot: dict[Cell, float],
        claimed: set[Cell],
        danger_next: set[Cell],
        max_detour: float | None = None,
    ) -> tuple[Cell, float] | None:
        w = self.world
        g = self.genome.genes
        max_range = g["loot_radius"]
        detour_limit = max_detour if max_detour is not None else max_range
        base_pot = pot.get(m.pos)
        needs_gear = not (m.has_boots and m.has_belt and m.has_cap and m.has_armor)
        best: tuple[Cell, float] | None = None

        avoid_enemy_loot = m.immunity_turns == 0 and (m.dash_cooldown >= 2 or (m.hp <= 60 and not m.has_armor))
        hot_enemies = (
            [
                cell(e["position"])
                for e in w.enemies
                if e.get("position") is not None and int(e.get("dashCooldown", 0) or 0) == 0
            ]
            if avoid_enemy_loot
            else []
        )

        def evaluate(c: Cell, val: float, item_max_detour: float | None = None) -> None:
            nonlocal best
            if val <= 0 or c in claimed or c in danger_next:
                return
            if hot_enemies and any(manhattan(c, ep) <= 9 for ep in hot_enemies):
                return
            d = local_dist.get(c)
            if d is None or d <= 0 or d > max_range:
                return
            detour = (d + pot[c] - base_pot) if (base_pot is not None and c in pot) else d
            allowed_detour = detour_limit if item_max_detour is None else min(detour_limit, item_max_detour)
            if detour > allowed_detour:
                return
            score = val / (2.0 + max(0.0, detour))
            if best is None or score > best[1]:
                best = (c, score)

        if m.coins < m.coin_capacity:
            cv = g["coin_value"]
            for c, amt in w.coins.items():
                evaluate(c, min(amt, m.coin_capacity - m.coins) * cv, 2.0 if RING_PATROL else None)

        checked = self._checked_bags.get(m.id, set())
        bv = g["bag_value"]
        for c, kind in w.items.items():
            if kind == "bags":
                if c not in checked and (m.coins < m.coin_capacity or needs_gear or m.cheese < m.cheese_capacity):
                    bag_v = max(bv, 22.0) if RING_PATROL else bv
                    evaluate(c, bag_v, 6.0 if RING_PATROL else None)
            else:
                have = (
                    (kind == "boots" and m.has_boots)
                    or (kind == "belts" and m.has_belt)
                    or (kind == "armors" and m.has_armor)
                    or (kind == "caps" and m.has_cap)
                )
                if not have:
                    if RING_PATROL:
                        # В кольцевом PvP сапоги (+2 к рывку = 13!) и броня (+50 HP!) критически повышают K/D!
                        gear_val = {
                            "boots": max(bv, 32.0),
                            "armors": max(bv, 28.0),
                            "caps": max(bv, 16.0),
                            "belts": bv * 0.7,
                        }.get(kind, bv)
                        evaluate(c, gear_val, 8.0)
                    else:
                        item_value = bv * (1.15 if kind == "caps" else 0.85)
                        evaluate(c, item_value)

        if m.cheese < m.cheese_capacity:
            ch_val = g["cheese_value"] * (1.0 if m.cheese == 0 else 0.5)
            if RING_PATROL:
                ch_val = max(ch_val, 26.0 if (m.cheese == 0 or m.hp <= 75) else 14.0)
            for c in w.cheese:
                evaluate(c, ch_val, 8.0 if RING_PATROL else None)

        return best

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

    def _march_inward(
        self,
        m: Mouse,
        pot: dict[Cell, float],
        nxt: dict[Cell, Cell | None],
        src: dict[Cell, Cell],
        local_tree: dict[Cell, Cell | None],
        local_dist: dict[Cell, float],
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
    ) -> dict | None:
        w = self.world
        g = self.genome.genes
        loyalty = g["branch_loyalty"]
        inward_k = g["inward_k"]

        # Верность текущей ветке (гистерезис)
        if not reachable_exits and exit_cell is not None and m.id in self.targets and loyalty > 0:
            prev_t, since = self.targets[m.id]
            if w.turn - since <= 20:
                best_keep: tuple[float, Cell] | None = None
                ex, ey = exit_cell
                for f in usable_fr:
                    if manhattan(f, prev_t) <= 4 and f in local_dist and f != m.pos:
                        sc = local_dist[f] + inward_k * math.hypot(f[0] - ex, f[1] - ey)
                        if best_keep is None or sc < best_keep[0]:
                            best_keep = (sc, f)
                if best_keep is not None and best_keep[0] <= pot.get(m.pos, 1e9) + loyalty:
                    kpath = path_from_tree(local_tree, best_keep[1])[: m.speed]
                    if kpath:
                        self.targets[m.id] = (best_keep[1], since)
                        self._extend_unknown(
                            m, kpath, {m.pos, *kpath}, exit_cell, exit_cells, danger, active_traps, temp_blocked
                        )
                        cmd = self._preview_path(m, kpath)
                        if cmd is not None:
                            return cmd
            self.targets.pop(m.id, None)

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
                    return self._preview_path(m, alt_path)
            return None

        if not (blocked_by_ball or (cur in exit_cells and cur != m.pos)):
            self._extend_unknown(m, path, seen, exit_cell, exit_cells, danger, active_traps, temp_blocked)
        return self._preview_path(m, path)

    def _escape_ball(
        self, m: Mouse, danger: set[Cell], active_traps: set[Cell], temp_blocked: set[Cell]
    ) -> dict | None:
        w = self.world
        tree, dist = bfs_dist(
            m.pos,
            lambda c: c not in w.walls and c not in w.blocked and c not in active_traps and c not in temp_blocked,
            max_dist=m.speed,
        )
        safe_ends = [c for c in dist if c != m.pos and c not in danger and c not in self._ends]
        if not safe_ends:
            return None
        target = min(safe_ends, key=dist.__getitem__)
        path = path_from_tree(tree, target)[: m.speed]
        return {"id": m.id, "path": [list(c) for c in path]} if path else None

    def _preview_path(self, m: Mouse, path: list[Cell]) -> dict | None:
        p = list(path)
        for idx, c in enumerate(p):
            if (idx, c) in self._step_occ:
                p = p[:idx]
                break
        while p and p[-1] in self._ends:
            p.pop()
        return {"id": m.id, "path": [list(c) for c in p]} if p else None

    def _go_from_tree(self, m: Mouse, tree: dict[Cell, Cell | None], target: Cell, claimed: set[Cell]) -> dict | None:
        cmd = self._preview_path(m, path_from_tree(tree, target)[: m.speed])
        if cmd is not None:
            claimed.add(target)
            claimed.add(tuple(cmd["path"][-1]))
        return cmd
