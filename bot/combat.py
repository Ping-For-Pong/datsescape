"""Бой и защита от врагов (P2): фаза 3 (лечение/поворот) и фаза 4–5 (атакующий рывок).

Порядок фаз сервера (docs/rules_original.txt):
  3. Повороты на месте и лечение сыром (+50 HP)
  4. Атакующие рывки (дальность 8, сапоги +2, boost за сыр +3; голова не поворачивается)
  5. Одновременные удары (спереди 20, сбоку 30, сзади 50; броня поглощает 1 удар)
  7. Обычное движение (убежать от удара в текущем ходу движением нельзя!)
"""
from __future__ import annotations

import os
from typing import Any

from .pathfinding import bfs_dist, path_from_tree
from .world import DIRS, Cell, Mouse, World, cell

COMBAT_ENABLED = os.environ.get("DATS_COMBAT", "1") != "0"

OPPOSITE: dict[str, str] = {"up": "down", "down": "up", "left": "right", "right": "left"}


def strike_damage(attacker_facing: str, target_facing: str) -> int:
    """Урон удара по направлению головы атакующего и цели."""
    if attacker_facing == target_facing:
        return 50  # удар в спину
    if attacker_facing == OPPOSITE.get(target_facing):
        return 20  # удар в лоб
    return 30  # удар сбоку


def _eq_has(e: dict[str, Any], name: str) -> bool:
    eq = e.get("equipment") or {}
    return bool(eq.get(name)) if isinstance(eq, dict) else name in eq


def _enemy_coins(e: dict[str, Any]) -> int:
    p = e.get("pocket") or {}
    return int(p.get("coins", 0) or 0) if isinstance(p, dict) else 0


def _enemy_cheese(e: dict[str, Any]) -> int:
    p = e.get("pocket") or {}
    return int(p.get("cheese", 0) or 0) if isinstance(p, dict) else 0


def _in_fov_halfplane(observer: Cell, facing: str, target: Cell) -> bool:
    """Грубая проверка 180° полуплоскости перед головой."""
    d = DIRS.get(facing)
    if d is None:
        return False
    return (target[0] - observer[0]) * d[0] + (target[1] - observer[1]) * d[1] >= 0


def _incoming_threats(w: World, m: Mouse) -> list[str]:
    """Список направлений врагов, способных ударить мышь m рывком в ЭТОМ ходу."""
    if m.immunity_turns > 0 or not w.enemies:
        return []
    threats: list[str] = []
    mx, my = m.pos
    for e in w.enemies:
        if int(e.get("dashCooldown", 0) or 0) > 0:
            continue
        ef = str(e.get("facing", ""))
        ed = DIRS.get(ef)
        if ed is None or e.get("position") is None:
            continue
        ep = cell(e["position"])
        if ep == m.pos or not _in_fov_halfplane(ep, ef, m.pos):
            continue
        stop = (mx - ed[0], my - ed[1])
        if stop in w.walls:
            continue
        rng = 8 + (2 if _eq_has(e, "boots") else 0) + (3 if _enemy_cheese(e) > 0 else 0)
        if abs(stop[0] - ep[0]) + abs(stop[1] - ep[1]) > rng:
            continue
        # Проверяем достижимость точки удара в обход известных стен (убирает ложные тревоги через стену).
        _, dist = bfs_dist(ep, lambda c: c not in w.walls, max_dist=rng)
        if stop in dist:
            threats.append(ef)
    return threats


def _total_damage(attacker_facings: list[str], target_facing: str, has_armor: bool) -> int:
    if not attacker_facings:
        return 0
    dmgs = sorted((strike_damage(af, target_facing) for af in attacker_facings), reverse=True)
    if has_armor:
        dmgs = dmgs[1:]  # броня полностью поглощает один удар
    return sum(dmgs)


def defense_command(w: World, m: Mouse) -> dict | None:
    """Защита в фазе 3 (срабатывает ДО рывков и ударов): экстренное лечение или поворот лицом."""
    if not COMBAT_ENABLED:
        return None
    threats = _incoming_threats(w, m)
    if not threats:
        return None
    cur_dmg = _total_damage(threats, m.facing, m.has_armor)
    if cur_dmg <= 0:
        return None
    # Если удар смертелен, а у нас есть сыр и HP < 100 — лечимся (фаза 3 восстанавливает +50 HP до удара).
    if cur_dmg >= m.hp and m.cheese > 0 and m.hp < 100:
        return {"id": m.id, "heal": 1}
    best_face = min(DIRS.keys(), key=lambda f: _total_damage(threats, f, m.has_armor))
    best_dmg = _total_damage(threats, best_face, m.has_armor)
    saved = cur_dmg - best_dmg
    # Поворачиваемся лицом, если это спасает жизнь или снимает ≥20 урона при грузе/низком HP.
    if saved >= 20 and (cur_dmg >= m.hp or m.coins > 0 or m.hp <= 75):
        return {"id": m.id, "facing": best_face}
    return None


def _find_dash(
    w: World, m: Mouse, e: dict[str, Any], danger: set[Cell], used_stops: set[Cell]
) -> tuple[list[Cell], bool, int] | None:
    """Проверить, может ли мышь m ударить врага e рывком в этом ходу.

    Возвращает (path_to_stop, need_boost, damage) или None.
    """
    if m.dash_cooldown > 0:
        return None
    if int(e.get("immunityTurns", 0) or 0) > 0:
        return None
    seen_by = e.get("seenBy") or []
    if m.id not in seen_by:
        return None
    md = DIRS.get(m.facing)
    if md is None or e.get("position") is None:
        return None
    ep = cell(e["position"])
    if ep == m.pos:
        return None
    stop = (ep[0] - md[0], ep[1] - md[1])
    if stop in used_stops or stop in w.walls or stop in w.blocked or stop in danger or w.trap_active(stop):
        return None

    base_rng = 8 + (2 if m.has_boots else 0)
    max_rng = base_rng + (3 if m.cheese > 0 else 0)
    if abs(stop[0] - m.pos[0]) + abs(stop[1] - m.pos[1]) > max_rng:
        return None

    def can_step(c: Cell) -> bool:
        return w.is_free(c) and c not in danger and not w.trap_active(c)

    if stop == m.pos:
        steps: list[Cell] = []
    else:
        tree, dist = bfs_dist(m.pos, can_step, max_dist=max_rng)
        if stop not in dist:
            return None
        steps = path_from_tree(tree, stop)

    need_boost = len(steps) > base_rng
    if need_boost and m.cheese <= 0:
        return None
    ef = str(e.get("facing", "up"))
    dmg = strike_damage(m.facing, ef)
    return steps, need_boost, dmg


def plan_attacks(w: World, mice: list[Mouse], danger: set[Cell]) -> dict[str, dict]:
    """Оппортунистические и скоординированные атаки отряда (добываем гружёные мешки и киллы).

    Атакуем только с высокой выгодой:
      1. Гарантированное убийство (в одиночку или фокусом 2 мышей) врага с монетами или уязвимого.
      2. Бесплатный удар в спину (50 HP) по богатому врагу (≥3 монет), если мы сами здоровы и в безопасности.
    """
    if not COMBAT_ENABLED or not w.enemies:
        return {}

    cmds: dict[str, dict] = {}
    used_stops: set[Cell] = set()
    used_mice: set[str] = set()

    # Сортируем врагов по ценности: сначала с монетами, потом с меньшим HP.
    targets = sorted(
        w.enemies,
        key=lambda e: (-_enemy_coins(e), _eq_has(e, "armor"), float(e.get("hp", 100))),
    )

    for e in targets:
        if int(e.get("immunityTurns", 0) or 0) > 0 or e.get("position") is None:
            continue
        ep = cell(e["position"])
        e_hp = float(e.get("hp", 100))
        e_coins = _enemy_coins(e)
        e_armor = _eq_has(e, "armor")

        # Ищем всех наших мышей, способных ударить этого врага сейчас.
        options: list[tuple[Mouse, list[Cell], bool, int]] = []
        for m in mice:
            if m.id in used_mice:
                continue
            # Не тратим иммунитет спавна ради пустого врага; не рискуем полным карманом.
            if m.immunity_turns > 0 and e_coins < 4:
                continue
            if m.coins >= m.coin_capacity and e_coins == 0:
                continue
            res = _find_dash(w, m, e, danger, used_stops)
            if res is None:
                continue
            steps, need_boost, dmg = res
            if need_boost and e_coins < 2:
                continue  # сыр на рывок тратим только ради богатой цели
            options.append((m, steps, need_boost, dmg))

        if not options:
            continue
        options.sort(key=lambda o: (-o[3], o[2], len(o[1])))

        # 1. Одиночное гарантированное убийство.
        if not e_armor:
            for m, steps, need_boost, dmg in options:
                if dmg >= e_hp and (e_coins >= 1 or (m.coins <= 2 and m.hp >= 60)):
                    cmd: dict[str, Any] = {
                        "id": m.id,
                        "target": str(e["id"]),
                        "path": [list(c) for c in steps] + [[ep[0], ep[1]]],
                    }
                    if need_boost:
                        cmd["boost"] = True
                    cmds[m.id] = cmd
                    used_mice.add(m.id)
                    used_stops.add(steps[-1] if steps else m.pos)
                    break
            if any(c.get("target") == str(e["id"]) for c in cmds.values()):
                continue

        # 2. Координация 2–3 мышей на убийство гружёного врага (≥2 монет, или ≥1 если без брони).
        if len(options) >= 2 and (e_coins >= 2 or (e_coins >= 1 and not e_armor)):
            chosen: list[tuple[Mouse, list[Cell], bool, int]] = []
            stops_local: set[Cell] = set()
            total_dmg = 0
            armor_left = e_armor
            for opt in options:
                m, steps, need_boost, dmg = opt
                stop = steps[-1] if steps else m.pos
                if stop in stops_local:
                    continue
                chosen.append(opt)
                stops_local.add(stop)
                if armor_left:
                    armor_left = False  # первый удар сбивает броню
                else:
                    total_dmg += dmg
                if total_dmg >= e_hp:
                    break
            if total_dmg >= e_hp:
                for m, steps, need_boost, _ in chosen:
                    cmd = {
                        "id": m.id,
                        "target": str(e["id"]),
                        "path": [list(c) for c in steps] + [[ep[0], ep[1]]],
                    }
                    if need_boost:
                        cmd["boost"] = True
                    cmds[m.id] = cmd
                    used_mice.add(m.id)
                    used_stops.add(steps[-1] if steps else m.pos)
                continue

        # 3. Бесплатный бэкстаб (50 HP) по богатому врагу (≥3 монет) без брони.
        if e_coins >= 3 and not e_armor:
            e_cd = int(e.get("dashCooldown", 0) or 0)
            ef = str(e.get("facing", "up"))
            for m, steps, need_boost, dmg in options:
                if dmg >= 50 and not need_boost and m.hp >= 75 and m.coins < m.coin_capacity:
                    if e_cd > 0 or not _in_fov_halfplane(ep, ef, m.pos):
                        cmds[m.id] = {
                            "id": m.id,
                            "target": str(e["id"]),
                            "path": [list(c) for c in steps] + [[ep[0], ep[1]]],
                        }
                        used_mice.add(m.id)
                        used_stops.add(steps[-1] if steps else m.pos)
                        break

    return cmds


def enemy_danger_zone(w: World) -> set[Cell]:
    """Клетки в зоне мгновенной угрозы от врагов без КД рывка (мягкий штраф при обходе)."""
    if not COMBAT_ENABLED or not w.enemies:
        return set()
    zone: set[Cell] = set()
    for e in w.enemies:
        if int(e.get("dashCooldown", 0) or 0) > 1 or e.get("position") is None:
            continue
        ex, ey = cell(e["position"])
        ef = str(e.get("facing", ""))
        ed = DIRS.get(ef)
        for dx in range(-5, 6):
            for dy in range(-5, 6):
                if abs(dx) + abs(dy) <= 5:
                    if ed is None or dx * ed[0] + dy * ed[1] >= 0:
                        zone.add((ex + dx, ey + dy))
    return zone
