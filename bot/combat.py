"""Бой и защита от врагов (P2): фаза 3 (лечение/поворот) и фаза 4–5 (атакующий рывок).

Порядок фаз сервера (docs/rules_original.txt):
  3. Повороты на месте и лечение сыром (+50 HP)
  4. Атакующие рывки (дальность 11, сапоги +2, boost за сыр +3; голова не поворачивается)
  5. Одновременные удары (спереди 20, сбоку 30, сзади 50; броня поглощает 1 удар)
  7. Обычное движение (убежать от удара в текущем ходу движением нельзя!)
"""
from __future__ import annotations

import os
from typing import Any

from .pathfinding import bfs_dist, path_from_tree
from .world import BASE_DASH_RANGE, DIRS, Cell, Mouse, World, cell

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
        rng = BASE_DASH_RANGE + (2 if _eq_has(e, "boots") else 0) + (3 if _enemy_cheese(e) > 0 else 0)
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


def defense_command(w: World, m: Mouse, turned_last_turn: bool = False) -> dict | None:
    """Защита в фазе 3 (срабатывает ДО рывков и ударов): экстренное лечение или поворот лицом.

    Не замораживаем мышь поворотом на месте, если:
    - даже после поворота урон остаётся смертельным (лучше уйти или ударить в ответ);
    - мышь уже поворачивалась на месте в прошлом ходу (иначе её зажимает толпа).
    """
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
    if turned_last_turn:
        return None
    best_face = min(DIRS.keys(), key=lambda f: _total_damage(threats, f, m.has_armor))
    best_dmg = _total_damage(threats, best_face, m.has_armor)
    if best_face == m.facing or best_dmg >= cur_dmg:
        return None
    # Поворачиваемся лицом, ТОЛЬКО если это реально спасает от смерти прямо сейчас
    # либо срезает чистый бэкстаб (50 -> 20) на мыши с ценным грузом (≥2 монет).
    if cur_dmg >= m.hp and best_dmg < m.hp:
        return {"id": m.id, "facing": best_face}
    if cur_dmg >= 50 and (cur_dmg - best_dmg) >= 30 and m.coins >= 2:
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

    base_rng = BASE_DASH_RANGE + (2 if m.has_boots else 0)
    max_rng = base_rng + (3 if m.cheese > 0 else 0)
    if abs(stop[0] - m.pos[0]) + abs(stop[1] - m.pos[1]) > max_rng:
        return None

    def can_step(c: Cell) -> bool:
        return c != ep and w.is_free(c) and c not in danger and not w.trap_active(c)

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


def _retaliation_risk(
    w: World, m: Mouse, stop: Cell, target_id: str, target_dies: bool
) -> int:
    """Оценка максимального ответного урона по мыши m в точке приземления stop.

    Учитывает всех врагов рядом с готовым рывком (dashCooldown == 0 — ударят в ЭТОМ же ходу
    или dashCooldown == 1 — ударят сразу на следующем), направление головы m.facing (при рывке
    она не поворачивается!) и броню m.has_armor.
    """
    if m.immunity_turns > 0 or not w.enemies:
        return 0
    threats: list[str] = []
    sx, sy = stop
    for e in w.enemies:
        eid = str(e.get("id"))
        if target_dies and eid == target_id:
            continue
        cd = int(e.get("dashCooldown", 0) or 0)
        if cd > 1 or e.get("position") is None:
            continue
        ef = str(e.get("facing", ""))
        ed = DIRS.get(ef)
        if ed is None:
            continue
        ep = cell(e["position"])
        # Если враг выживет и у него cd == 0 (или cd == 1 на следующем ходу), оцениваем угрозу до stop.
        rng = BASE_DASH_RANGE + (2 if _eq_has(e, "boots") else 0) + (3 if _enemy_cheese(e) > 0 else 0)
        dist_m = abs(sx - ep[0]) + abs(sy - ep[1])
        if dist_m > rng + 1:
            continue
        # Для удара в ЭТОМ ходу (cd == 0) враг должен смотреть в нашу полуплоскость;
        # на следующем ходу (cd == 1) он может повернуться, но берём консервативно только близких (<=8).
        if cd == 0 and not _in_fov_halfplane(ep, ef, stop):
            continue
        if cd == 1 and dist_m > 8:
            continue
        threats.append(ef)
    return _total_damage(threats, m.facing, m.has_armor)


def plan_attacks(
    w: World, mice: list[Mouse], danger: set[Cell], aggression: float = 0.0
) -> dict[str, dict]:
    """Активные одиночные и скоординированные атаки с оценкой риска и выгодности (EV).

    Учитывает:
      * направление удара (20 / 30 / 50), броню цели и возможный хил цели сыром в фазе 3 (+50 HP);
      * риск ответного урона в клетке приземления stop от самой цели и соседних врагов;
      * ценность цели (монеты, снятие угрозы) vs сохранность нашего HP/монет.
    """
    if not COMBAT_ENABLED or not w.enemies:
        return {}

    # Пороги несмертельного размена по профилю: aggression=0 — исходные правила baseline.
    nl_risk_cap = 20.0 if aggression <= 0 else min(50.0, 20.0 + 15.0 * aggression)
    nl_min_hp = 75.0 if aggression <= 0 else max(45.0, 75.0 - 15.0 * aggression)
    nl_max_coins = 2 if aggression <= 0 else 2 + int(aggression)
    boost_min_coins = 1 if aggression >= 1 else 2
    focus_empty_coin_limit = 5 if aggression >= 1 else 3  # допустимые монеты атакующего по пустому врагу

    cmds: dict[str, dict] = {}
    used_stops: set[Cell] = set()
    used_mice: set[str] = set()

    # Сортируем врагов по ценности: сначала с монетами, потом без брони и с меньшим HP.
    targets = sorted(
        w.enemies,
        key=lambda e: (-_enemy_coins(e), _eq_has(e, "armor"), float(e.get("hp", 100))),
    )

    for e in targets:
        if int(e.get("immunityTurns", 0) or 0) > 0 or e.get("position") is None:
            continue
        eid = str(e["id"])
        ep = cell(e["position"])
        e_hp = float(e.get("hp", 100))
        e_coins = _enemy_coins(e)
        e_cheese = _enemy_cheese(e)
        e_armor = _eq_has(e, "armor")
        # В фазе 3 (до ударов!) раненый враг с сыром может отлечиться +50 HP.
        eff_hp = min(100.0, e_hp + 50.0) if (e_cheese > 0 and e_hp <= 75) else e_hp

        # Ищем всех наших мышей, способных ударить этого врага сейчас.
        options: list[tuple[Mouse, list[Cell], bool, int]] = []
        for m in mice:
            if m.id in used_mice:
                continue
            # Иммунитет спавна не тратим ради пустого врага; с полным карманом не лезем в драку без монет.
            if m.immunity_turns > 0 and e_coins < 3:
                continue
            if m.coins >= m.coin_capacity and e_coins == 0:
                continue
            res = _find_dash(w, m, e, danger, used_stops)
            if res is None:
                continue
            steps, need_boost, dmg = res
            if need_boost and e_coins < boost_min_coins:
                continue  # сыр на рывок тратим только ради богатой цели
            options.append((m, steps, need_boost, dmg))

        if not options:
            continue
        options.sort(key=lambda o: (-o[3], o[2], len(o[1])))

        # 1. Одиночное гарантированное убийство (с учётом возможного хила врага и риска в точке stop).
        if not e_armor:
            for m, steps, need_boost, dmg in options:
                stop = steps[-1] if steps else m.pos
                if dmg >= eff_hp and (e_coins >= 1 or (m.coins <= 3 and m.hp >= 50)):
                    risk = _retaliation_risk(w, m, stop, eid, target_dies=True)
                    if risk >= m.hp and not (e_coins >= 3 and m.coins == 0):
                        continue  # не прыгаем в смертельную засаду других врагов
                    cmd: dict[str, Any] = {
                        "id": m.id,
                        "target": eid,
                        "path": [list(c) for c in steps] + [[ep[0], ep[1]]],
                    }
                    if need_boost:
                        cmd["boost"] = True
                    cmds[m.id] = cmd
                    used_mice.add(m.id)
                    used_stops.add(stop)
                    break
            if any(c.get("target") == eid for c in cmds.values()):
                continue

        # 2. Координация 2–3 мышей на гарантированное убийство (в т.ч. пробивая броню/сыр).
        if len(options) >= 2:
            chosen: list[tuple[Mouse, list[Cell], bool, int]] = []
            stops_local: set[Cell] = set()
            total_dmg = 0
            armor_left = e_armor
            for opt in options:
                m, steps, need_boost, dmg = opt
                if aggression < 0 and e_coins == 0:
                    continue  # conservative: по пустым врагам фокус не собираем
                if e_coins == 0 and (m.coins >= focus_empty_coin_limit or need_boost):
                    continue
                stop = steps[-1] if steps else m.pos
                if stop in stops_local:
                    continue
                risk = _retaliation_risk(w, m, stop, eid, target_dies=True)
                if risk >= m.hp and not (e_coins >= 3 and m.coins == 0):
                    continue
                chosen.append(opt)
                stops_local.add(stop)
                if armor_left:
                    armor_left = False  # первый удар сбивает броню
                else:
                    total_dmg += dmg
                if total_dmg >= eff_hp:
                    break
            if total_dmg >= eff_hp and chosen:
                for m, steps, need_boost, _ in chosen:
                    cmd = {
                        "id": m.id,
                        "target": eid,
                        "path": [list(c) for c in steps] + [[ep[0], ep[1]]],
                    }
                    if need_boost:
                        cmd["boost"] = True
                    cmds[m.id] = cmd
                    used_mice.add(m.id)
                    used_stops.add(steps[-1] if steps else m.pos)
                continue

        # 3. Несмертельный размен — ТОЛЬКО строго выгодный по EV (безопасная точка stop, низкий ответный риск!).
        if not e_armor and aggression >= 0:
            for m, steps, need_boost, dmg in options:
                if need_boost or m.hp < nl_min_hp or m.coins > nl_max_coins:
                    continue
                stop = steps[-1] if steps else m.pos
                risk = _retaliation_risk(w, m, stop, eid, target_dies=False)
                if risk >= m.hp or risk > nl_risk_cap:
                    continue  # не отдаём 30–50 HP ради несмертельного тычка
                # По пустому врагу (0 монет) — только абсолютно бесплатный удар (risk == 0);
                # по гружённому (≥1 монета) допускаем до 20 ответного урона (baseline).
                # Агрессивные профили расширяют допуски, но риск никогда не превышает nl_risk_cap.
                first_ok = (risk == 0 or (e_coins >= 1 and eff_hp <= 60)) if aggression <= 0 else (
                    e_coins >= 2 or eff_hp <= 70
                )
                if dmg >= 50 and len(steps) <= (10 if aggression <= 0 else 12) and first_ok:
                    cmds[m.id] = {
                        "id": m.id,
                        "target": eid,
                        "path": [list(c) for c in steps] + [[ep[0], ep[1]]],
                    }
                    used_mice.add(m.id)
                    used_stops.add(stop)
                    break
                second_ok = (risk == 0 and (eff_hp <= 55 or e_coins >= 2)) if aggression <= 0 else (
                    risk <= nl_risk_cap * 0.6 and (eff_hp <= 65 or e_coins >= 1)
                )
                if dmg >= 30 and len(steps) <= 7 and second_ok:
                    cmds[m.id] = {
                        "id": m.id,
                        "target": eid,
                        "path": [list(c) for c in steps] + [[ep[0], ep[1]]],
                    }
                    used_mice.add(m.id)
                    used_stops.add(stop)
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
        for dx in range(-8, 9):
            for dy in range(-8, 9):
                if abs(dx) + abs(dy) <= 8:
                    if ed is None or dx * ed[0] + dy * ed[1] >= 0:
                        zone.add((ex + dx, ey + dy))
    return zone
