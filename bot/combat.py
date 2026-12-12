"""Агрессивный бой стаи (Wolfpack): максимум убийств + преследование и окружение врагов.

Порядок фаз сервера (docs/RULES.md):
  3. Повороты на месте и лечение сыром (+50 HP)
  4. Атакующие рывки (дальность 11, сапоги +2, boost за сыр +3; голова не поворачивается)
  5. Одновременные удары (спереди 20, сбоку 30, сзади 50; броня поглощает 1 удар)
  7. Обычное движение (последний шаг поворачивает голову в сторону шага)
"""
from __future__ import annotations

import os
from typing import Any

from .pathfinding import bfs_dist, path_from_tree
from .world import BASE_DASH_RANGE, DIRS, VEC_TO_DIR, Cell, Mouse, World, cell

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
    """Направления врагов, способных ударить мышь m рывком в этом ходу."""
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
        _, dist = bfs_dist(ep, lambda c: c not in w.walls, max_dist=rng)
        if stop in dist:
            threats.append(ef)
    return threats


def _total_damage(attacker_facings: list[str], target_facing: str, has_armor: bool) -> int:
    if not attacker_facings:
        return 0
    dmgs = sorted((strike_damage(af, target_facing) for af in attacker_facings), reverse=True)
    if has_armor:
        dmgs = dmgs[1:]
    return sum(dmgs)


def _dir_toward(src: Cell, dst: Cell) -> str | None:
    dx, dy = dst[0] - src[0], dst[1] - src[1]
    if dx == 0 and dy == 0:
        return None
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def retaliation_risk(
    w: World,
    m: Mouse,
    stop: Cell,
    target_id: str,
    target_dies: bool,
    *,
    after_attack: bool = False,
    max_cd: int = 1,
) -> int:
    """Оценка ответного урона по мыши m в точке приземления stop.

    Важно: атакующий рывок МГНОВЕННО снимает иммунитет спавна, поэтому при
    after_attack=True иммунитет мыши НЕ обнуляет риск!
    max_cd=0 — только удары в ЭТОМ ходу (фаза 5);
    max_cd=1 — включая врагов с cd=1 (и не смотрящих сейчас с cd=0) в радиусе 10,
               которые ударят на следующем ходу, пока у нас КД рывка 4 хода.
    """
    if not after_attack and m.immunity_turns > 0:
        return 0
    if not w.enemies:
        return 0

    damages: list[int] = []
    sx, sy = stop
    for e in w.enemies:
        if target_dies and str(e.get("id")) == target_id:
            continue
        cd = int(e.get("dashCooldown", 0) or 0)
        if cd > max_cd or e.get("position") is None:
            continue
        ef = str(e.get("facing", ""))
        if ef not in DIRS:
            continue
        ep = cell(e["position"])
        dist = abs(sx - ep[0]) + abs(sy - ep[1])
        rng = BASE_DASH_RANGE + (2 if _eq_has(e, "boots") else 0) + (3 if _enemy_cheese(e) > 0 else 0)
        if dist > rng + 1:
            continue
        if cd == 0 and _in_fov_halfplane(ep, ef, stop):
            damages.append(strike_damage(ef, m.facing))
        elif max_cd >= 1 and dist <= min(rng, 10):
            # Враг с cd=1 (или cd=0 спиной) сможет повернуться и ударить на следующем ходу.
            atk_dir = _dir_toward(ep, stop) or ef
            damages.append(strike_damage(atk_dir, m.facing))

    damages.sort(reverse=True)
    if m.has_armor:
        damages = damages[1:]
    return sum(damages)


def defense_command(w: World, m: Mouse, turned_last_turn: bool = False) -> dict | None:
    """Защита в фазе 3 (ДО рывков и ударов):
    1) Экстренный хил сыром или поворот при смертельном входящем ударе;
    2) Разворот лицом против бэкстаба (50->20, экономит ≥30 HP за один ход!);
    3) Защитный поворот для раненой перезаряжающейся мыши (cd>0, <=70 HP) против удара ≥30 HP.
    """
    if not COMBAT_ENABLED:
        return None
    threats = _incoming_threats(w, m)
    if not threats:
        return None
    cur_dmg = _total_damage(threats, m.facing, m.has_armor)
    if cur_dmg <= 0:
        return None
    # Смертельный входящий удар: сначала пробуем отлечиться сыром (+50 HP до удара).
    if cur_dmg >= m.hp and m.cheese > 0 and m.hp < 100:
        return {"id": m.id, "heal": 1}
    best_face = min(DIRS.keys(), key=lambda f: _total_damage(threats, f, m.has_armor))
    best_dmg = _total_damage(threats, best_face, m.has_armor)
    if best_face == m.facing or best_dmg >= cur_dmg:
        return None
    # Если поворот БУКВАЛЬНО спасает от мгновенной смерти прямо сейчас — поворачиваемся всегда!
    if cur_dmg >= m.hp:
        return {"id": m.id, "facing": best_face} if best_dmg < m.hp else None
    if turned_last_turn:
        return None
    # Нелетальный, но жёсткий бэкстаб (50->20 или 80->40): разворот режет урон в 2.5 раза!
    if cur_dmg >= 50 and (cur_dmg - best_dmg) >= 30:
        return {"id": m.id, "facing": best_face}
    # Перезаряжающаяся раненая мышь (не может бить сейчас) блокирует фланговый удар >=30 HP.
    if m.dash_cooldown > 0 and m.hp <= 70 and cur_dmg >= 30 and best_dmg < cur_dmg:
        return {"id": m.id, "facing": best_face}
    return None


def _find_dash(
    w: World, m: Mouse, e: dict[str, Any], danger: set[Cell], used_stops: set[Cell]
) -> tuple[list[Cell], bool, int] | None:
    """Проверить, может ли мышь m ударить врага e рывком прямо сейчас.

    Возвращает (steps_to_stop, need_boost, damage) или None.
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
    return steps, need_boost, strike_damage(m.facing, ef)


def plan_attacks(w: World, mice: list[Mouse], danger: set[Cell]) -> tuple[dict[str, dict], int]:
    """Максимально агрессивные атаки стаи: сначала гарантированные убийства (соло и фокусом),
    затем добивания и ослабление всех доступных врагов.

    Возвращает (словарь команд мышей, ожидаемое число убийств в этом ходу).
    """
    if not COMBAT_ENABLED or not w.enemies:
        return {}, 0

    cmds: dict[str, dict] = {}
    used_stops: set[Cell] = set()
    used_mice: set[str] = set()
    killed_eids: set[str] = set()
    expected_kills = 0

    # Сортируем цели: сначала раненые без брони (быстрые 1-мышиные киллы!), потом готовые к рывку враги и с монетами.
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
        cmd: dict[str, Any] = {
            "id": m.id,
            "target": eid,
            "path": [list(c) for c in steps] + [[ep[0], ep[1]]],
        }
        if need_boost:
            cmd["boost"] = True
        return cmd

    # Проход 1: гарантированные убийства с учётом хила врага сыром и РЕАЛЬНОГО риска ответки (иммунитет спадает!).
    for e in targets:
        if int(e.get("immunityTurns", 0) or 0) > 0 or e.get("position") is None:
            continue
        eid = str(e["id"])
        ep = cell(e["position"])
        eff_hp = _eff_hp(e)
        e_armor = _eq_has(e, "armor")
        e_coins = _enemy_coins(e)

        options: list[tuple[Mouse, list[Cell], bool, int, int, int]] = []
        for m in mice:
            if m.id in used_mice:
                continue
            res = _find_dash(w, m, e, danger, used_stops)
            if res is None:
                continue
            steps, need_boost, dmg = res
            stop = steps[-1] if steps else m.pos
            risk_now = retaliation_risk(w, m, stop, eid, target_dies=True, after_attack=True, max_cd=0)
            if risk_now >= m.hp:
                continue  # не идём в суицидальный размен 1-в-1 (лучше развернуться и выжить!)
            risk_2t = retaliation_risk(w, m, stop, eid, target_dies=True, after_attack=True, max_cd=1)
            # Не сжигаем длинный иммунитет спавна под мгновенный бэкстаб/фокус >=50 HP ради пустого килла.
            if m.immunity_turns >= 2 and risk_now >= 50 and e_coins < 2:
                continue
            options.append((m, steps, need_boost, dmg, risk_now, risk_2t))
        if not options:
            continue
        # Сначала абсолютно безопасные киллеры (risk_now == 0), затем максимум урона и минимум 2-ходового риска.
        options.sort(key=lambda o: (o[4] > 0, -o[3], o[4], o[5], o[2], len(o[1])))

        chosen: list[tuple[Mouse, list[Cell], bool, int, int, int]] = []
        stops_local: set[Cell] = set()
        total_dmg = 0
        armor_left = e_armor
        if e_armor and len(options) >= 2:
            weakest = min(options, key=lambda o: (o[4] > 0, o[3], o[4], o[2]))
            ordered_opts = [weakest] + [o for o in options if o is not weakest]
        else:
            ordered_opts = options
        for opt in ordered_opts:
            m, steps, need_boost, dmg, _, _ = opt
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

        if total_dmg >= eff_hp and chosen:
            for m, steps, need_boost, _, _, _ in chosen:
                stop = steps[-1] if steps else m.pos
                cmds[m.id] = make_cmd(m, eid, ep, steps, need_boost)
                used_mice.add(m.id)
                used_stops.add(stop)
            killed_eids.add(eid)
            expected_kills += 1

    # Проход 2: плюсовой фокус-огонь (сравниваем риск в stop с уже висящей угрозой на m.pos!).
    focused_eids: set[str] = set()
    for m in mice:
        if m.id in used_mice or m.dash_cooldown > 0:
            continue
        if m.immunity_turns > 0:
            continue  # не тратим иммунитет спавна на нелетальный тычок!
        if m.hp <= 45 and not m.has_armor:
            continue
        if m.coins >= 4 and m.hp <= 50:
            continue
        base_risk_now = retaliation_risk(w, m, m.pos, "", target_dies=False, after_attack=False, max_cd=0)
        best: tuple[float, dict[str, Any], Cell, str] | None = None
        for e in targets:
            eid = str(e["id"])
            if eid in killed_eids or int(e.get("immunityTurns", 0) or 0) > 0 or e.get("position") is None:
                continue
            ep = cell(e["position"])
            res = _find_dash(w, m, e, danger, used_stops)
            if res is None:
                continue
            steps, need_boost, dmg = res
            if need_boost:
                continue  # сыр на нелетальный удар не тратим
            eff_hp = _eff_hp(e)
            e_armor = _eq_has(e, "armor")
            if dmg < 30 and eff_hp > 50 and not e_armor and eid not in focused_eids:
                continue  # 20-HP тычок допустим только по раненому, броне или цели фокуса стаи
            stop = steps[-1] if steps else m.pos
            risk_now = retaliation_risk(w, m, stop, eid, target_dies=False, after_attack=True, max_cd=0)
            if risk_now >= m.hp:
                continue
            extra_risk = max(0, risk_now - base_risk_now)
            risk_2t = retaliation_risk(w, m, stop, eid, target_dies=False, after_attack=True, max_cd=1)
            if dmg >= 50:
                ok = (extra_risk <= 20 and risk_now <= 30) or (base_risk_now >= risk_now and m.hp - risk_now >= 40)
            elif dmg >= 30:
                ok = (
                    extra_risk == 0
                    and (risk_now == 0 or (base_risk_now >= risk_now and m.hp - risk_now >= 50))
                    and risk_2t <= (50 if (m.hp >= 80 or m.has_armor) else 25)
                )
            else:
                ok = extra_risk == 0 and risk_now <= 20 and m.hp >= 75 and risk_2t <= 30
            if not ok:
                continue
            eff_dmg = 15 if e_armor else dmg
            focus_bonus = 50.0 if eid in focused_eids else 0.0
            score = (
                eff_dmg + focus_bonus + (100.0 - eff_hp) * 0.4 + _enemy_coins(e) * 10.0
                - len(steps) * 0.5 - risk_now * 1.0 - risk_2t * 0.4
            )
            if best is None or score > best[0]:
                best = (score, make_cmd(m, eid, ep, steps, False), stop, eid)
        if best is not None:
            cmds[m.id] = best[1]
            used_mice.add(m.id)
            used_stops.add(best[2])
            focused_eids.add(best[3])

    return cmds, expected_kills


def plan_chase(
    w: World,
    m: Mouse,
    prey_list: list[tuple[Cell, str, float, int, int]],
    danger: set[Cell],
    active_traps: set[Cell],
    temp_blocked: set[Cell],
    used_ends: set[Cell],
    claimed_flanks: set[tuple[Cell, int]],
    step_occ: set[tuple[int, Cell]] | None = None,
) -> dict | None:
    """Охота и окружение цели: стая сближается с ближайшим врагом и занимает РАЗНЫЕ фланги,
    чтобы на следующем ходу ударить фокусом с разных сторон (последний шаг поворачивает голову!).

    prey_list: список (pos, facing, hp, coins, immunity_turns).
    """
    if not COMBAT_ENABLED or not prey_list:
        return None

    prey_cells = {p[0] for p in prey_list}

    def can_walk(c: Cell) -> bool:
        return (
            (c in w.passable or c in prey_cells)
            and c not in w.walls
            and c not in w.blocked
            and c not in danger
            and c not in active_traps
            and c not in temp_blocked
        )

    # Быстрый локальный BFS вокруг мыши (радиус 26 клеток — хватает на 3–5 ходов преследования).
    tree, dist = bfs_dist(m.pos, can_walk, max_dist=26)

    # Выбираем лучшую достижимую цель (ближе, раненая, с монетами, без долгого иммунитета).
    # При 8-ходовом иммунитете нет смысла гоняться за неуязвимым врагом (e_imm >= 4): лучше идти в центр или бить уязвимых.
    # При отряде из 7 мышей: если 3+ фланга цели уже заняты союзниками, остальные мыши переключаются на 2-го врага!
    best_prey: tuple[float, Cell, str, int] | None = None
    for ep, ef, e_hp, e_coins, e_imm in prey_list:
        if e_imm >= 4 and e_coins < 3:
            continue
        if ep in dist:
            d = dist[ep]
        else:
            # Если сама клетка врага временно в danger — берём ближайшего достижимого соседа.
            nbs = ((ep[0] + 1, ep[1]), (ep[0] - 1, ep[1]), (ep[0], ep[1] + 1), (ep[0], ep[1] - 1))
            nb_ds = [dist[nb] for nb in nbs if nb in dist]
            if not nb_ds:
                continue
            d = min(nb_ds) + 1
        flanks_taken = sum(1 for f_i in range(4) if (ep, f_i) in claimed_flanks)
        crowd_pen = (14.0 + flanks_taken * 2.5) if flanks_taken >= 3 else flanks_taken * 1.5
        score = d - (100.0 - e_hp) * 0.08 - e_coins * 1.5 + max(0, e_imm - 1) * 2.5 + crowd_pen
        if best_prey is None or score < best_prey[0]:
            best_prey = (score, ep, ef, e_imm)

    if best_prey is None:
        return None

    _, ep, ef, e_imm = best_prey
    ed = DIRS.get(ef, (0, -1))
    # Идеальные точки захода для следующего хода:
    # 1) Сразу за спиной врага (удар 50 HP!),
    # 2) С левого и правого флангов (удар 30 HP!),
    # 3) Спереди (20 HP) — чтобы разные мыши стаи зашли с разных углов и не делили одну stop-клетку!
    flank_dirs = [
        (-ed[0], -ed[1]),   # спина врага (приоритет 1 — 50 HP!)
        (-ed[1], ed[0]),    # фланг A (30 HP)
        (ed[1], -ed[0]),    # фланг B (30 HP)
        (ed[0], ed[1]),     # лоб (20 HP)
    ]

    # Если у врага ещё иммунитет — держимся на расстоянии 2–3 клетки позади, чтобы не получать удары зря
    # и мгновенно стереть его, когда иммунитет спадёт.
    min_r = 2 if e_imm >= 2 else 1
    max_r = 4

    # Собираем активных врагов рядом, чтобы НЕ подставлять спину на конечной клетке преследования!
    ready_enemies: list[tuple[Cell, str]] = []
    if m.immunity_turns == 0:
        for e in w.enemies:
            if e.get("position") is None or int(e.get("dashCooldown", 0) or 0) > 1:
                continue
            ready_enemies.append((cell(e["position"]), str(e.get("facing", "up"))))

    def _trim_path(raw: list[Cell]) -> list[Cell]:
        p = list(raw[: m.speed])
        if step_occ:
            for idx, c in enumerate(p):
                if (idx, c) in step_occ:
                    p = p[:idx]
                    break
        if p and p[-1] == ep:
            p.pop()
        while p and p[-1] in used_ends:
            p.pop()
        return p

    def _endpoint_facing(p: list[Cell]) -> str:
        if not p:
            return m.facing
        prev = p[-2] if len(p) >= 2 else m.pos
        return VEC_TO_DIR.get((p[-1][0] - prev[0], p[-1][1] - prev[1]), m.facing)

    def _back_exposed(end: Cell, end_face: str) -> int:
        if not ready_enemies:
            return 0
        for re_pos, _ in ready_enemies:
            if abs(end[0] - re_pos[0]) + abs(end[1] - re_pos[1]) <= 12:
                atk_dir = _dir_toward(re_pos, end)
                if atk_dir is not None and strike_damage(atk_dir, end_face) >= 50:
                    return 1
        return 0

    best_path: list[Cell] | None = None
    best_rank: tuple[int, int, int, int, int] | None = None
    best_key: tuple[Cell, int] | None = None
    for f_idx, (dx, dy) in enumerate(flank_dirs):
        angle_taken = 1 if (ep, f_idx) in claimed_flanks else 0
        for r in range(min_r, max_r + 1):
            cand = (ep[0] + dx * r, ep[1] + dy * r)
            if cand not in dist or cand == m.pos or cand in used_ends:
                continue
            cand_path = _trim_path(path_from_tree(tree, cand))
            if not cand_path:
                continue
            end = cand_path[-1]
            eface = _endpoint_facing(cand_path)
            # Не поворачиваемся спиной к цели (иначе в след. ходу цель вне seenBy и враг бьёт на 50 HP!).
            sees_prey = 0 if _in_fov_halfplane(end, eface, ep) else 1
            back_risk = _back_exposed(end, eface)
            rank = (back_risk, sees_prey, angle_taken, f_idx if dist[cand] <= m.speed + 4 else 0, dist[cand])
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_path = cand_path
                best_key = (ep, f_idx)

    # Если фланги недоступны (узкий коридор) — идём к ближайшей к врагу свободной клетке.
    if best_path is None:
        if ep in dist and ep != m.pos:
            fallback_target = ep
        else:
            cands = [c for c in dist if c != m.pos and c not in used_ends]
            if not cands:
                return None
            fallback_target = min(cands, key=lambda c: abs(c[0] - ep[0]) + abs(c[1] - ep[1]))
        path = _trim_path(path_from_tree(tree, fallback_target))
    else:
        path = best_path

    if not path:
        # Уже стоим на идеальной позиции рядом с врагом — поворачиваем голову прямо на него для рывка!
        dx, dy = ep[0] - m.pos[0], ep[1] - m.pos[1]
        if abs(dx) >= abs(dy) and dx != 0:
            want_face = "right" if dx > 0 else "left"
        elif dy != 0:
            want_face = "down" if dy > 0 else "up"
        else:
            return None
        if want_face != m.facing:
            return {"id": m.id, "facing": want_face}
        return None

    if best_key is not None:
        claimed_flanks.add(best_key)
    return {"id": m.id, "path": [list(c) for c in path]}
