"""Профили стратегии (переключатель STRATEGY_PROFILE, по умолчанию baseline).

Профиль — только набор коэффициентов поверх существующего алгоритма
(`Strategy`/`Expedition`/`plan_attacks`): архитектура и API не меняются,
`baseline` воспроизводит исходное поведение бит-в-бит по параметрам.

Выбор: env STRATEGY_PROFILE или DATS_STRATEGY_PROFILE (baseline|conservative|
aggressive|economic|combat|adaptive). Неизвестное имя -> baseline + warning.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StrategyProfile:
    name: str
    inward_k: float = 3.5
    shelter_coins: int = 4
    fresh_cost: float = 1.8
    follower_fresh_cost: float = 8.0
    wounded_fresh_cost: float = 40.0
    risk_cost: float = 6.0
    peloton_size: int = 5
    heal_below: int = 75
    exit_margin: int = 15
    ball_reroute_ttl: int = 16
    max_ball_wait: int = 2
    return_done_share: float = 0.5
    max_expedition_turns: int = 260
    max_recall_coins: int = 1
    loot_detour_scale: float = 1.0
    belt_value_mult: float = 1.0
    home_detour_scale: float = 1.0
    combat_aggression: float = 0.0
    adaptive: bool = False


PROFILES: dict[str, StrategyProfile] = {
    "baseline": StrategyProfile(name="baseline"),
    # A: максимум сохранности — раннее лечение/возврат, один пелотон, бой только на убийство.
    "conservative": StrategyProfile(
        name="conservative",
        shelter_coins=3,
        fresh_cost=2.4,
        follower_fresh_cost=12.0,
        wounded_fresh_cost=60.0,
        risk_cost=8.0,
        heal_below=85,
        exit_margin=20,
        ball_reroute_ttl=24,
        return_done_share=0.4,
        max_expedition_turns=200,
        loot_detour_scale=0.7,
        combat_aggression=-1.0,
    ),
    # B: широкое исследование (2-3 колонны), поздний возврат, смелее за лутом и в бою.
    "aggressive": StrategyProfile(
        name="aggressive",
        inward_k=2.6,
        shelter_coins=6,
        fresh_cost=1.2,
        follower_fresh_cost=3.0,
        peloton_size=2,
        heal_below=60,
        exit_margin=10,
        ball_reroute_ttl=10,
        max_ball_wait=3,
        return_done_share=0.7,
        max_expedition_turns=320,
        max_recall_coins=2,
        loot_detour_scale=1.4,
        belt_value_mult=1.5,
        combat_aggression=1.0,
    ),
    # C: максимум сданных монет — поздний shelter, приоритет пояса, шире крюки за монетами.
    "economic": StrategyProfile(
        name="economic",
        shelter_coins=7,
        follower_fresh_cost=5.0,
        peloton_size=3,
        exit_margin=12,
        return_done_share=0.6,
        max_expedition_turns=300,
        loot_detour_scale=1.3,
        belt_value_mult=2.2,
        home_detour_scale=1.2,
    ),
    # D: охота на гружёных/уязвимых врагов, но без самоубийственных разменов (см. combat.py).
    "combat": StrategyProfile(
        name="combat",
        shelter_coins=5,
        peloton_size=3,
        heal_below=65,
        return_done_share=0.55,
        max_expedition_turns=280,
        loot_detour_scale=1.1,
        combat_aggression=2.0,
    ),
    # E: базовые числа агрессивнее baseline, но цена риска/крюка зависит от состояния мыши.
    "adaptive": StrategyProfile(
        name="adaptive",
        shelter_coins=5,
        follower_fresh_cost=5.0,
        peloton_size=3,
        exit_margin=12,
        return_done_share=0.6,
        max_expedition_turns=300,
        loot_detour_scale=1.15,
        belt_value_mult=1.5,
        combat_aggression=1.0,
        adaptive=True,
    ),
}


def get_profile(name: str | None = None) -> StrategyProfile:
    raw = (name or os.environ.get("STRATEGY_PROFILE") or os.environ.get("DATS_STRATEGY_PROFILE") or "baseline")
    key = raw.strip().lower()
    prof = PROFILES.get(key)
    if prof is None:
        log.warning("Неизвестный STRATEGY_PROFILE=%r, использую baseline", raw)
        return PROFILES["baseline"]
    return prof


def mouse_risk_adjust(profile: StrategyProfile, m) -> tuple[float, float]:
    """(fresh_mult, loot_detour_mult) для конкретной мыши при adaptive-профиле.

    Пустая здоровая мышь идёт смелее; гружёная или раненая без сыра — осторожнее;
    броня/кепка смягчают осторожность. Для не-adaptive профилей всегда (1, 1).
    """
    if not profile.adaptive:
        return 1.0, 1.0
    load = m.coins / max(1, m.coin_capacity)
    if m.hp <= 50 and m.cheese == 0:
        fresh_mult, detour_mult = 1.8, 0.45
    elif load >= 0.8:
        fresh_mult, detour_mult = 1.4, 0.6
    elif m.coins == 0 and m.hp > 65:
        fresh_mult, detour_mult = 0.7, 1.3
    elif m.hp <= 65:
        fresh_mult, detour_mult = 1.25, 0.8
    else:
        fresh_mult, detour_mult = 0.9, 1.1
    if m.has_armor or m.has_cap:
        fresh_mult *= 0.85
    return fresh_mult, detour_mult
