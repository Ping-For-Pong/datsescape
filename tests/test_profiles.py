"""Тесты профилей стратегии (bot/profiles.py): baseline=исходные константы, остальные отличаются предсказуемо."""

from pathlib import Path

from bot.world import Mouse


def _corridor(turn, mice, round_id="r", coins=None):
    arena = {
        "roundId": round_id,
        "turnNo": turn,
        "exit": [0, 0],
        "cells": [[x, 0] for x in range(0, 40)],
        "walls": [],
        "mice": [
            {"id": i, "position": [x, 0], "speed": 5, "hp": hp, "pocket": {"coins": c, "cheese": ch}}
            for i, x, hp, c, ch in mice
        ],
    }
    if coins:
        arena["coins"] = coins
    return arena


def test_profile_defaults_and_unknown_fallback(monkeypatch):
    from bot.profiles import PROFILES, get_profile

    assert set(PROFILES) == {"baseline", "conservative", "aggressive", "economic", "combat", "adaptive"}
    b = PROFILES["baseline"]
    assert (b.inward_k, b.shelter_coins, b.heal_below, b.peloton_size) == (3.5, 4, 75, 5)
    assert (b.return_done_share, b.max_expedition_turns) == (0.5, 260)
    monkeypatch.setenv("STRATEGY_PROFILE", "no-such-profile")
    assert get_profile().name == "baseline"
    monkeypatch.setenv("STRATEGY_PROFILE", "Combat")
    assert get_profile().name == "combat"


def test_strategy_accepts_profile_name_and_object(monkeypatch):
    import bot.modes as modes
    from bot.strategy import Strategy

    monkeypatch.setattr(modes, "MODE_FILE", Path("__nonexistent__"))
    monkeypatch.setenv("DATS_MODE", "normal")
    monkeypatch.delenv("STRATEGY_PROFILE", raising=False)
    monkeypatch.delenv("DATS_STRATEGY_PROFILE", raising=False)
    assert Strategy().profile.name == "baseline"
    assert Strategy("aggressive").profile.name == "aggressive"
    st = Strategy("conservative")
    assert st.expedition.return_done_share == 0.4
    assert st.expedition.max_expedition_turns == 200
    assert st.expedition.max_recall_coins == 1


def test_aggressive_splits_into_more_pelotons():
    from bot.strategy import Strategy

    arena = {
        "roundId": "split5",
        "turnNo": 5,
        "cells": [[x, 0] for x in range(-25, 26)],
        "walls": [[x, -1] for x in range(-25, 26)] + [[x, 1] for x in range(-25, 26)],
        "mice": [
            {"id": f"m{i}", "position": [i - 2, 0], "speed": 5, "hp": 100, "facing": "up", "pocket": {}}
            for i in range(5)
        ],
    }
    base = Strategy("baseline")
    base.world.round_id = "split5"
    base.world._circle = (0.0, 200.0, 220.0)
    base.world._circle_turn = 5
    base.decide(arena)
    assert len(base._sappers) == 1  # одна колонна

    agg = Strategy("aggressive")
    agg.world.round_id = "split5"
    agg.world._circle = (0.0, 200.0, 220.0)
    agg.world._circle_turn = 5
    agg.decide(arena)
    assert len(agg._sappers) >= 2  # peloton_size=2 -> колонн больше


def test_conservative_heals_at_80_aggressive_moves():
    from bot.strategy import Strategy

    def arena():
        return {
            "roundId": "heal80",
            "turnNo": 5,
            "cells": [[x, 0] for x in range(0, 30)],
            "walls": [],
            "coins": [[15, 0, 1]],
            "mice": [{"id": "a", "position": [10, 0], "speed": 5, "hp": 80, "pocket": {"cheese": 1}}],
        }

    cons = {c["id"]: c for c in Strategy("conservative").decide(arena())}
    assert cons["a"] == {"id": "a", "heal": 1}  # heal_below=85
    agg = {c["id"]: c for c in Strategy("aggressive").decide(arena())}
    assert "path" in agg["a"]  # heal_below=60: не тратим ход


def test_return_share_differs_by_profile():
    from bot.strategy import Strategy

    five = [(c, 30 + i, 100, 0, 0) for i, c in enumerate("abcde")]
    for name, expected in (("baseline", False), ("conservative", True)):
        st = Strategy(name)
        st.decide(_corridor(1, five))
        assert not st.expedition.returning
        st.decide(_corridor(2, five[:3]))  # двое ушли: done=2 из 5
        assert st.expedition.returning is expected, name


def test_shelter_threshold_conservative_vs_baseline():
    from bot.strategy import Strategy

    def arena():
        return {
            "roundId": "shelter3",
            "turnNo": 10,
            "size": [200, 200],
            "cells": [[x, 0] for x in range(0, 25)],
            "walls": [[x, -1] for x in range(0, 25)] + [[x, 1] for x in range(0, 25)] + [[-1, 0]],
            "mice": [
                {"id": "rich", "position": [10, 0], "speed": 5, "hp": 100, "facing": "right", "pocket": {"coins": 3}},
                {"id": "scout", "position": [14, 0], "speed": 5, "hp": 100, "facing": "right", "pocket": {"coins": 0}},
            ],
        }

    for name, sheltered in (("baseline", False), ("conservative", True)):
        st = Strategy(name)
        st.world.round_id = "shelter3"
        for x in range(0, 15):
            st.world.trodden.add((x, 0))
        st.decide(arena())
        assert ("rich" in st._sheltered_last) is sheltered, name


def test_economic_prioritizes_belt_over_boots():
    from bot.strategy import Strategy

    def arena():
        return {
            "roundId": "gear",
            "turnNo": 1,
            "cells": [[x, 5] for x in range(0, 11)],
            "walls": [],
            "boots": [[1, 5]],
            "belts": [[9, 5]],
            "mice": [{"id": "m1", "position": [5, 5], "speed": 5, "hp": 100, "pocket": {}, "equipment": {}}],
        }

    base = {c["id"]: c for c in Strategy("baseline").decide(arena())}
    assert base["m1"]["path"][-1] == [1, 5]  # boots 26 > belt 22 на равных расстояниях
    econ = {c["id"]: c for c in Strategy("economic").decide(arena())}
    assert econ["m1"]["path"][-1] == [9, 5]  # пояс x2.2 = 48.4


def test_combat_profile_allows_paid_nonlethal_backstab():
    from bot.strategy import Strategy

    def arena():
        return {
            "roundId": "atk_risk",
            "turnNo": 10,
            "cells": [[x, 5] for x in range(0, 16)],
            "walls": [],
            "mice": [{"id": "m1", "position": [2, 5], "facing": "right", "speed": 5, "hp": 100,
                      "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0}, "equipment": {}}],
            "enemy": [
                {"id": "e1", "position": [6, 5], "facing": "right", "hp": 100, "speed": 5,
                 "immunityTurns": 0, "dashCooldown": 2, "pocket": {"coins": 2, "cheese": 0},
                 "equipment": {}, "seenBy": ["m1"]},
                {"id": "e2", "position": [10, 5], "facing": "left", "hp": 100, "speed": 5,
                 "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0},
                 "equipment": {}, "seenBy": ["m1"]},
            ],
        }

    base = Strategy("baseline").decide(arena())[0]
    assert "target" not in base  # ответный риск 20 по полному HP-врагу baseline не окупает
    comb = Strategy("combat").decide(arena())[0]
    assert comb["target"] == "e1"  # combat: риск<=50 по врагу с 2 монетами допустим
    assert comb["path"] == [[3, 5], [4, 5], [5, 5], [6, 5]]


def test_adaptive_risk_adjust_by_mouse_state():
    from bot.profiles import PROFILES, mouse_risk_adjust

    adaptive = PROFILES["adaptive"]

    def mouse(coins=0, hp=100, cheese=0, equipment=None):
        return Mouse(id="x", pos=(0, 0), facing="up", speed=5, hp=hp, coins=coins,
                     cheese=cheese, equipment=equipment or {}, raw={})

    empty_f, empty_d = mouse_risk_adjust(adaptive, mouse())
    loaded_f, loaded_d = mouse_risk_adjust(adaptive, mouse(coins=4))
    wounded_f, wounded_d = mouse_risk_adjust(adaptive, mouse(hp=40))
    assert empty_f < 1.0 and empty_d > 1.0  # пустая здоровая — смелее
    assert loaded_f > 1.0 and loaded_d < 1.0  # гружёная — осторожнее
    assert wounded_f > loaded_f and wounded_d < 0.5  # раненая без сыра — осторожнее всех
    assert mouse_risk_adjust(PROFILES["baseline"], mouse(coins=4, hp=40)) == (1.0, 1.0)


def test_far_coin_detour_aggressive_only():
    from bot.strategy import Strategy

    def arena():
        return {
            "roundId": "far",
            "turnNo": 1,
            "exit": [60, 0],
            "size": [61, 1],
            "cells": [[x, 0] for x in range(0, 61)],
            "walls": [],
            "coins": [[14, 0, 2]],
            "mice": [{"id": "m", "position": [30, 0], "speed": 5, "hp": 100,
                      "facing": "right", "pocket": {"coins": 0}}],
        }

    base = Strategy("baseline").decide(arena())
    assert base[0]["path"][-1] == [35, 0]  # крюк за 2 монеты позади не окупается
    agg = Strategy("aggressive").decide(arena())
    assert agg[0]["path"][-1][0] < 30  # detour x1.4: разворачивается за кучей из 2 монет


def test_max_recall_coins_by_profile():
    import bot.expedition as ex
    from bot.world import World

    ex.DEFAULT_INCOME = 50.0
    try:
        results = {}
        for name, max_coins in (("baseline", 1), ("aggressive", 2)):
            w = World()
            w.update(_corridor(1, [(f"m{i}", 39, 100, 0, 0) for i in range(5)]))
            e = ex.Expedition(max_recall_coins=max_coins)
            e.update(w, {}, 900)
            w.update(_corridor(2, [("m0", 39, 100, 2, 0)]))
            e.update(w, {"m0": 8.0}, 900)
            results[name] = e.recall_now
        assert results == {"baseline": False, "aggressive": True}
    finally:
        ex.DEFAULT_INCOME = 8.0
