import json
from pathlib import Path

from bot.pathfinding import astar, bfs_all, is_valid_path, path_from_tree
from bot.strategy import Strategy
from bot.world import World

ARENA = json.loads((Path(__file__).parent / "fixtures" / "arena_synthetic.json").read_text(encoding="utf-8"))


def test_world_parses_arena():
    w = World()
    w.update(ARENA)
    assert w.turn == 125
    assert (13, 7) in w.coins and w.coins[(13, 7)] == 2
    assert (9, 8) in w.walls
    assert len(w.mice) == 2


def test_world_resets_on_new_round():
    w = World()
    w.update(ARENA)
    w.update({**ARENA, "roundId": "other", "cells": [], "walls": [], "coins": []})
    assert not w.coins and (9, 8) not in w.walls


def test_bfs_and_astar_agree():
    free = {(x, 0) for x in range(6)}
    p1 = path_from_tree(bfs_all((0, 0), free.__contains__), (5, 0))
    p2 = astar((0, 0), (5, 0), free.__contains__)
    assert p1 == p2 == [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]


def test_path_validation():
    assert is_valid_path((10, 7), [(11, 7), (12, 7), (12, 8)], 5)
    assert not is_valid_path((10, 7), [(11, 8)], 5)  # диагональ
    assert not is_valid_path((0, 0), [(i, 0) for i in range(1, 7)], 5)  # длиннее speed


def test_strategy_goes_for_coin_and_heals():
    cmds = {c["id"]: c for c in Strategy().decide(ARENA)}
    assert cmds["mouse-1"]["path"][-1] == [13, 7]
    assert is_valid_path((10, 7), [tuple(c) for c in cmds["mouse-1"]["path"]], 5)
    assert cmds["mouse-2"] == {"id": "mouse-2", "heal": 1}


def _ring_arena():
    # Кольцо-коридор вокруг центра (0, 0) радиусом ~10 клеток, мышь на (10, 0).
    import math
    cells = sorted({(round(10 * math.cos(a / 100)), round(10 * math.sin(a / 100))) for a in range(0, 629)})
    cells += [(0, 0)]
    return {
        "roundId": "ring", "turnNo": 1, "nextTurnIn": 1,
        "mice": [{"id": "a", "position": [10, 0], "speed": 5, "hp": 100, "pocket": {}},
                 {"id": "b", "position": [10, 1], "speed": 5, "hp": 100, "pocket": {}}],
        "cells": [list(c) for c in cells], "walls": [], "exit": [0, 0],
    }


def test_ring_mode_runner_moves_along_ring(monkeypatch):
    import math

    import bot.modes as modes
    monkeypatch.setattr(modes, "MODE_FILE", Path("__nonexistent__"))
    monkeypatch.setenv("DATS_MODE", "ring")
    st = Strategy()
    cmds = {c["id"]: c for c in st.decide(_ring_arena())}
    end = cmds["a"]["path"][-1]
    assert abs(math.hypot(*end) - 10) <= 1.5  # остался на кольце
    assert end != [10, 0] and len(cmds["a"]["path"]) >= 3  # и реально продвинулся


def test_balls_mode_goes_into_ball(monkeypatch):
    import bot.modes as modes
    monkeypatch.setattr(modes, "MODE_FILE", Path("__nonexistent__"))
    monkeypatch.setenv("DATS_MODE", "balls")
    arena = {
        "roundId": "b", "turnNo": 1,
        "mice": [{"id": "a", "position": [0, 0], "speed": 5, "hp": 100, "pocket": {"coins": 0}}],
        "cells": [[x, 0] for x in range(0, 20)], "walls": [],
        "traps": [{"position": [12, 0]}],
    }
    cmd = Strategy().decide(arena)[0]
    assert cmd["path"][-1][0] >= 3  # пошла навстречу опасной зоне шара
