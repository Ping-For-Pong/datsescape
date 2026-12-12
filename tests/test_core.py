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


def test_fit_circle_finds_center():
    from bot.geometry import center_cell
    assert center_cell([(110, 50), (50, 110), (-10, 50)]) == (50, 50)
    assert center_cell([(0, 0), (1, 1)]) is None


def _corridor_arena(turn, mice, round_id="r"):
    return {
        "roundId": round_id, "turnNo": turn, "exit": [0, 0],
        "cells": [[x, 0] for x in range(0, 40)], "walls": [],
        "mice": [{"id": i, "position": [x, 0], "speed": 5, "hp": 100, "pocket": {"coins": c}} for i, x, c in mice],
    }


def test_return_phase_after_half_squad_gone(monkeypatch):
    monkeypatch.setenv("DATS_MODE", "normal")
    import bot.modes as modes
    monkeypatch.setattr(modes, "MODE_FILE", Path("__nonexistent__"))
    st = Strategy()
    six = [(c, 30 + i, 0) for i, c in enumerate("abcdefgh")]
    st.decide(_corridor_arena(1, six))
    assert not st.expedition.returning
    # Четверо из восьми ушли — половина отряда готова, остальные (их >3, отзыв недоступен) идут к выходу.
    cmds = {c["id"]: c for c in st.decide(_corridor_arena(2, six[:4]))}
    assert st.expedition.returning
    assert cmds["a"]["path"][-1][0] < 30


def test_recall_stragglers_when_waiting_is_expensive(monkeypatch):
    import bot.expedition as ex
    import bot.modes as modes
    monkeypatch.setattr(modes, "MODE_FILE", Path("__nonexistent__"))
    monkeypatch.setenv("DATS_MODE", "normal")
    monkeypatch.setattr(ex, "DEFAULT_INCOME", 50.0)
    st = Strategy()
    squad = [(f"m{i}", 39, 0) for i in range(4)]
    st.decide(_corridor_arena(1, squad))
    cmds = st.decide(_corridor_arena(2, [("m0", 39, 0)]))  # одна пустая мышь далеко от выхода
    assert st.want_recall and cmds  # команды мышам всё равно посчитаны (на случай отказа)


def test_spawn_points_recorded_per_expedition(monkeypatch):
    import bot.modes as modes
    monkeypatch.setattr(modes, "MODE_FILE", Path("__nonexistent__"))
    st = Strategy()
    st.decide(_corridor_arena(1, [("a", 10, 0)]))
    st.decide(_corridor_arena(2, []))
    st.decide(_corridor_arena(9, [("b", 20, 0)]))
    assert st.world.spawn_points == [(10, 0), (20, 0)]
    assert st.expedition.number == 2


def test_real_arena_parses_and_moves_are_valid():
    real = json.loads((Path(__file__).parent / "fixtures" / "arena_real.json").read_text(encoding="utf-8"))
    st = Strategy()
    cmds = st.decide(real)
    pos = {m["id"]: tuple(m["position"]) for m in real["mice"]}
    for c in cmds:
        if c.get("path"):
            assert is_valid_path(pos[c["id"]], [tuple(p) for p in c["path"]], 5)


def test_spawn_entrance_is_learned():
    st = Strategy()
    st.decide(ARENA)
    path = st.last_paths["mouse-1"]
    nxt = {**ARENA, "turnNo": 126, "moves": [{"mouseId": "mouse-1", "steps": 1, "requested": len(path), "reason": "spawn"}]}
    st.decide(nxt)
    assert path[1] in st.world.blocked


def test_ball_danger_follows_facing_and_bounces():
    w = World()
    w.update({"roundId": "x", "turnNo": 1, "cells": [[x, 0] for x in range(10)], "walls": [[-1, 0], [10, 0]],
              "traps": [{"position": [7, 0], "type": "ball", "facing": "right", "active": True}]})
    d = w.ball_danger()
    assert (9, 0) in d and (6, 0) in d  # докатился до стены и отскочил назад
    assert (1, 0) not in d


def test_mouse_with_unknown_behind_still_moves():
    # Мышь видит только клетки перед собой; сзади неизвестность. Раньше она «застревала».
    arena = {"roundId": "u", "turnNo": 1, "cells": [[5, 5]], "walls": [[4, 5], [6, 5], [5, 6]],
             "mice": [{"id": "a", "position": [5, 5], "speed": 5, "hp": 100, "pocket": {}}]}
    cmds = Strategy().decide(arena)
    assert cmds and cmds[0]["path"][0] == [5, 4]


def _recall_setup(monkeypatch, n_left, turn=2):
    import bot.expedition as ex
    import bot.modes as modes
    monkeypatch.setattr(modes, "MODE_FILE", Path("__nonexistent__"))
    monkeypatch.setenv("DATS_MODE", "normal")
    monkeypatch.setattr(ex, "DEFAULT_INCOME", 50.0)
    st = Strategy()
    st.decide(_corridor_arena(turn - 1, [(f"m{i}", 39, 0) for i in range(5)]))
    st.decide(_corridor_arena(turn, [(f"m{i}", 39, 0) for i in range(n_left)]))
    return st


def test_no_recall_with_three_mice(monkeypatch):
    # Сервер: "recall needs fewer than 3 active mice, the squad has 3".
    assert not _recall_setup(monkeypatch, 3).want_recall
    assert _recall_setup(monkeypatch, 2).want_recall


def test_no_recall_near_round_end(monkeypatch):
    assert not _recall_setup(monkeypatch, 1, turn=880).want_recall


def test_recall_error_is_learned():
    from bot.expedition import Expedition
    e = Expedition()
    assert e.learn_recall_error(["recall needs fewer than 2 active mice, the squad has 2"], 10)
    assert e.recall_threshold == 2 and e.recall_rejected_turn == 10
    assert not e.learn_recall_error(["something else"], 11)


def test_hatch_from_moves_is_avoided():
    st = Strategy()
    st.decide(ARENA)
    nxt = {**ARENA, "turnNo": 126, "moves": [{"mouseId": "mouse-1", "steps": 2, "requested": 3,
                                             "reason": "trap", "position": [12, 7], "alive": True}]}
    st.decide(nxt)
    assert (12, 7) in st.world.traps
    later = {**nxt, "turnNo": 140, "moves": []}
    st.decide(later)
    assert st.world.trap_active((12, 7))  # люк снова активен — путь через него запрещён


def test_warm_start_restores_map(tmp_path):
    rec = tmp_path / "r.jsonl"
    rows = [{"kind": "arena", "data": {**ARENA, "turnNo": 100}},
            {"kind": "arena", "data": {**ARENA, "turnNo": 101, "walls": [[50, 50]],
                                       "moves": [{"mouseId": "x", "reason": "trap", "position": [11, 8]}]}},
            {"kind": "arena", "data": {**ARENA, "turnNo": 125}}]
    rec.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    st = Strategy()
    assert st.warm_start(rec, ARENA["roundId"], 125) == 2
    assert (50, 50) in st.world.walls and (11, 8) in st.world.traps


def test_exploration_target_is_kept():
    # Длинный коридор: цель разведки не должна меняться от хода к ходу.
    cells = [[x, 0] for x in range(0, 30)]
    st = Strategy()
    a1 = {"roundId": "k", "turnNo": 1, "cells": cells, "walls": [],
          "mice": [{"id": "a", "position": [15, 0], "speed": 5, "hp": 100, "pocket": {}}]}
    st.decide(a1)
    t1 = st.targets["a"][0]
    a2 = {**a1, "turnNo": 2, "mice": [{"id": "a", "position": [15 + (5 if t1[0] > 15 else -5), 0],
                                       "speed": 5, "hp": 100, "pocket": {}}]}
    st.decide(a2)
    assert st.targets["a"][0] == t1


def test_no_recall_when_carrying_coins(monkeypatch):
    import bot.expedition as ex
    import bot.modes as modes
    monkeypatch.setattr(modes, "MODE_FILE", Path("__nonexistent__"))
    monkeypatch.setattr(ex, "DEFAULT_INCOME", 50.0)
    st = Strategy()
    st.decide(_corridor_arena(1, [(f"m{i}", 39, 0) for i in range(5)]))
    st.decide(_corridor_arena(2, [("m0", 39, 2)]))
    assert not st.want_recall


def test_departures_are_counted():
    st = Strategy()
    a1 = {**ARENA, "mice": [{"id": "m1", "position": [10, 7], "hp": 100, "pocket": {"coins": 3}},
                            {"id": "m2", "position": [11, 7], "hp": 100, "pocket": {"coins": 2}}]}
    st.decide(a1)
    a2 = {**ARENA, "turnNo": 126, "mice": [],
          "moves": [{"mouseId": "m1", "alive": True, "position": [12, 7]},
                    {"mouseId": "m2", "alive": False, "reason": "dead", "position": [11, 7]}]}
    st.decide(a2)
    assert st.stats["coins"] == 3 and st.stats["evacuated"] == 1 and st.stats["dead"] == 1


def test_two_mice_never_share_end_cell():
    cells = [[x, y] for x in range(0, 12) for y in range(0, 3)]
    arena = {"roundId": "e", "turnNo": 1, "cells": cells, "walls": [], "coins": [[11, 1, 1]],
             "mice": [{"id": "a", "position": [5, 0], "speed": 5, "hp": 100, "pocket": {}},
                      {"id": "b", "position": [5, 2], "speed": 5, "hp": 100, "pocket": {}}]}
    st = Strategy()
    st.targets = {"a": ((11, 1), 1), "b": ((11, 1), 1)}  # одна и та же сохранённая цель
    cmds = st.decide(arena)
    ends = [tuple(c["path"][-1]) for c in cmds if c.get("path")]
    assert len(ends) == len(set(ends))


def test_wounded_mouse_prefers_trodden_cells():
    # Два пути одинаковой длины до монеты; верхний проверен, нижний нет.
    cells = [[x, y] for x in range(0, 5) for y in range(0, 3)]
    walls = [[1, 1], [2, 1], [3, 1]]
    arena = {"roundId": "t", "turnNo": 1, "cells": cells, "walls": walls, "coins": [[4, 1, 1]],
             "enemy": [{"id": "e", "position": [9, 9], "walked": [[1, 0], [2, 0], [3, 0]]}],
             "mice": [{"id": "a", "position": [0, 1], "speed": 5, "hp": 40, "pocket": {}}]}
    cmd = Strategy().decide(arena)[0]
    assert [1, 0] in cmd["path"]


def test_heal_at_60():
    arena = {**ARENA, "mice": [{"id": "a", "position": [10, 7], "hp": 60, "pocket": {"cheese": 1}}]}
    assert Strategy().decide(arena)[0] == {"id": "a", "heal": 1}


def test_ball_out_of_view_is_tracked():
    w = World()
    corridor = [[x, 0] for x in range(0, 30)]
    w.update({"roundId": "g", "turnNo": 1, "cells": corridor, "walls": [[-1, 0], [30, 0]],
              "traps": [{"position": [2, 0], "type": "ball", "facing": "right", "active": False}]})
    # Шар ушёл из обзора (видим только клетки 0..5) — но он катится дальше на 6 клеток за ход.
    w.update({"roundId": "g", "turnNo": 2, "cells": [[x, 0] for x in range(0, 6)], "walls": [], "traps": []})
    d = w.ball_danger()
    assert (8, 0) in d and (14, 0) in d


def test_dead_mice_do_not_count_as_done():
    from bot.expedition import Expedition
    w = World()
    mice = [{"id": str(i), "position": [i, 0], "hp": 100, "pocket": {}} for i in range(5)]
    w.update({"roundId": "x", "turnNo": 1, "cells": [[i, 0] for i in range(10)], "mice": mice})
    e = Expedition()
    e.update(w, {}, 900)
    # Погибли трое из пяти: это не повод идти домой вдвоём «как будто сдали»...
    for _ in range(3):
        e.note_death()
    w.update({"roundId": "x", "turnNo": 2, "mice": mice[:2]})
    e.update(w, {m["id"]: 300 for m in mice[:2]}, 900)
    assert e.dead == 3 and e._evacuated_guess() == 0
    # ...но отряд выбит (меньше порога отзыва) — фаза возврата, чтобы отозвать выживших.
    assert e.returning


def test_trap_avoided_one_turn_before_it_rearms():
    w = World()
    w.update({"roundId": "h", "turnNo": 10, "cells": [[0, 0], [1, 0]]})
    w.traps[(1, 0)] = 12  # включится на ходу 12; команда хода 10 исполняется на 11-м
    assert w.trap_active((1, 0))


def test_hatch_cell_is_not_trodden():
    w = World()
    w.update({"roundId": "h", "turnNo": 1, "cells": [[0, 0]],
              "mice": [{"id": "a", "position": [0, 0], "hp": 50, "pocket": {}}]})
    w.mark_trap((0, 0), 1)
    assert not w.is_trodden((0, 0))


def test_going_home_beyond_search_radius_heads_to_center():
    # Коридор длиной 200 к «центру»: выход дальше радиуса поиска, мышь всё равно идёт к нему.
    from bot import strategy as s
    cells = [[x, 0] for x in range(0, 200)]
    arena = {"roundId": "f", "turnNo": 1, "cells": cells, "walls": [],
             "mice": [{"id": "a", "position": [0, 0], "speed": 5, "hp": 100, "pocket": {"coins": 5}}]}
    st = Strategy()
    st.world.exit = (199, 0)
    cmd = st.decide(arena)[0]
    assert cmd["path"][-1][0] > 0
    assert s.INWARD_K > 2


def test_viz_server_reads_whole_lines(tmp_path):
    from tools.viz_server import list_rounds, read_chunk, record_path
    p = tmp_path / "r1.jsonl"
    p.write_bytes(b'{"a":1}\n{"b":2}\n{"c":')  # последняя строка ещё пишется
    data, nxt = read_chunk(p, 0)
    assert data == b'{"a":1}\n{"b":2}\n' and nxt == len(data)
    assert read_chunk(p, nxt)[0] == b""
    assert record_path("../x", tmp_path) is None and record_path("r1", tmp_path) == p
    assert list_rounds(tmp_path)[0]["round"] == "r1"


def test_dead_end_wall_does_not_trap_mouse_going_to_center():
    """Мышь у внутренней кольцевой стены не застревает в ближайшем к центру тупике,
    а выходит назад и идёт в обход к открытой границе (реальный кейс 18513)."""
    # Коридор x=10, y=0..15; тупик в (9, 8) ближе к центру (0, 8), но закрыт стенами.
    # Открытый проход вверх только в (10, 0) -> неизвестная (10, -1).
    cells = [[10, y] for y in range(0, 16)] + [[9, 8]]
    walls = (
        [[9, y] for y in range(0, 16) if y != 8]
        + [[8, 8]]
        + [[11, y] for y in range(0, 16)]
        + [[10, 16]]
    )
    arena = {
        "roundId": "deadend",
        "turnNo": 10,
        "cells": cells,
        "walls": walls,
        "mice": [{"id": "m1", "position": [9, 8], "speed": 5, "hp": 75, "facing": "left", "pocket": {"coins": 7}}],
    }
    st = Strategy()
    st.world._circle = (0.0, 8.0, 20.0)
    st.world._circle_turn = 10
    cmds = st.decide(arena)
    assert cmds and cmds[0]["path"][-1][1] < 8  # вышла из тупика (9,8) и пошла вверх к проходу (10,0)!


def test_evacuation_confirms_exact_exit_cell():
    st = Strategy()
    a1 = {**ARENA, "turnNo": 100, "mice": [{"id": "m1", "position": [50, 50], "hp": 100, "pocket": {"coins": 3}}]}
    st.decide(a1)
    a2 = {
        **ARENA,
        "turnNo": 101,
        "mice": [],
        "moves": [{"mouseId": "m1", "alive": True, "position": [52, 50]}],
    }
    st.decide(a2)
    assert st.world.exit == (52, 50)


def test_defense_turns_to_face_backstab_threat():
    # Враг сзади (слева от нас, смотрит вправо) может ударить в спину на 50 HP — мышь разворачивается лицом.
    cells = [[x, 5] for x in range(0, 15)]
    arena = {
        "roundId": "def1",
        "turnNo": 10,
        "cells": cells,
        "walls": [],
        "mice": [{"id": "m1", "position": [10, 5], "facing": "right", "speed": 5, "hp": 50,
                  "immunityTurns": 0, "dashCooldown": 2, "pocket": {"coins": 3, "cheese": 0}, "equipment": {}}],
        "enemy": [{"id": "e1", "position": [4, 5], "facing": "right", "hp": 100, "speed": 5,
                   "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0},
                   "equipment": {}, "seenBy": ["m1"]}],
    }
    cmd = Strategy().decide(arena)[0]
    assert cmd == {"id": "m1", "facing": "left"}


def test_opportunistic_dash_kills_loaded_enemy():
    # Наша мышь смотрит вправо, видит раненого врага с монетами спиной к нам в 4 клетках — убиваем рывком!
    cells = [[x, 5] for x in range(0, 15)]
    arena = {
        "roundId": "atk1",
        "turnNo": 10,
        "cells": cells,
        "walls": [],
        "mice": [{"id": "m1", "position": [2, 5], "facing": "right", "speed": 5, "hp": 100,
                  "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0}, "equipment": {}}],
        "enemy": [{"id": "e1", "position": [6, 5], "facing": "right", "hp": 50, "speed": 5,
                   "immunityTurns": 0, "dashCooldown": 2, "pocket": {"coins": 3, "cheese": 0},
                   "equipment": {}, "seenBy": ["m1"]}],
    }
    cmd = Strategy().decide(arena)[0]
    assert cmd["target"] == "e1"
    assert cmd["path"] == [[3, 5], [4, 5], [5, 5], [6, 5]]


def test_ball_escape_when_standing_in_corridor():
    # Мышь в коридоре под катящимся шаром — обязана свернуть в карман, даже если сосед по коридору тоже в danger.
    cells = [[x, 5] for x in range(0, 12)] + [[5, 6]]
    walls = [[x, 4] for x in range(0, 12)] + [[x, 6] for x in range(0, 12) if x != 5]
    arena = {
        "roundId": "esc",
        "turnNo": 5,
        "cells": cells,
        "walls": walls,
        "traps": [{"position": [1, 5], "type": "ball", "facing": "right", "active": True}],
        "mice": [{"id": "m1", "position": [4, 5], "facing": "right", "speed": 5, "hp": 100, "pocket": {}}],
    }
    cmd = Strategy().decide(arena)[0]
    assert cmd["path"][-1] == [5, 6]


def test_walked_intermediate_cells_marked_passable_no_phantom_frontier():
    """Регрессия бага 18515/18516:
    1) Замкнутая 1-клеточная теневая дыра (5, 5) внутри комнаты игнорируется в пользу
       открытого выхода из комнаты (y=6 -> y=7), а не удерживает мышь в комнате.
    2) Промежуточные клетки пути (path[:steps]) добавляются в world.passable."""
    cells = [[x, y] for x in range(4, 7) for y in range(4, 7) if (x, y) != (5, 5)]
    walls = [[3, y] for y in range(3, 8)] + [[7, y] for y in range(3, 8)] + [[x, 3] for x in range(4, 7)]
    arena1 = {
        "roundId": "ph",
        "turnNo": 10,
        "cells": cells,
        "walls": walls,
        "mice": [{"id": "m1", "position": [6, 4], "speed": 7, "hp": 100, "facing": "up", "pocket": {}}],
    }
    st = Strategy()
    st.world.round_id = "ph"
    st.world._circle = (5.0, -50.0, 80.0)
    st.world._circle_turn = 10
    cmd1 = st.decide(arena1)[0]
    # Игнорирует 1-клеточную полость (5, 5) и уходит через открытый выход вниз (y >= 7)!
    assert cmd1["path"][-1][1] >= 7
    # Даже если мышь прошла (5, 5) транзитом и на следующем ходу (5, 5) не пришла в cells — она passable!
    st.last_paths["m1"] = [(5, 4), (5, 5), (4, 5)]
    arena2 = {
        "roundId": "ph",
        "turnNo": 11,
        "cells": [[4, 4], [4, 5]],
        "walls": [],
        "moves": [{"mouseId": "m1", "steps": 3, "requested": 3, "completed": True, "alive": True, "position": [4, 5]}],
        "mice": [{"id": "m1", "position": [4, 5], "speed": 7, "hp": 100, "facing": "up", "pocket": {}}],
    }
    st.decide(arena2)
    assert (5, 5) in st.world.passable
    assert (5, 4) not in st.world.frontier()


def test_coordinated_pairs_split_across_two_branches():
    """Алгоритм Бургарда между колоннами: отряд из 8 мышей (2 колонны по 4) на Т-образном
    перекрёстке расходится — одна колонна идёт в левый коридор, вторая в правый."""
    cells = [[x, 0] for x in range(-25, 26)]
    walls = [[x, -1] for x in range(-25, 26)] + [[x, 1] for x in range(-25, 26)]
    arena = {
        "roundId": "split",
        "turnNo": 5,
        "cells": cells,
        "walls": walls,
        "mice": [
            {"id": f"m{i}", "position": [i - 4, 0], "speed": 5, "hp": 100, "facing": "up", "pocket": {}}
            for i in range(8)
        ],
    }
    st = Strategy()
    st.world.round_id = "split"
    st.world._circle = (0.0, 200.0, 220.0)
    st.world._circle_turn = 5
    cmds = {c["id"]: c for c in st.decide(arena)}
    dirs = [cmds[f"m{i}"]["path"][-1][0] - (i - 4) for i in range(8) if "path" in cmds[f"m{i}"]]
    assert any(d < 0 for d in dirs) and any(d > 0 for d in dirs)


def test_defense_does_not_freeze_when_lethal_even_after_turn():
    # У мыши 20 HP: даже лобовой удар (20 HP) смертелен — не тратим ход на бесполезный поворот.
    cells = [[x, 5] for x in range(0, 15)]
    arena = {
        "roundId": "def2",
        "turnNo": 10,
        "cells": cells,
        "walls": [],
        "mice": [{"id": "m1", "position": [10, 5], "facing": "right", "speed": 5, "hp": 20,
                  "immunityTurns": 0, "dashCooldown": 2, "pocket": {"coins": 1, "cheese": 0}, "equipment": {}}],
        "enemy": [{"id": "e1", "position": [4, 5], "facing": "right", "hp": 100, "speed": 5,
                   "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0},
                   "equipment": {}, "seenBy": ["m1"]}],
    }
    cmd = Strategy().decide(arena)[0]
    assert "facing" not in cmd


def test_aggressive_two_mouse_focus_kill_on_zero_coin_enemy():
    # Две наши мыши сзади от врага без монет (100 HP) — убиваем его фокусом (50 + 50 = 100)!
    cells = [[x, y] for x in range(0, 12) for y in range(4, 7)]
    arena = {
        "roundId": "focus",
        "turnNo": 10,
        "cells": cells,
        "walls": [],
        "mice": [
            {"id": "m1", "position": [2, 5], "facing": "right", "speed": 5, "hp": 100,
             "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0}, "equipment": {}},
            {"id": "m2", "position": [6, 4], "facing": "down", "speed": 5, "hp": 100,
             "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0}, "equipment": {}},
        ],
        "enemy": [{"id": "e1", "position": [6, 5], "facing": "right", "hp": 80, "speed": 5,
                   "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0},
                   "equipment": {}, "seenBy": ["m1", "m2"]}],
    }
    cmds = Strategy().decide(arena)
    assert len(cmds) == 2 and all(c.get("target") == "e1" for c in cmds)


def test_wounded_mouse_sheltered_behind_healthy_sapper():
    """Колонна с ротацией сапёра: раненая мышь (40 HP, 0 сыра) не лезет на непроверенные клетки,
    а остаётся в безопасном эскорте на trodden позади здорового сапёра."""
    cells = [[x, 0] for x in range(0, 21)]
    walls = [[x, -1] for x in range(0, 21)] + [[x, 1] for x in range(0, 21)] + [[-1, 0]]
    arena = {
        "roundId": "convoy_w",
        "turnNo": 5,
        "size": [200, 200],
        "cells": cells,
        "walls": walls,
        "mice": [
            {"id": "m0", "position": [10, 0], "speed": 5, "hp": 40, "facing": "right", "pocket": {"coins": 3}},
            {"id": "m1", "position": [14, 0], "speed": 5, "hp": 100, "facing": "right", "pocket": {"coins": 0}},
            {"id": "m2", "position": [12, 0], "speed": 5, "hp": 100, "facing": "right", "pocket": {"coins": 0}},
        ],
    }
    st = Strategy()
    st.world.round_id = "convoy_w"
    # Проверенные клетки — только 0..14; дальше (15..20) — неразведанный пол с возможными люками.
    for x in range(0, 15):
        st.world.trodden.add((x, 0))
    cmds = {c["id"]: c for c in st.decide(arena)}
    # Здоровый сапёр m1 (100 HP, 0 монет) пробивает вперёд (x >= 18),
    # а раненая m0 (40 HP, 3 монеты) остаётся строго на trodden (x <= 14)!
    assert cmds["m1"]["path"][-1][0] >= 18
    if "path" in cmds["m0"]:
        assert all(tuple(p) in st.world.trodden for p in cmds["m0"]["path"])
    else:
        assert "facing" in cmds["m0"]


def test_ten_mouse_prod_squad_splits_into_two_pelotons():
    """На финале (10 мышей) отряд делится на две колонны по 5 мышей (Бургард между колоннами)."""
    cells = [[x, 20] for x in range(380, 443)]
    walls = [[x, 19] for x in range(380, 443)] + [[x, 21] for x in range(380, 443)]
    arena = {
        "roundId": "prod10",
        "turnNo": 1,
        "size": [823, 823],
        "cells": cells,
        "walls": walls,
        "mice": [
            {"id": f"m{i}", "position": [406 + i, 20], "speed": 5, "hp": 100, "facing": "down", "pocket": {}}
            for i in range(10)
        ],
    }
    cmds = {c["id"]: c for c in Strategy().decide(arena)}
    dirs = [cmds[f"m{i}"]["path"][-1][0] - (406 + i) for i in range(10) if "path" in cmds[f"m{i}"]]
    assert any(d < 0 for d in dirs) and any(d > 0 for d in dirs)


def test_sapper_rotates_immediately_after_trap_hit():
    """Как только сапёр наступает на люк (100 -> 50 HP, 0 сыра), роль сапёра мгновенно переходит
    здоровой мыши позади него, а раненый сапёр уходит в эскорт."""
    cells = [[x, 0] for x in range(0, 25)]
    walls = [[x, -1] for x in range(0, 25)] + [[x, 1] for x in range(0, 25)] + [[-1, 0]]
    st = Strategy()
    a1 = {
        "roundId": "rot",
        "turnNo": 1,
        "size": [200, 200],
        "cells": cells,
        "walls": walls,
        "mice": [
            {"id": "m1", "position": [14, 0], "speed": 5, "hp": 100, "facing": "right", "pocket": {}},
            {"id": "m2", "position": [10, 0], "speed": 5, "hp": 100, "facing": "right", "pocket": {}},
        ],
    }
    st.decide(a1)
    assert st._sappers[0] == "m1"
    # На следующем ходу m1 поймала люк (50 HP, 0 сыра) — сапёром мгновенно становится здоровая m2!
    a2 = {
        "roundId": "rot",
        "turnNo": 2,
        "size": [200, 200],
        "cells": cells,
        "walls": walls,
        "mice": [
            {"id": "m1", "position": [15, 0], "speed": 5, "hp": 50, "facing": "right", "pocket": {}},
            {"id": "m2", "position": [13, 0], "speed": 5, "hp": 100, "facing": "right", "pocket": {}},
        ],
    }
    st.decide(a2)
    assert st._sappers[0] == "m2"


def test_ball_danger_includes_bounce_off_unknown_wall():
    """Регрессия 18518 (t=18): шар [28, 385] летит вверх на неизвестную клетку [28, 384] —
    учитываем возможный отскок вниз через [28, 388]."""
    w = World()
    w.update({
        "roundId": "bb",
        "turnNo": 17,
        "cells": [[28, y] for y in range(385, 392)] + [[27, 388]],
        "walls": [],
        "traps": [{"position": [28, 385], "type": "ball", "facing": "up", "active": True}],
    })
    d = w.ball_danger()
    assert (28, 388) in d


def test_wounded_mouse_prioritizes_cheese_over_coin():
    """Раненая мышь (50 HP, 0 сыра) при равном расстоянии выбирает сыр, а не монету."""
    cells = [[x, 5] for x in range(0, 11)]
    arena = {
        "roundId": "ch_prio",
        "turnNo": 1,
        "cells": cells,
        "walls": [],
        "coins": [[1, 5, 1]],
        "cheese": [[9, 5, 1]],
        "mice": [{"id": "m1", "position": [5, 5], "speed": 5, "hp": 50, "pocket": {"coins": 0, "cheese": 0}}],
    }
    cmd = Strategy().decide(arena)[0]
    assert cmd["path"][-1] == [9, 5]


def test_no_recall_after_deep_inward_penetration():
    """Регрессия Exp #9 18518: не отзываем отряд, если выжившая здоровая мышь уже пробила >25% пути к центру."""
    from bot.expedition import Expedition
    w = World()
    w.update({
        "roundId": "deep",
        "turnNo": 1,
        "size": [823, 823],
        "cells": [[800, 411]],
        "mice": [{"id": f"m{i}", "position": [800, 411], "hp": 100, "pocket": {}} for i in range(5)],
    })
    e = Expedition()
    e.update(w, {f"m{i}": 100.0 for i in range(5)}, 900)
    for _ in range(4):
        e.note_death()
    w.update({
        "roundId": "deep",
        "turnNo": 80,
        "size": [823, 823],
        "cells": [[680, 411]],
        "mice": [{"id": "m0", "position": [680, 411], "hp": 100, "pocket": {"coins": 0}}],
    })
    e.update(w, {"m0": 80.0}, 900)
    assert not e.recall_now


def test_own_spawn_exit_not_permanently_blocked_while_teammate_inside():
    """Регрессия Exp #1 18518: пока союзник ещё внутри нашего спавна, reason=spawn
    при шаге снаружи не замуровывает выход в w.blocked."""
    st = Strategy()
    a1 = {
        "roundId": "sp1",
        "turnNo": 1,
        "size": [823, 823],
        "cells": [[x, 398] for x in range(12, 18)],
        "walls": [],
        "mice": [
            {"id": "out", "position": [16, 398], "speed": 5, "hp": 100, "pocket": {}},
            {"id": "in1", "position": [13, 398], "speed": 5, "hp": 100, "pocket": {}},
        ],
    }
    st.world.update(a1)
    st.expedition.update(st.world, {}, 900)
    st.world.spawn_points = [(13, 398)]
    st.last_paths["out"] = [(15, 398)]
    a2 = {
        **a1,
        "turnNo": 2,
        "moves": [{"mouseId": "out", "steps": 0, "requested": 1, "reason": "spawn"}],
    }
    st.decide(a2)
    assert (15, 398) not in st.world.blocked


def test_disconnected_wounded_follower_does_not_oscillate_after_teleport():
    """Регрессия 18519 (t=533..562): если сапёра перекинуло телепортом в другую компоненту
    связности, раненый ведомый не залипает на месте, а идёт по глобальному полю к открытой границе."""
    # Компонента 1 (раненая m0): коридор x=10..20 (тупик справа в 20, открыто влево в 10).
    # Компонента 2 (здоровый сапёр m1): отдельно в x=100..110 (разрыв из-за телепорта!).
    cells = [[x, 5] for x in range(10, 21)] + [[x, 5] for x in range(100, 111)]
    walls = (
        [[x, 4] for x in range(10, 22)]
        + [[x, 6] for x in range(10, 22)]
        + [[21, 5]]
        + [[x, 4] for x in range(99, 112)]
        + [[x, 6] for x in range(99, 112)]
    )
    arena = {
        "roundId": "disc_tp",
        "turnNo": 50,
        "size": [400, 400],
        "cells": cells,
        "walls": walls,
        "mice": [
            {"id": "m0", "position": [20, 5], "speed": 5, "hp": 50, "facing": "right", "pocket": {}},
            {"id": "m1", "position": [105, 5], "speed": 5, "hp": 100, "facing": "right", "pocket": {}},
        ],
    }
    st = Strategy()
    cmds = {c["id"]: c for c in st.decide(arena)}
    # Раненая m0 должна уверенно выходить из тупика (влево к открытой границе x=10), а не топтаться в 20!
    assert cmds["m0"]["path"][-1][0] <= 16
    assert "m0" not in st._sheltered_last


def test_heal_at_75_prevents_ball_oneshot():
    """Регрессия 18519 (t=596, 812, 844): мышь с 75 HP и сыром сразу лечится до 100 HP,
    чтобы не умереть с одного удара шара (−75 HP)."""
    arena = {**ARENA, "mice": [{"id": "a", "position": [10, 7], "hp": 75, "pocket": {"coins": 5, "cheese": 2}}]}
    assert Strategy().decide(arena)[0] == {"id": "a", "heal": 1}


def test_sheltered_mouse_flees_enemy_zone_along_trodden():
    """Регрессия 18520 (t=98..133): раненая мышь (50 HP) в эскорте не крутит facing на месте,
    когда рядом враг с готовым рывком, а отходит по trodden из enemy_zone."""
    cells = [[x, 5] for x in range(0, 20)]
    walls = [[x, 4] for x in range(0, 20)] + [[x, 6] for x in range(0, 20)]
    arena = {
        "roundId": "flee_e",
        "turnNo": 20,
        "size": [400, 400],
        "cells": cells,
        "walls": walls,
        "mice": [
            {"id": "wounded", "position": [10, 5], "speed": 5, "hp": 50, "facing": "right",
             "immunityTurns": 0, "dashCooldown": 3, "pocket": {"coins": 1, "cheese": 0}, "equipment": {}},
            {"id": "sapper", "position": [14, 5], "speed": 5, "hp": 100, "facing": "right",
             "immunityTurns": 0, "dashCooldown": 3, "pocket": {"coins": 0, "cheese": 0}, "equipment": {}},
        ],
        "enemy": [
            {"id": "e1", "position": [11, 5], "hp": 100, "speed": 5, "facing": "left",
             "immunityTurns": 0, "dashCooldown": 0, "pocket": {}, "equipment": {}, "seenBy": ["wounded"]},
        ],
    }
    st = Strategy()
    st.world.round_id = "flee_e"
    for x in range(0, 15):
        st.world.trodden.add((x, 5))
    cmds = {c["id"]: c for c in st.decide(arena)}
    # Раненая должна уйти влево по trodden от врага (x < 10), а не стоять в [10, 5]!
    assert "path" in cmds["wounded"] and cmds["wounded"]["path"][-1][0] < 10


def test_loaded_belt_mouse_with_four_coins_sheltered_in_escort():
    """Регрессия 4b0cbf (18519 t=844): мышь с поясом (ёмкость 7) и ≥4 монетами
    уходит в защищённый эскорт позади пустого здорового сапёра."""
    cells = [[x, 0] for x in range(0, 25)]
    walls = [[x, -1] for x in range(0, 25)] + [[x, 1] for x in range(0, 25)] + [[-1, 0]]
    arena = {
        "roundId": "belt4",
        "turnNo": 10,
        "size": [200, 200],
        "cells": cells,
        "walls": walls,
        "mice": [
            {"id": "rich", "position": [10, 0], "speed": 5, "hp": 100, "facing": "right",
             "pocket": {"coins": 5, "cheese": 2}, "equipment": {"belt": True}},
            {"id": "scout", "position": [14, 0], "speed": 5, "hp": 100, "facing": "right",
             "pocket": {"coins": 0, "cheese": 0}, "equipment": {}},
        ],
    }
    st = Strategy()
    st.world.round_id = "belt4"
    for x in range(0, 15):
        st.world.trodden.add((x, 0))
    st.decide(arena)
    assert st._sappers[0] == "scout"
    assert "rich" in st._sheltered_last


def test_dead_cavity_not_permanently_cached_across_temp_blocked():
    """Полость, временно отрезанная пометкой входа в спавн (w.blocked), не должна
    пожизненно кэшироваться в _dead_cavities после снятия блокировки."""
    # Узкий коридор y=5, за (10, 5) неизвестная клетка (11, 5), окружённая стенами сверху/снизу
    # и временным w.blocked справа в (12, 5).
    cells = [[x, 5] for x in range(0, 11)]
    walls = [[x, 4] for x in range(0, 13)] + [[x, 6] for x in range(0, 13)]
    arena = {
        "roundId": "temp_cav",
        "turnNo": 5,
        "cells": cells,
        "walls": walls,
        "mice": [{"id": "m1", "position": [5, 5], "speed": 5, "hp": 100, "facing": "right", "pocket": {}}],
    }
    st = Strategy()
    st.world.round_id = "temp_cav"
    st.world.blocked.add((12, 5))
    st.decide(arena)
    # Пока (12, 5) заблокирована, (11, 5) не должна навсегда попасть в _dead_cavities!
    assert (11, 5) not in st._dead_cavities


def test_world_parses_size_and_5x5_exit_zone():
    w = World()
    w.update({"roundId": "sz", "turnNo": 1, "size": [823, 823], "cells": [[50, 411]], "walls": [], "mice": []})
    assert w.guess_exit() == (411, 411)
    ez = w.exit_cells()
    assert len(ez) == 25 and (409, 409) in ez and (413, 413) in ez
    # Если живая мышь оказалась на клетке неподтверждённой зоны — эта клетка не эвакуирует, исключаем её.
    w.update({
        "roundId": "sz", "turnNo": 2, "size": [823, 823], "cells": [[409, 409]], "walls": [],
        "mice": [{"id": "m1", "position": [409, 409], "speed": 5, "hp": 100, "pocket": {}}],
    })
    assert (409, 409) not in w.exit_cells() and len(w.exit_cells()) == 24


def test_world_parses_explicit_exit_cells_from_api():
    w = World()
    zone = [[410, 410], [411, 410], [410, 411], [411, 411]]
    w.update({"roundId": "api_ez", "turnNo": 1, "size": [823, 823], "exitCells": zone, "cells": zone, "mice": []})
    assert w.exit_zone_confirmed
    assert w.exit_cells() == {(410, 410), (411, 410), (410, 411), (411, 411)}


def test_multiple_mice_evacuate_simultaneously_on_5x5_zone():
    """Три мыши с монетами у входа в центральную зону 5×5 должны в ОДИН ход закончить
    движение на трёх РАЗНЫХ клетках внутри 5×5 (без коллизии конечной клетки)."""
    cells = [[x, y] for x in range(405, 414) for y in range(409, 414)]
    arena = {
        "roundId": "evac5",
        "turnNo": 200,
        "size": [823, 823],
        "cells": cells,
        "walls": [],
        "mice": [
            {"id": "m1", "position": [406, 411], "speed": 5, "hp": 100, "facing": "right", "pocket": {"coins": 5}},
            {"id": "m2", "position": [406, 410], "speed": 5, "hp": 100, "facing": "right", "pocket": {"coins": 4}},
            {"id": "m3", "position": [406, 412], "speed": 5, "hp": 100, "facing": "right", "pocket": {"coins": 3}},
        ],
    }
    st = Strategy()
    cmds = st.decide(arena)
    zone = st.world.exit_cells()
    ends = [tuple(c["path"][-1]) for c in cmds if c.get("path")]
    assert len(ends) == 3 and len(set(ends)) == 3
    assert all(e in zone for e in ends)


def test_teleport_steps_zero_marks_prev_pos_as_trap():
    """При reason='teleport' и steps=0 телепорт сработал под мышью в фазе 1 ДО движения:
    запоминаем её прошлую позицию, а не клетку приземления из moves[].position."""
    st = Strategy()
    a1 = {
        "roundId": "tp0", "turnNo": 10, "cells": [[x, 5] for x in range(8, 16)], "walls": [],
        "mice": [{"id": "m1", "position": [10, 5], "speed": 5, "hp": 100, "pocket": {}}],
    }
    st.decide(a1)
    a2 = {
        "roundId": "tp0", "turnNo": 11, "cells": [[25, 25]], "walls": [],
        "moves": [{"mouseId": "m1", "action": "move", "requested": 5, "steps": 0,
                   "completed": False, "reason": "teleport", "alive": True, "position": [25, 25]}],
        "mice": [{"id": "m1", "position": [25, 25], "speed": 5, "hp": 100, "pocket": {}}],
    }
    st.decide(a2)
    assert (10, 5) in st.world.traps
    assert (25, 25) not in st.world.traps


def test_teleport_during_dash_marks_entrance_as_trap():
    """Если телепорт сработал во время атакующего рывка (dash), клетка входа запоминается."""
    st = Strategy()
    cells = [[x, 5] for x in range(0, 12)]
    a1 = {
        "roundId": "tp_dash", "turnNo": 10, "cells": cells, "walls": [],
        "mice": [{"id": "m1", "position": [2, 5], "facing": "right", "speed": 5, "hp": 100,
                  "dashCooldown": 0, "pocket": {}, "equipment": {}}],
        "enemy": [{"id": "e1", "position": [7, 5], "facing": "right", "hp": 50, "speed": 5,
                   "dashCooldown": 2, "pocket": {"coins": 2}, "equipment": {}, "seenBy": ["m1"]}],
    }
    cmds = st.decide(a1)
    assert cmds and cmds[0].get("target") == "e1"
    # Рывок был [[3,5],[4,5],[5,5],[6,5],[7,5]] -> серверу запрошено 4 шага до клетки удара (6,5).
    a2 = {
        "roundId": "tp_dash", "turnNo": 11, "cells": [[20, 20]], "walls": [],
        "moves": [{"mouseId": "m1", "action": "dash", "requested": 4, "steps": 2,
                   "completed": False, "reason": "teleport", "alive": True, "position": [20, 20]}],
        "mice": [{"id": "m1", "position": [20, 20], "facing": "right", "speed": 5, "hp": 100, "pocket": {}}],
    }
    st.decide(a2)
    assert (4, 5) in st.world.traps


def test_cap_prioritized_over_boots_at_equal_distance():
    """Кепка защищает и от люков, и от шаров — при равном расстоянии мышь выбирает кепку."""
    cells = [[x, 5] for x in range(0, 11)]
    arena = {
        "roundId": "cap1", "turnNo": 1, "cells": cells, "walls": [],
        "boots": [[1, 5]], "caps": [[9, 5]],
        "mice": [{"id": "m1", "position": [5, 5], "speed": 5, "hp": 100, "pocket": {}, "equipment": {}}],
    }
    cmd = Strategy().decide(arena)[0]
    assert cmd["path"][-1] == [9, 5]


def test_size_known_still_splits_pairs_before_exit_reached():
    """Знание size с 1-го хода НЕ должно отключать разведение двух колонн Бургардом (8–10 мышей),
    пока проход до самой центральной зоны 5×5 ещё не открыт."""
    cells = [[x, 20] for x in range(385, 438)]
    walls = [[x, 19] for x in range(385, 438)] + [[x, 21] for x in range(385, 438)]
    arena = {
        "roundId": "split_sz", "turnNo": 1, "size": [823, 823], "cells": cells, "walls": walls,
        "mice": [
            {"id": f"m{i}", "position": [408 + i, 20], "speed": 5, "hp": 100, "facing": "down", "pocket": {}}
            for i in range(8)
        ],
    }
    cmds = {c["id"]: c for c in Strategy().decide(arena)}
    dirs = [cmds[f"m{i}"]["path"][-1][0] - (408 + i) for i in range(8) if "path" in cmds[f"m{i}"]]
    assert any(d < 0 for d in dirs) and any(d > 0 for d in dirs)


def test_healthy_followers_follow_sapper_not_detour_frontier():
    """Регрессия 18520 (t=566..575): здоровый ведомый идёт строго в хвост сапёру, а не
    уходит в противоположную 30-клеточную trodden-петлю к другой границе."""
    # Горизонтальный коридор y=10 (x=0..25), тропа слева вверх (x=0, y=0..10) к другой границе.
    # Сапёр в (15, 10) идёт вправо; ведомый в (10, 10) должен идти ВПРАВО к сапёру, а не налево вверх!
    cells = [[x, 10] for x in range(0, 25)] + [[0, y] for y in range(0, 10)]
    walls = (
        [[x, 9] for x in range(1, 25)]
        + [[x, 11] for x in range(0, 25)]
        + [[-1, y] for y in range(0, 11)]
        + [[1, y] for y in range(0, 9)]
    )
    arena = {
        "roundId": "fol_sap",
        "turnNo": 10,
        "size": [400, 400],
        "cells": cells,
        "walls": walls,
        "mice": [
            {"id": "sap", "position": [15, 10], "speed": 5, "hp": 100, "facing": "right", "pocket": {}},
            {"id": "fol", "position": [10, 10], "speed": 5, "hp": 100, "facing": "right", "pocket": {}},
        ],
    }
    st = Strategy()
    st.world.round_id = "fol_sap"
    # Левая петля полностью trodden, а между fol и sap лежат 3 свежие клетки (11..13, 10).
    for y in range(0, 11):
        st.world.trodden.add((0, y))
    for x in range(0, 11):
        st.world.trodden.add((x, 10))
    st.world.trodden.add((15, 10))
    cmds = {c["id"]: c for c in st.decide(arena)}
    # Ведомый fol должен идти вправо (x > 10) к сапёру, а не уходить налево (x < 10)!
    assert cmds["fol"]["path"][-1][0] > 10


def test_ball_bounce_off_danger_triggers_temp_block():
    """Регрессия 18520 (t=504..507): если мышь дважды попадает на danger и отпрыгивает,
    эта клетка шара уходит в temp_block на BALL_REROUTE_TTL ходов."""
    cells = [[x, 5] for x in range(0, 20)] + [[10, y] for y in range(0, 10)]
    walls = [[x, 4] for x in range(0, 20) if x != 10] + [[x, 6] for x in range(0, 20) if x != 10]
    st = Strategy()
    for turn in (10, 12):
        arena = {
            "roundId": "bbounce",
            "turnNo": turn,
            "size": [400, 400],
            "cells": cells,
            "walls": walls,
            "traps": [{"position": [6, 5], "type": "ball", "facing": "right", "active": True}],
            "mice": [{"id": "m1", "position": [10, 5], "speed": 5, "hp": 100, "facing": "down", "pocket": {}}],
        }
        st.decide(arena)
    assert st.ball_block.get((10, 5), 0) > 12


def test_combat_accounts_for_enemy_cheese_and_retaliation_risk():
    """Пункт Гоши #5: не прыгаем в несмертельный размен с высоким ответным риском
    и учитываем возможный хил врага сыром (+50 HP в фазе 3 до удара)."""
    cells = [[x, 5] for x in range(0, 15)]
    # Враг e1 (50 HP, 1 сыр — может отлечиться до 100 в фазе 3!) стоит в окружении e2 (cd=0, смотрит влево).
    # Наша мышь m1 (75 HP, 0 монет) смотрит вправо (удар 50 по e1, но ответный риск от e2 — смертельный/высокий).
    arena = {
        "roundId": "ev_atk",
        "turnNo": 10,
        "cells": cells,
        "walls": [],
        "mice": [
            {"id": "m1", "position": [3, 5], "facing": "right", "speed": 5, "hp": 75,
             "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0}, "equipment": {}},
        ],
        "enemy": [
            {"id": "e1", "position": [7, 5], "facing": "right", "hp": 50, "speed": 5,
             "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 1},
             "equipment": {}, "seenBy": ["m1"]},
            {"id": "e2", "position": [10, 5], "facing": "left", "hp": 100, "speed": 5,
             "immunityTurns": 0, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0},
             "equipment": {}, "seenBy": ["m1"]},
        ],
    }
    cmd = Strategy().decide(arena)[0]
    assert "target" not in cmd


def test_ball_block_hard_excluded_prevents_two_turn_pingpong():
    """Регрессия 18521 (t=305..320): после блокировки прохода с шаром в ball_block,
    клетка жёстко исключается из allowed — мышь уходит в обход, а не прыгает обратно к шару."""
    # Коридор x=0..15, y=5; выход/центр справа (400, 5), но на (11, 5) стоит ball_block;
    # открытая граница слева на x=0 (обход!). Мышь в (7, 5) должна идти ВЛЕВО, а не возвращаться к (10, 5)!
    cells = [[x, 5] for x in range(0, 15)]
    walls = [[x, 4] for x in range(0, 15)] + [[x, 6] for x in range(0, 15)]
    arena = {
        "roundId": "noping",
        "turnNo": 20,
        "size": [800, 10],
        "cells": cells,
        "walls": walls,
        "mice": [{"id": "m1", "position": [7, 5], "speed": 5, "hp": 100, "facing": "left", "pocket": {}}],
    }
    st = Strategy()
    st.world.round_id = "noping"
    st._stats_round = "noping"
    st.ball_block[(11, 5)] = 35
    cmd = st.decide(arena)[0]
    assert cmd["path"][-1][0] < 7


def test_combat_death_without_moves_entry_is_not_counted_as_evacuation():
    """Регрессия бага 18518 (ход 24): мышь с 30 HP погибла в фазе 5 (удар врага) ДО фазы 7,
    поэтому её нет в moves[] — она должна считаться погибшей, а не эвакуированной."""
    st = Strategy()
    a1 = {
        "roundId": "cdeath", "turnNo": 23, "size": [823, 823], "cells": [[35, 411], [36, 365]],
        "mice": [
            {"id": "m1", "position": [35, 411], "speed": 5, "hp": 30, "pocket": {"coins": 1}},
            {"id": "m2", "position": [36, 365], "speed": 5, "hp": 100, "pocket": {"coins": 0}},
        ],
    }
    st.decide(a1)
    a2 = {
        "roundId": "cdeath", "turnNo": 24, "size": [823, 823], "cells": [], "mice": [],
        "moves": [{"mouseId": "m2", "action": "recall", "reason": "recalled", "alive": False, "position": [36, 365]}],
    }
    st.decide(a2)
    assert st.stats["evacuated"] == 0 and st.stats["dead"] == 1 and st.stats["coins_lost"] == 1
    assert st.world.exit is None


def test_infer_geometry_fills_1px_wall_gap_and_2nd_corridor_lane_in_interior():
    """Внутри лабиринта (r < R-25):
    - 1-пиксельная щель между стенами (# ? #) сразу становится стеной и перестаёт быть границей;
    - вторая полоса коридора за проходом напротив стены (# . ?) сразу становится проходом (но не trodden)."""
    w = World()
    w.update({
        "roundId": "geom1", "turnNo": 10, "size": [823, 823],
        "walls": [[201, 361], [203, 361], [200, 361]],
        "cells": [[200, 360], [201, 360], [202, 360], [203, 360]],
        "mice": [],
    })
    # Щель (202, 361) между (201, 361) и (203, 361) дорисовывается как стена!
    assert (202, 361) in w.walls
    # Вторая полоса коридора (y=359) напротив стен y=361 через проход y=360 дорисовывается как проход!
    assert (200, 359) in w.passable and (202, 359) in w.passable
    assert (200, 359) not in w.trodden  # дорисованный проход не считается проверенным от люков
    # Клетка (202, 360) больше НЕ граничит с неизвестностью снизу (202, 361) и сверху (202, 359)!
    assert (202, 360) not in w.frontier()


def test_infer_geometry_does_not_fill_on_outer_rim():
    """На внешнем круговом крае (r >= R-25) бывают 1-клеточные ступеньки и входы в спавн — не трогаем их."""
    w = World()
    w.update({
        "roundId": "geom_rim", "turnNo": 1, "size": [823, 823],
        "walls": [[20, 410], [20, 412]],
        "cells": [[21, 411]],
        "mice": [],
    })
    assert (20, 411) not in w.walls


def test_infer_geometry_global_enclosed_wall_and_passable():
    """Даже без size: клетка в окружении 4 стен -> стена, в окружении 4 проходов -> проход."""
    w = World()
    w.update({
        "roundId": "geom_glob", "turnNo": 1,
        "walls": [[10, 9], [10, 11], [9, 10], [11, 10]],
        "cells": [[20, 19], [20, 21], [19, 20], [21, 20]],
        "mice": [],
    })
    assert (10, 10) in w.walls
    assert (20, 20) in w.passable


def test_infer_geometry_server_overrides_inferred_cell():
    """Если сервер всё-таки прислал реальное значение клетки, оно всегда перезаписывает дорисованное."""
    w = World()
    w.update({
        "roundId": "geom_ov", "turnNo": 1, "size": [823, 823],
        "walls": [[201, 361], [203, 361]], "cells": [[202, 360]], "mice": [],
    })
    assert (202, 361) in w.walls
    w.update({"roundId": "geom_ov", "turnNo": 2, "size": [823, 823], "cells": [[202, 361]], "walls": [], "mice": []})
    assert (202, 361) in w.passable and (202, 361) not in w.walls


def test_base_speed_8_and_dash_range_11_without_cheese():
    """Обновление баланса: базовая скорость 8, базовый рывок 11 (без сыра/сапог)."""
    from bot.combat import plan_attacks
    from bot.world import Mouse

    assert Mouse.parse({"id": "m1", "position": [0, 0]}).speed == 8
    w = World()
    w.update({
        "roundId": "dash11",
        "turnNo": 10,
        "cells": [[x, 0] for x in range(0, 14)],
        "walls": [],
        "mice": [{"id": "m1", "position": [0, 0], "facing": "right", "hp": 100,
                  "dashCooldown": 0, "immunityTurns": 0, "pocket": {"coins": 0, "cheese": 0}, "equipment": {}}],
        "enemy": [{"id": "e1", "position": [12, 0], "facing": "right", "hp": 50,
                   "dashCooldown": 2, "immunityTurns": 0, "pocket": {"coins": 2, "cheese": 0},
                   "equipment": {}, "seenBy": ["m1"]}],
    })
    cmds = plan_attacks(w, w.mice, set())
    assert "m1" in cmds
    assert cmds["m1"]["target"] == "e1"
    assert "boost" not in cmds["m1"]
    assert len(cmds["m1"]["path"]) == 12  # 11 шагов до stop=(11,0) + клетка цели (12,0)


def test_ball_corridor_marked_trodden_and_visible_ball_exact_6_steps():
    """Уточнение по шару: весь коридор пути шара — trodden (там нет люков/телепортов),
    а для видимого шара зона опасности ровно 6 клеток без боковых соседей и лишнего +2."""
    w = World()
    w.update({
        "roundId": "ball_rule",
        "turnNo": 5,
        "cells": [[x, 5] for x in range(1, 15)] + [[5, 4], [5, 6]],
        "walls": [[0, 5], [15, 5]],
        "traps": [{"position": [5, 5], "type": "ball", "facing": "right", "active": True}],
        "mice": [],
    })
    # Весь коридор x=1..14 до стен — без скрытых ловушек (trodden).
    assert (1, 5) in w.trodden and (14, 5) in w.trodden
    d = w.ball_danger(horizon=1)
    assert (11, 5) in d       # ровно 6 клеток вперёд (5 + 6)
    assert (12, 5) not in d   # без ложного +2 запаса для видимого шара
    assert (5, 4) not in d and (5, 6) not in d  # без боковых соседей поперёк коридора


def test_step_occ_prevents_same_step_chokepoint_collision():
    """Две мыши, входящие в 1-клеточное горлышко, не должны занимать одну клетку на одном шаге."""
    cells = [[10, 4], [10, 6]] + [[x, 5] for x in range(10, 22)]
    walls = [[9, 4], [11, 4], [9, 6], [11, 6], [9, 5]] + [[x, 4] for x in range(12, 22)] + [[x, 6] for x in range(12, 22)]
    arena = {
        "roundId": "choke",
        "turnNo": 5,
        "size": [200, 200],
        "cells": cells,
        "walls": walls,
        "mice": [
            {"id": "a", "position": [10, 4], "speed": 8, "hp": 100, "facing": "down", "pocket": {}},
            {"id": "b", "position": [10, 6], "speed": 8, "hp": 100, "facing": "up", "pocket": {}},
        ],
    }
    cmds = Strategy().decide(arena)
    step_cells: set[tuple[int, tuple[int, int]]] = set()
    for c in cmds:
        for idx, pt in enumerate(c.get("path") or []):
            key = (idx, (pt[0], pt[1]))
            assert key not in step_cells
            step_cells.add(key)


def test_seven_mice_split_into_two_pelotons():
    """Обновление отряда до 7 мышей: baseline автоматически делит отряд на 2 колонны (4+3)."""
    cells = [[x, y] for x in range(10, 35) for y in range(10, 15)]
    arena = {
        "roundId": "sq7",
        "turnNo": 2,
        "size": [400, 400],
        "cells": cells,
        "walls": [],
        "mice": [
            {"id": f"m{i}", "position": [12 + i, 12], "speed": 8, "hp": 100, "facing": "right", "pocket": {}}
            for i in range(7)
        ],
    }
    st = Strategy("baseline")
    st.decide(arena)
    assert len(st._sappers) == 2


def test_immune_mouse_ignores_enemy_danger_zone():
    """Мышь с иммунитетом спавна (8 ходов) не обходит enemy_zone и спокойно забирает монету."""
    cells = [[x, 5] for x in range(0, 16)]
    walls = [[x, 4] for x in range(0, 16)] + [[x, 6] for x in range(0, 16)]
    arena = {
        "roundId": "imm8",
        "turnNo": 3,
        "size": [400, 400],
        "cells": cells,
        "walls": walls,
        "coins": [[10, 5, 1]],
        "mice": [
            {"id": "m1", "position": [5, 5], "speed": 8, "hp": 100, "facing": "right",
             "immunityTurns": 8, "dashCooldown": 0, "pocket": {"coins": 0, "cheese": 0}, "equipment": {}},
        ],
        "enemy": [
            {"id": "e1", "position": [12, 5], "speed": 8, "hp": 100, "facing": "left",
             "immunityTurns": 0, "dashCooldown": 0, "pocket": {}, "equipment": {}, "seenBy": ["m1"]},
        ],
    }
    cmd = Strategy().decide(arena)[0]
    assert cmd["path"][-1] == [10, 5]
