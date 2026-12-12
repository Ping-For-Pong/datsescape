import json
import random
from pathlib import Path

from bot.pathfinding import is_valid_path
from ml.evolution import EvolutionManager
from ml.genome import GENE_SPECS, MLP_IN, MLP_WEIGHT_COUNT, Genome, TinyMLP
from ml.policy import ExpeditionResult, MLStrategy, compute_fitness


def test_genome_baseline_mutate_crossover_and_roundtrip():
    rng = random.Random(42)
    g0 = Genome.baseline("g000")
    assert len(g0.genes) == len(GENE_SPECS)
    assert len(g0.mlp_weights) == MLP_WEIGHT_COUNT

    g1 = g0.mutate("g001", generation=1, sigma=0.2, rng=rng)
    g2 = g0.crossover(g1, "g002", generation=2, sigma=0.15, rng=rng)
    for name, lo, hi, _ in GENE_SPECS:
        assert lo <= g1.genes[name] <= hi
        assert lo <= g2.genes[name] <= hi
    assert g1.risk_cost() < g1.genes["inward_k"] * 0.707

    restored = Genome.from_dict(g2.to_dict())
    assert restored.id == "g002"
    assert restored.genes == g2.genes
    assert restored.mlp_weights == g2.mlp_weights


def test_tiny_mlp_forward_is_bounded():
    mlp = TinyMLP([0.5] * MLP_WEIGHT_COUNT)
    out = mlp.forward([0.5] * MLP_IN)
    assert -2.0 <= out <= 2.0


def test_ml_strategy_produces_valid_commands_and_completes_expedition():
    st = MLStrategy(Genome.baseline("g000"))
    cells = [[x, 5] for x in range(0, 20)]
    for t in range(1, 5):
        arena = {
            "roundId": "ml_r1", "turnNo": t, "size": [400, 400], "cells": cells, "walls": [],
            "mice": [{"id": "m1", "position": [2 + t, 5], "facing": "right", "speed": 5, "hp": 100,
                      "pocket": {"coins": 2, "cheese": 0}, "equipment": {}}],
        }
        cmds = st.decide(arena)
        assert cmds and is_valid_path((2 + t, 5), [tuple(p) for p in cmds[0]["path"]], 5)
    # Эвакуация на 5-м ходу -> поход завершён и возвращается ExpeditionResult с реальными очками!
    end_arena = {
        "roundId": "ml_r1", "turnNo": 5, "size": [400, 400], "cells": cells, "walls": [],
        "mice": [],
        "moves": [{"mouseId": "m1", "alive": True, "position": [200, 200]}],
    }
    st.decide(end_arena)
    res = st.pop_completed_expedition()
    assert res is not None
    assert res.evacuated == 1 and res.coins_evacuated == 2
    assert res.real_points == 31.0  # 15*2 + 1
    assert res.fitness > 30.0


def test_evolution_manager_saves_loads_and_adapts_sigma(tmp_path: Path):
    evo = EvolutionManager(tmp_path, seed=7)
    g = evo.pick_next_genome()
    assert g.id == "g000"
    r0 = ExpeditionResult(
        genome_id=g.id, round_id="r", expedition_no=1, start_turn=1, end_turn=50, turns=50,
        kills=2, hits=5, evacuated=0, coins_evacuated=0, coins_looted=1, deaths=5, recalls=0,
        heals=0, inward_progress=40.0, real_points=2.0, fitness=compute_fitness(2, 5, 0, 0, 1, 5, 0, 40.0)[1],
    )
    evo.report_result(r0)

    # Симулируем 8 поколений, где мутанты стабильно лучше родителя -> sigma должна вырасти.
    init_sigma = evo.sigma
    for i in range(1, 9):
        nxt = evo.pick_next_genome()
        fit = 20.0 + i * 5.0
        res = ExpeditionResult(
            genome_id=nxt.id, round_id="r", expedition_no=i + 1, start_turn=1, end_turn=60, turns=60,
            kills=4 + i, hits=10, evacuated=1, coins_evacuated=2, coins_looted=2, deaths=2, recalls=0,
            heals=1, inward_progress=100.0, real_points=35.0, fitness=fit,
        )
        evo.report_result(res)

    assert evo.sigma > init_sigma
    assert evo.best_path.exists() and evo.history_path.exists()

    # Перезагрузка с диска полностью восстанавливает состояние и лучшего чемпиона.
    evo2 = EvolutionManager(tmp_path, seed=7)
    assert evo2.generation == evo.generation
    assert evo2.best_genome().id == evo.best_genome().id
    assert "ML Evolution Status" in evo2.format_status()


def test_ml_strategy_runs_on_real_arena_fixture():
    real = json.loads((Path(__file__).parent / "fixtures" / "arena_real.json").read_text(encoding="utf-8"))
    st = MLStrategy(Genome.baseline("g000"))
    cmds = st.decide(real)
    assert len(cmds) > 0


def test_compute_fitness_uses_deaths_recalls_tempo_and_kd():
    # Быстрый поход с большим числом убийств ценится выше медленного.
    _, fast_fit = compute_fitness(10, 20, 0, 0, 0, 3, 2, 50.0, traps=4, turns=119, coin_depth=0.0)
    _, slow_fit = compute_fitness(6, 18, 0, 0, 6, 5, 0, 280.0, traps=10, turns=246, coin_depth=2.0)
    assert fast_fit > slow_fit

    # Штраф сервера зависит от числа погибших и отозванных, но не от ловушек.
    clean_points, clean_fit = compute_fitness(200, 30, 0, 0, 0, 0, 0, 80.0, traps=0, turns=100)
    lost_points, lost_fit = compute_fitness(200, 30, 0, 0, 0, 2, 1, 80.0, traps=0, turns=100)
    trap_points, trap_fit = compute_fitness(200, 30, 0, 0, 0, 0, 0, 80.0, traps=20, turns=100)
    assert lost_points < clean_points
    assert lost_fit < clean_fit
    assert (trap_points, trap_fit) == (clean_points, clean_fit)

    # При одинаковых остальных показателях лучший K/D получает больший fitness.
    _, high_kd_fit = compute_fitness(10, 5, 0, 0, 0, 2, 0, 0.0, turns=100)
    _, low_kd_fit = compute_fitness(10, 5, 0, 0, 0, 8, 0, 0.0, turns=100)
    assert high_kd_fit > low_kd_fit


def test_ml_ring_patrol_seeds_stay_in_the_outer_ring_when_no_frontiers_remain():
    from bot.world import Mouse

    st = MLStrategy(Genome.baseline("g000"))
    st.world.map_size = (100, 100)
    st.world.mice = [Mouse(
        id=f"m{i}", pos=(85, 50 + i), facing="left", speed=5, hp=100,
        coins=0, cheese=0, equipment={}, raw={},
    ) for i in range(7)]
    allowed = {
        (x, y)
        for x in range(100)
        for y in range(100)
        if ((x - 50) ** 2 + (y - 50) ** 2) ** 0.5 >= 26
    }

    seeds = st._make_seeds((50, 50), allowed, [], set())

    assert seeds
    assert len(seeds) <= 15
    assert all(cell in allowed for _, cell in seeds)
    assert all(((cell[0] - 50) ** 2 + (cell[1] - 50) ** 2) ** 0.5 >= 26 for _, cell in seeds)


def test_genome_from_dict_backwards_compatible_with_old_checkpoints():
    old_payload = {
        "id": "g004",
        "generation": 6,
        "parent_id": "g003",
        "genes": {"inward_k": 2.9, "fresh_cost": 1.3},  # без follower_caution и courier_coins
        "mlp_weights": [0.0] * MLP_WEIGHT_COUNT,
        "evals": 2,
        "fitness_sum": 40.0,
        "best_fitness": 24.4,
        "total_kills": 12,
        "total_evac": 0,
        "total_coins": 0,
        "total_deaths": 8,
    }
    g = Genome.from_dict(old_payload)
    assert g.genes["follower_caution"] == 0.85
    assert g.genes["courier_coins"] == 3.0
    assert g.total_traps == 0
    assert g.follower_fresh_cost() > g.genes["fresh_cost"]
    assert g.follower_fresh_cost() <= g.risk_cost() + 1e-9


def test_courier_mode_skips_chase_and_sprints_inward():
    g = Genome.baseline("g000")
    g.genes["courier_coins"] = 3.0
    st = MLStrategy(g)
    # Горизонтальный коридор x=10..30, y=200; центр в (200, 200) -> справа!
    # Враг стоит СЗАДИ в (12, 200), курьер с 4 монетами стоит в (20, 200).
    cells = [[x, 200] for x in range(10, 31)]
    arena = {
        "roundId": "ml_courier", "turnNo": 1, "size": [400, 400], "cells": cells, "walls": [],
        "mice": [{
            "id": "m1", "position": [20, 200], "facing": "right", "speed": 5, "hp": 100,
            "pocket": {"coins": 4, "cheese": 0}, "equipment": {},
        }],
        "enemies": [{
            "id": "e1", "position": [12, 200], "facing": "right", "hp": 100, "immunityTurns": 0,
        }],
    }
    cmds = st.decide(arena)
    assert cmds and cmds[0].get("path")
    # Курьер должен бежать ВПРАВО к центру (x > 20), а не назад в погоню за врагом (x < 20)!
    assert cmds[0]["path"][-1][0] > 20


def test_ml_retaliation_risk_accounts_for_immunity_armor_and_killed_target():
    from bot.world import Mouse, World
    from ml.policy import _retaliation_risk

    world = World()
    world.enemies = [{
        "id": "e1", "position": [5, 5], "facing": "right", "dashCooldown": 0,
        "equipment": {}, "pocket": {"cheese": 0},
    }]
    mouse = Mouse(
        id="m1", pos=(4, 5), facing="right", speed=5, hp=40, coins=0, cheese=0,
        equipment={}, raw={},
    )

    assert _retaliation_risk(world, mouse, (6, 5), "other", target_dies=False) == 50
    assert _retaliation_risk(world, mouse, (6, 5), "e1", target_dies=True) == 0
    mouse.equipment["armor"] = True
    assert _retaliation_risk(world, mouse, (6, 5), "other", target_dies=False) == 0
    mouse.equipment.clear()
    mouse.raw["immunityTurns"] = 2
    assert _retaliation_risk(world, mouse, (6, 5), "other", target_dies=False) == 0


def test_ml_attack_plan_skips_a_kill_with_lethal_counterattack():
    from bot.world import Mouse

    st = MLStrategy(Genome.baseline("g000"))
    mouse = Mouse(
        id="m1", pos=(0, 0), facing="right", speed=5, hp=20, coins=0, cheese=0,
        equipment={}, raw={},
    )
    target = {
        "id": "target", "position": [6, 0], "facing": "left", "hp": 20,
        "dashCooldown": 0, "immunityTurns": 0, "seenBy": ["m1"],
    }
    threat = {
        "id": "threat", "position": [5, 1], "facing": "up", "hp": 100,
        "dashCooldown": 0, "immunityTurns": 0, "seenBy": ["m1"],
    }
    st.world.passable = {(x, 0) for x in range(7)}
    st.world.mice = [mouse]
    st.world.enemies = [target, threat]

    assert st._plan_attacks_ml(set()) == {}

    st.world.enemies = [target]
    assert "m1" in st._plan_attacks_ml(set())


def test_ml_strategy_counts_traps_in_expedition_result():
    st = MLStrategy(Genome.baseline("g000"))
    cells = [[x, 5] for x in range(0, 20)]
    for t in range(1, 5):
        moves = (
            [{"mouseId": "m1", "action": "move", "requested": 5, "steps": 2, "reason": "trap", "position": [4, 5], "alive": True}]
            if t == 3
            else []
        )
        arena = {
            "roundId": "ml_traps", "turnNo": t, "size": [400, 400], "cells": cells, "walls": [],
            "mice": [{"id": "m1", "position": [2 + t, 5], "facing": "right", "speed": 5, "hp": 100 if t < 3 else 50,
                      "pocket": {"coins": 0, "cheese": 0}, "equipment": {}}],
            "moves": moves,
        }
        st.decide(arena)
    st.decide({
        "roundId": "ml_traps", "turnNo": 5, "size": [400, 400], "cells": cells, "walls": [],
        "mice": [],
        "moves": [{
            "mouseId": "m1", "action": "move", "requested": 5, "steps": 1,
            "reason": "trap", "position": [7, 5], "alive": False,
        }],
    })
    res = st.pop_completed_expedition()
    assert res is not None
    assert res.traps == 2
    assert st.stats["traps"] == 2


def test_plan_chase_ignores_long_immunity_and_splits_7_mice_across_targets():
    from bot.combat import plan_chase
    from bot.world import Mouse, World

    w = World()
    w.passable = {(x, y) for x in range(10, 30) for y in range(10, 30)}
    m = Mouse(id="m1", pos=(20, 20), facing="right", speed=5, hp=100, coins=0, cheese=0, equipment={}, raw={})

    # Враг с 7 ходами иммунитета (свежий респаун) и без монет — не гоняемся впустую!
    cmd_imm = plan_chase(w, m, [((24, 20), "left", 100.0, 0, 7)], set(), set(), set(), set(), set())
    assert cmd_imm is None

    # 7 мышей: если на цели e1 уже занято 3 фланга, 4-я+ мышь переключается на цель e2!
    e1, e2 = (23, 20), (16, 20)
    claimed = {(e1, 0), (e1, 1), (e1, 2)}
    prey = [(e1, "left", 100.0, 0, 0), (e2, "right", 100.0, 0, 0)]
    cmd_split = plan_chase(w, m, prey, set(), set(), set(), set(), claimed)
    assert cmd_split is not None
    assert cmd_split["path"][-1][0] < 20  # пошла влево к e2, а не толпится 4-й у e1!


def test_defense_blocks_nonlethal_50hp_backstab_and_always_saves_lethal():
    from bot.combat import defense_command
    from bot.world import Mouse, World

    w = World()
    w.passable = {(x, 5) for x in range(0, 15)}
    w.enemies = [{
        "id": "e1", "position": [3, 5], "facing": "right", "hp": 100,
        "dashCooldown": 0, "immunityTurns": 0, "pocket": {}, "equipment": {},
    }]
    # Здоровая мышь (100 HP) поворачивается против бэкстаба 50 -> 20 HP!
    m100 = Mouse(id="m1", pos=(10, 5), facing="right", speed=8, hp=100, coins=0, cheese=0, equipment={}, raw={"dashCooldown": 2})
    assert defense_command(w, m100, turned_last_turn=False) == {"id": "m1", "facing": "left"}

    # Раненая 50 HP: поворот буквально спасает жизнь (50 -> 20 < 50) -> поворачивается даже при turned_last_turn=True!
    m50 = Mouse(id="m2", pos=(10, 5), facing="right", speed=8, hp=50, coins=0, cheese=0, equipment={}, raw={"dashCooldown": 2})
    assert defense_command(w, m50, turned_last_turn=True) == {"id": "m2", "facing": "left"}


def test_attack_strips_immunity_and_never_breaks_immunity_for_harass():
    from bot.world import Mouse
    from ml.policy import _retaliation_risk

    st = MLStrategy(Genome.baseline("g000"))
    m_imm = Mouse(
        id="m1", pos=(2, 5), facing="right", speed=8, hp=100, coins=0, cheese=0,
        equipment={}, raw={"immunityTurns": 6, "dashCooldown": 0},
    )
    e1 = {
        "id": "e1", "position": [6, 5], "facing": "right", "hp": 100,
        "dashCooldown": 0, "immunityTurns": 0, "pocket": {}, "equipment": {}, "seenBy": ["m1"],
    }
    st.world.passable = {(x, 5) for x in range(0, 12)}
    st.world.mice = [m_imm]
    st.world.enemies = [e1]
    # После атаки иммунитет спадает -> after_attack=True возвращает реальный риск (не 0)!
    assert _retaliation_risk(st.world, m_imm, (7, 5), "other", target_dies=False, after_attack=True, max_cd=0) == 50
    # Нелетальный харасс по 100-HP врагу НЕ срывает наш 6-ходовый иммунитет спавна!
    assert st._plan_attacks_ml(set()) == {}


def test_attack_accounts_for_enemy_phase3_cheese_heal():
    from bot.world import Mouse

    st = MLStrategy(Genome.baseline("g000"))
    m = Mouse(id="m1", pos=(2, 5), facing="right", speed=8, hp=50, coins=0, cheese=0, equipment={}, raw={"dashCooldown": 0})
    # Враг с 50 HP + сыр отлечится до 100 HP в фазе 3 ДО нашего удара -> не считаем его 1-мышиным киллом!
    e_cheese = {
        "id": "e1", "position": [6, 5], "facing": "right", "hp": 50,
        "dashCooldown": 0, "immunityTurns": 0, "pocket": {"cheese": 1}, "equipment": {}, "seenBy": ["m1"],
    }
    threat = {
        "id": "e2", "position": [0, 5], "facing": "right", "hp": 100,
        "dashCooldown": 0, "immunityTurns": 0, "pocket": {}, "equipment": {}, "seenBy": [],
    }
    st.world.passable = {(x, 5) for x in range(0, 12)}
    st.world.mice = [m]
    st.world.enemies = [e_cheese, threat]
    # С сыром e1 отлечится до 100 HP (не умирает), а threat бьёт на 50 >= 50 HP -> не идём в суицид!
    assert st._plan_attacks_ml(set()) == {}
    # Если threat нет (безопасный килл), e1 без сыра гарантированно умирает от 50 урона -> убиваем!
    st.world.enemies = [e_cheese]
    e_cheese["pocket"]["cheese"] = 0
    assert st._plan_attacks_ml(set()).get("m1", {}).get("target") == "e1"


def test_reloading_mouse_kites_away_from_ready_enemy():
    st = MLStrategy(Genome.baseline("g000"))
    cells = [[x, 5] for x in range(0, 26)]
    walls = [[x, 4] for x in range(0, 26)] + [[x, 6] for x in range(0, 26)]
    arena = {
        "roundId": "kite1", "turnNo": 20, "size": [400, 400], "cells": cells, "walls": walls,
        "mice": [{
            "id": "m1", "position": [12, 5], "facing": "right", "speed": 8, "hp": 60,
            "immunityTurns": 0, "dashCooldown": 3, "pocket": {"coins": 0, "cheese": 0}, "equipment": {},
        }],
        "enemy": [{
            "id": "e1", "position": [18, 5], "facing": "left", "speed": 8, "hp": 100,
            "immunityTurns": 0, "dashCooldown": 0, "pocket": {}, "equipment": {}, "seenBy": ["m1"],
        }],
    }
    cmds = st.decide(arena)
    assert cmds and "path" in cmds[0]
    # Перезаряжающаяся мышь (cd=3, 60 HP) кайтит ВЛЕВО (x < 12) из-под 11-клеточного рывка врага!
    assert cmds[0]["path"][-1][0] < 12


def test_ml_step_occ_prevents_same_step_chokepoint_collision():
    st = MLStrategy(Genome.baseline("g000"))
    cells = [[10, 4], [10, 6]] + [[x, 5] for x in range(10, 22)]
    walls = [[9, 4], [11, 4], [9, 6], [11, 6], [9, 5]] + [[x, 4] for x in range(12, 22)] + [[x, 6] for x in range(12, 22)]
    arena = {
        "roundId": "ml_choke", "turnNo": 5, "size": [200, 200], "cells": cells, "walls": walls,
        "mice": [
            {"id": "a", "position": [10, 4], "speed": 8, "hp": 100, "facing": "down", "pocket": {}},
            {"id": "b", "position": [10, 6], "speed": 8, "hp": 100, "facing": "up", "pocket": {}},
        ],
    }
    cmds = st.decide(arena)
    step_cells: set[tuple[int, tuple[int, int]]] = set()
    for c in cmds:
        for idx, pt in enumerate(c.get("path") or []):
            key = (idx, (pt[0], pt[1]))
            assert key not in step_cells
            step_cells.add(key)
