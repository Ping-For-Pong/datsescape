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
