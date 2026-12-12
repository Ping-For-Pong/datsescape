"""Геном стратегии: 20 тактических генов + компактная нейросеть TinyMLP (10 -> 8 -> 1).

Вся модель работает на чистом Python + math (<0.05 мс на оценку действия), без тяжёлых
зависимостей, легко сохраняется в JSON и адаптируется за десятки поколений на живом API.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

# (имя_гена, min, max, стартовое_значение_базовой_волчьей_стаи)
GENE_SPECS: list[tuple[str, float, float, float]] = [
    # --- Навигация и стая ---
    ("inward_k", 1.8, 5.5, 3.2),
    ("fresh_cost", 1.0, 2.2, 1.4),
    ("risk_cost_ratio", 0.35, 0.66, 0.62),  # risk_cost = inward_k * risk_cost_ratio (всегда < 0.707*inward_k!)
    ("follower_caution", 0.0, 1.0, 0.85),  # насколько ведомые держатся проверенной колеи trodden (0=разведка, 1=гуськом)
    ("branch_loyalty", 0.0, 55.0, 28.0),
    ("ball_soft_cost", 6.0, 40.0, 18.0),
    ("pack_cohesion", 0.0, 2.5, 0.4),  # притяжение к центру масс отряда
    # --- Бой и охота ---
    ("chase_radius", 8.0, 28.0, 24.0),
    ("chase_weight", 0.2, 2.5, 1.2),
    ("low_combat_hp", 15.0, 65.0, 45.0),
    ("outnumbered_margin", 0.0, 5.0, 2.0),
    ("harass_min_dmg", 20.0, 50.0, 20.0),  # 20=лоб, 30=бок, 50=спина
    ("boost_for_kill", 0.0, 1.0, 0.8),  # >0.5: тратим сыр на boost ради любого убийства
    ("enemy_mem_ttl", 2.0, 14.0, 8.0),
    # --- Лечение, добыча, эвакуация, отзыв ---
    ("heal_below", 35.0, 80.0, 60.0),
    ("cheese_value", 6.0, 36.0, 16.0),
    ("coin_value", 6.0, 36.0, 15.0),
    ("bag_value", 8.0, 40.0, 22.0),
    ("loot_radius", 6.0, 24.0, 16.0),
    ("evac_coins_min", 1.0, 6.0, 1.0),
    ("courier_coins", 2.0, 6.0, 3.0),  # с какого числа монет мышь переходит в спринт-курьера к центру
    ("recall_aggression", 0.0, 1.0, 0.5),
]

GENE_MAP: dict[str, tuple[float, float, float]] = {name: (lo, hi, base) for name, lo, hi, base in GENE_SPECS}

MLP_IN = 10
MLP_HID = 8
# Веса: W1 (10*8=80) + b1 (8) + W2 (8*1=8) + b2 (1) = 97 параметров
MLP_WEIGHT_COUNT = MLP_IN * MLP_HID + MLP_HID + MLP_HID + 1


class TinyMLP:
    """Быстрая двухслойная нейросеть (10 -> 8 tanh -> 1) для оценки действий мыши."""

    def __init__(self, weights: list[float]) -> None:
        if len(weights) != MLP_WEIGHT_COUNT:
            raise ValueError(f"Expected {MLP_WEIGHT_COUNT} weights, got {len(weights)}")
        self.w = weights

    def forward(self, x: list[float]) -> float:
        w = self.w
        # Слой 1: 10 -> 8 с активацией tanh
        idx = 0
        b1_off = MLP_IN * MLP_HID
        w2_off = b1_off + MLP_HID
        b2_off = w2_off + MLP_HID
        out = w[b2_off]
        for h in range(MLP_HID):
            s = w[b1_off + h]
            for i in range(MLP_IN):
                s += x[i] * w[idx]
                idx += 1
            out += math.tanh(s) * w[w2_off + h]
        return math.tanh(out) * 2.0  # ограниченный остаточный вклад в [-2, +2]


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


@dataclass
class Genome:
    id: str
    generation: int = 0
    parent_id: str | None = None
    genes: dict[str, float] = field(default_factory=dict)
    mlp_weights: list[float] = field(default_factory=list)
    evals: int = 0
    fitness_sum: float = 0.0
    best_fitness: float = -1e9
    total_kills: int = 0
    total_evac: int = 0
    total_coins: int = 0
    total_deaths: int = 0
    total_traps: int = 0

    @classmethod
    def baseline(cls, gid: str = "g000") -> Genome:
        genes = {name: base for name, _, _, base in GENE_SPECS}
        # Стартовые веса MLP около 0 — в 0-м поколении не ломают проверенную базовую тактику,
        # но сразу имеют ненулевой градиент для эволюции.
        mlp = [0.0] * MLP_WEIGHT_COUNT
        return cls(id=gid, generation=0, parent_id=None, genes=genes, mlp_weights=mlp)

    @property
    def mean_fitness(self) -> float:
        return self.fitness_sum / self.evals if self.evals > 0 else -1e9

    def risk_cost(self) -> float:
        return self.genes["inward_k"] * self.genes["risk_cost_ratio"]

    def follower_fresh_cost(self) -> float:
        fc = self.genes["fresh_cost"]
        rc = self.risk_cost()
        if rc <= fc:
            return fc
        return fc + (rc - fc) * self.genes.get("follower_caution", 0.85)

    def mlp(self) -> TinyMLP:
        return TinyMLP(self.mlp_weights)

    def record_eval(
        self, fitness: float, kills: int, evac: int, coins: int, deaths: int, traps: int = 0
    ) -> None:
        self.evals += 1
        self.fitness_sum += fitness
        if fitness > self.best_fitness:
            self.best_fitness = fitness
        self.total_kills += kills
        self.total_evac += evac
        self.total_coins += coins
        self.total_deaths += deaths
        self.total_traps += traps

    def mutate(self, new_id: str, generation: int, sigma: float, rng: random.Random) -> Genome:
        """Гауссова мутация тактических генов (в нормированной шкале) и весов TinyMLP."""
        new_genes: dict[str, float] = {}
        for name, lo, hi, base in GENE_SPECS:
            cur = self.genes.get(name, base)
            # С вероятностью 65% мутируем ген (разреженные мутации лучше сходятся в ES)
            if rng.random() < 0.65:
                step = rng.gauss(0.0, sigma) * (hi - lo)
                cur = clamp(cur + step, lo, hi)
            new_genes[name] = round(cur, 4)

        new_mlp: list[float] = []
        for w in self.mlp_weights:
            if rng.random() < 0.45:
                w = clamp(w + rng.gauss(0.0, sigma * 0.8), -2.5, 2.5)
            new_mlp.append(round(w, 4))

        return Genome(
            id=new_id,
            generation=generation,
            parent_id=self.id,
            genes=new_genes,
            mlp_weights=new_mlp,
        )

    def crossover(self, other: Genome, new_id: str, generation: int, sigma: float, rng: random.Random) -> Genome:
        """Скрещивание двух элитных геномов (BLX-alpha / усреднение) + лёгкая мутация."""
        child_genes: dict[str, float] = {}
        for name, lo, hi, base in GENE_SPECS:
            a = self.genes.get(name, base)
            b = other.genes.get(name, base)
            alpha = rng.uniform(0.2, 0.8)
            val = a * alpha + b * (1.0 - alpha)
            if rng.random() < 0.5:
                val += rng.gauss(0.0, sigma * 0.6) * (hi - lo)
            child_genes[name] = round(clamp(val, lo, hi), 4)

        child_mlp: list[float] = []
        for wa, wb in zip(self.mlp_weights, other.mlp_weights, strict=False):
            w = wa if rng.random() < 0.5 else wb
            if rng.random() < 0.35:
                w = clamp(w + rng.gauss(0.0, sigma * 0.5), -2.5, 2.5)
            child_mlp.append(round(w, 4))

        return Genome(
            id=new_id,
            generation=generation,
            parent_id=f"{self.id}+{other.id}",
            genes=child_genes,
            mlp_weights=child_mlp,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "generation": self.generation,
            "parent_id": self.parent_id,
            "genes": dict(self.genes),
            "mlp_weights": list(self.mlp_weights),
            "evals": self.evals,
            "fitness_sum": round(self.fitness_sum, 4),
            "best_fitness": round(self.best_fitness, 4) if self.evals > 0 else None,
            "total_kills": self.total_kills,
            "total_evac": self.total_evac,
            "total_coins": self.total_coins,
            "total_deaths": self.total_deaths,
            "total_traps": self.total_traps,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Genome:
        genes = {name: float((d.get("genes") or {}).get(name, base)) for name, _, _, base in GENE_SPECS}
        raw_mlp = list(d.get("mlp_weights") or [])
        if len(raw_mlp) != MLP_WEIGHT_COUNT:
            raw_mlp = (raw_mlp + [0.0] * MLP_WEIGHT_COUNT)[:MLP_WEIGHT_COUNT]
        evals = int(d.get("evals", 0))
        bf = d.get("best_fitness")
        return cls(
            id=str(d.get("id", "g000")),
            generation=int(d.get("generation", 0)),
            parent_id=d.get("parent_id"),
            genes=genes,
            mlp_weights=[float(v) for v in raw_mlp],
            evals=evals,
            fitness_sum=float(d.get("fitness_sum", 0.0)),
            best_fitness=float(bf) if bf is not None else -1e9,
            total_kills=int(d.get("total_kills", 0)),
            total_evac=int(d.get("total_evac", 0)),
            total_coins=int(d.get("total_coins", 0)),
            total_deaths=int(d.get("total_deaths", 0)),
            total_traps=int(d.get("total_traps", 0)),
        )
