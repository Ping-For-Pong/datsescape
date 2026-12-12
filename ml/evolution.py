"""Эволюционный менеджер ((μ+λ)-ES + элитизм + кроссовер + адаптивная sigma по правилу 1/5).

Устойчив к шуму живых карт за счёт усреднения fitness по нескольким походам у элиты
и атомарного сохранения чекпоинтов в ml/state.json, ml/best_genome.json и ml/history.jsonl.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

from .genome import Genome
from .policy import ExpeditionResult

ELITE_SIZE = 6
INITIAL_SIGMA = 0.16
MIN_SIGMA = 0.04
MAX_SIGMA = 0.32


class EvolutionManager:
    def __init__(self, state_dir: Path, seed: int | None = None) -> None:
        self.state_dir = state_dir
        self.state_path = state_dir / "state.json"
        self.best_path = state_dir / "best_genome.json"
        self.history_path = state_dir / "history.jsonl"
        self.rng = random.Random(seed)

        self.generation: int = 0
        self.next_id: int = 1
        self.sigma: float = INITIAL_SIGMA
        self.recent_successes: list[int] = []
        self.elites: list[Genome] = [Genome.baseline("g000")]
        self.active: Genome = self.elites[0]
        self._parent_ref_fitness: float | None = None

        if self.state_path.exists():
            self.load()
        else:
            self.save()

    # --- выбор генома для следующего похода ---
    def pick_next_genome(self) -> Genome:
        """Выбирает геном для следующего похода: ре-оценка элиты, кроссовер или мутация."""
        evaluated = [g for g in self.elites if g.evals > 0]
        if not evaluated:
            self.active = self.elites[0]
            self._parent_ref_fitness = None
            return self.active

        evaluated.sort(key=lambda g: g.mean_fitness, reverse=True)

        # Каждое 4-е поколение перепроверяем топ-элиту с малым числом оценок (снижаем дисперсию спавна!).
        if self.generation % 4 == 3:
            under_tested = [g for g in evaluated[:3] if g.evals < 4]
            if under_tested:
                self.active = under_tested[0]
                self._parent_ref_fitness = None
                return self.active

        gid = f"g{self.next_id:03d}"
        self.next_id += 1
        gen_no = self.generation + 1

        if len(evaluated) >= 2 and self.rng.random() < 0.30:
            p1, p2 = evaluated[0], self.rng.choice(evaluated[1 : min(4, len(evaluated))])
            child = p1.crossover(p2, gid, gen_no, self.sigma, self.rng)
            self._parent_ref_fitness = (p1.mean_fitness + p2.mean_fitness) / 2.0
        else:
            # С вероятностью 60% мутируем лучшего элитного, 40% — другого из топ-4 (поддерживаем разнообразие).
            if len(evaluated) == 1 or self.rng.random() < 0.60:
                parent = evaluated[0]
            else:
                parent = self.rng.choice(evaluated[: min(4, len(evaluated))])
            child = parent.mutate(gid, gen_no, self.sigma, self.rng)
            self._parent_ref_fitness = parent.mean_fitness

        self.active = child
        return child

    # --- запись результата завершённого похода ---
    def report_result(self, res: ExpeditionResult) -> dict[str, Any]:
        """Обновляет оценки, отбирает элиту, адаптирует sigma и сохраняет чекпоинт."""
        self.generation += 1
        target = next((g for g in self.elites if g.id == res.genome_id), None)
        if target is None:
            target = self.active
        target.record_eval(res.fitness, res.kills, res.evacuated, res.coins_evacuated, res.deaths, res.traps)

        # Адаптация sigma по правилу 1/5 (Rechenberg) для новых мутантов
        if self._parent_ref_fitness is not None:
            improved = 1 if res.fitness > self._parent_ref_fitness else 0
            self.recent_successes.append(improved)
            del self.recent_successes[:-10]
            if len(self.recent_successes) >= 5:
                rate = sum(self.recent_successes) / len(self.recent_successes)
                if rate > 0.25:
                    self.sigma = min(MAX_SIGMA, self.sigma * 1.12)
                elif rate < 0.15:
                    self.sigma = max(MIN_SIGMA, self.sigma * 0.90)

        # Обновляем пул элиты (μ лучших по среднему fitness)
        if all(g.id != target.id for g in self.elites):
            self.elites.append(target)
        self.elites.sort(key=lambda g: g.mean_fitness, reverse=True)
        self.elites = self.elites[:ELITE_SIZE]

        best = self.best_genome()
        entry = {
            "t": round(time.time(), 1),
            "generation": self.generation,
            "sigma": round(self.sigma, 4),
            "best_id": best.id,
            "best_mean_fitness": round(best.mean_fitness, 3) if best.evals > 0 else None,
            **res.to_dict(),
        }
        self._append_history(entry)
        self.save()
        return entry

    def best_genome(self) -> Genome:
        evaluated = [g for g in self.elites if g.evals > 0]
        if not evaluated:
            return self.elites[0]
        return max(evaluated, key=lambda g: g.mean_fitness)

    # --- сохранение и загрузка ---
    def _atomic_write(self, path: Path, payload: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _append_history(self, entry: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def save(self) -> None:
        state = {
            "generation": self.generation,
            "next_id": self.next_id,
            "sigma": round(self.sigma, 5),
            "recent_successes": list(self.recent_successes),
            "elites": [g.to_dict() for g in self.elites],
        }
        self._atomic_write(self.state_path, state)
        self._atomic_write(self.best_path, self.best_genome().to_dict())

    def load(self) -> None:
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.generation = int(data.get("generation", 0))
        self.next_id = int(data.get("next_id", 1))
        self.sigma = float(data.get("sigma", INITIAL_SIGMA))
        self.recent_successes = [int(x) for x in data.get("recent_successes") or []]
        elites = [Genome.from_dict(g) for g in data.get("elites") or []]
        self.elites = elites if elites else [Genome.baseline("g000")]
        self.active = self.best_genome()

    def format_status(self) -> str:
        lines = [
            f"=== ML Evolution Status: поколений={self.generation}, sigma={self.sigma:.3f}, элит={len(self.elites)} ==="
        ]
        for idx, g in enumerate(sorted(self.elites, key=lambda x: x.mean_fitness, reverse=True), 1):
            mf = f"{g.mean_fitness:+.2f}" if g.evals > 0 else "n/a"
            bf = f"{g.best_fitness:+.2f}" if g.evals > 0 else "n/a"
            lines.append(
                f"  #{idx} {g.id} (gen={g.generation}, parent={g.parent_id}): "
                f"mean_fit={mf} best={bf} evals={g.evals} | "
                f"kills={g.total_kills} evac={g.total_evac} coins={g.total_coins} "
                f"deaths={g.total_deaths} traps={g.total_traps}"
            )
        best = self.best_genome()
        lines.append("  Лучшие гены:")
        for k, v in best.genes.items():
            lines.append(f"    {k}: {v}")
        return "\n".join(lines)
