"""Онлайн-обучение нейроэволюционной модели напрямую через игровой API.

Запуск обучения (на несколько часов):
    .venv\\Scripts\\python -m ml.train

Просмотр прогресса обучения (без запросов к API):
    .venv\\Scripts\\python -m ml.train --status

Запуск лучшего обученного генома без мутаций (например, на финал):
    .venv\\Scripts\\python -m ml.train --eval-best
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import requests

from bot.api import ApiError, GameApi
from bot.config import Config

from .evolution import EvolutionManager
from .genome import Genome
from .policy import MLStrategy

log = logging.getLogger("ml.train")
DEFAULT_STATE_DIR = Path("ml") / "checkpoints_ring"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Онлайн-нейроэволюция для DatsEscape")
    p.add_argument(
        "--state-dir", type=Path, default=DEFAULT_STATE_DIR,
        help="Папка чекпоинтов (по умолчанию ml/checkpoints_ring)",
    )
    p.add_argument("--eval-best", action="store_true", help="Играть только лучшим геномом без мутаций")
    p.add_argument("--status", action="store_true", help="Показать таблицу лучших геномов и выйти")
    p.add_argument("--max-generations", type=int, default=0, help="Остановиться после N поколений (0 = бесконечно)")
    return p.parse_args()


def run() -> None:
    args = _parse_args()
    evo = EvolutionManager(args.state_dir)

    if args.status:
        print(evo.format_status())
        return

    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f"logs/ml_{time.strftime('%Y%m%d_%H%M%S')}.log", encoding="utf-8"),
        ],
    )

    cfg = Config.from_env()
    api = GameApi(cfg.base_url, cfg.token, cfg.rps, cfg.record_dir, cfg.proxy)

    if args.eval_best:
        if evo.best_path.exists():
            genome = evo.best_genome()
        else:
            genome = Genome.baseline("g000")
        log.info("РЕЖИМ ЛУЧШЕГО ГЕНОМА (--eval-best): %s (mean_fit=%.2f, evals=%d)", genome.id, genome.mean_fitness, genome.evals)
    else:
        genome = evo.pick_next_genome()
        log.info(
            "СТАРТ ML-ОБУЧЕНИЯ: server=%s | поколение=%d | sigma=%.3f | активный геном=%s (parent=%s)",
            cfg.base_url, evo.generation, evo.sigma, genome.id, genome.parent_id,
        )

    strategy = MLStrategy(genome)
    last_turn: tuple[str, int] | None = None
    gens_this_run = 0

    while True:
        try:
            arena = api.arena()
            key = (str(arena.get("roundId")), int(arena.get("turnNo", -1)))
            if key == last_turn:
                time.sleep(max(0.05, float(arena.get("nextTurnIn", 0.2)) + 0.02))
                continue

            if last_turn is None and cfg.record_dir:
                safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in key[0])
                restored = strategy.warm_start(cfg.record_dir / f"{safe}.jsonl", key[0], key[1])
                if restored:
                    log.info("Память карты восстановлена: %d ходов, ловушек %d", restored, len(strategy.world.traps))

            t0 = time.monotonic()
            commands = strategy.decide(arena)
            calc_ms = (time.monotonic() - t0) * 1000

            # Проверяем, завершился ли поход -> обучаемся и переключаемся на следующее поколение!
            while (res := strategy.pop_completed_expedition()) is not None:
                if not args.eval_best:
                    entry = evo.report_result(res)
                    gens_this_run += 1
                    best = evo.best_genome()
                    log.info(
                        "ПОКОЛЕНИЕ #%d [%s]: kills=%d hits=%d evac=%d coins=%d deaths=%d traps=%d depth=+%.0f T=%d | "
                        "real=%.1f fit=%+.2f | ЛУЧШИЙ=%s (%+.2f) | sigma=%.3f",
                        entry["generation"], res.genome_id, res.kills, res.hits, res.evacuated,
                        res.coins_evacuated, res.deaths, res.traps, res.inward_progress, res.turns,
                        res.real_points, res.fitness, best.id, best.mean_fitness, evo.sigma,
                    )
                    if args.max_generations > 0 and gens_this_run >= args.max_generations:
                        log.info("Достигнут лимит поколений (%d), завершаем.", args.max_generations)
                        print(evo.format_status())
                        return
                    nxt_genome = evo.pick_next_genome()
                    strategy.set_genome(nxt_genome)
                    log.info(
                        "Следующий поход -> геном %s (gen=%d, parent=%s)",
                        nxt_genome.id, nxt_genome.generation, nxt_genome.parent_id,
                    )
                else:
                    log.info(
                        "ПОХОД [%s]: kills=%d hits=%d evac=%d coins=%d deaths=%d traps=%d depth=+%.0f T=%d | real=%.1f fit=%+.2f",
                        res.genome_id, res.kills, res.hits, res.evacuated, res.coins_evacuated,
                        res.deaths, res.traps, res.inward_progress, res.turns, res.real_points, res.fitness,
                    )

            if not cfg.dry_run and strategy.world.mice and (commands or strategy.want_recall):
                if strategy.want_recall:
                    log.info("Отзыв отряда [%s]", strategy.genome.id)
                resp = api.move(key[0], key[1], commands, recall=strategy.want_recall)
                errors = resp.get("errors") if isinstance(resp, dict) else None
                if errors and strategy.want_recall and strategy.expedition.learn_recall_error(errors, key[1]):
                    strategy.want_recall = False
                    resp = api.move(key[0], key[1], commands)
                    errors = resp.get("errors") if isinstance(resp, dict) else None
                if errors:
                    log.warning("move errors: %s", errors)

            last_turn = key
            st = strategy.stats
            log.info(
                "[%s gen=%d] round=%s turn=%s mice=%d cmds=%d calc=%.0fms | "
                "киллов=%d ударов=%d монет=%d эвак=%d ловушек=%d погибло=%d",
                strategy.genome.id, evo.generation, key[0], key[1],
                len(strategy.world.mice), len(commands), calc_ms,
                st["kills"], st["hits"], st["coins"], st["evacuated"], st["traps"], st["dead"],
            )
            time.sleep(max(0.05, float(arena.get("nextTurnIn", 0.5)) + 0.02))
        except requests.RequestException as e:
            log.warning("Сеть: %s", type(e).__name__)
            time.sleep(0.5)
        except ApiError as e:
            # Перерыв между раундами (errCode 23 / 400): спокойно ждём начала нового раунда!
            if e.status == 400 and "no active game" in str(e.body).lower():
                log.info("Перерыв между раундами, ждём 10с...")
                time.sleep(10.0)
            else:
                log.warning("%s", e)
                time.sleep(1.5)
        except KeyboardInterrupt:
            log.info("Остановлено пользователем — чекпоинт сохранён в %s", evo.state_path)
            evo.save()
            print(evo.format_status())
            return
        except Exception:
            log.exception("Ошибка в цикле ML-обучения")
            time.sleep(1.0)


if __name__ == "__main__":
    run()
