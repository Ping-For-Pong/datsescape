"""Главный цикл бота: arena -> decide -> move -> ждём следующий ход.

Запуск:  python -m bot.main
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

from .api import ApiError, GameApi
from .config import Config
from .strategy import Strategy

log = logging.getLogger("bot")


def run() -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f"logs/bot_{time.strftime('%Y%m%d_%H%M%S')}.log", encoding="utf-8"),
        ],
    )
    cfg = Config.from_env()
    api = GameApi(cfg.base_url, cfg.token, cfg.rps, cfg.record_dir, cfg.proxy)
    strategy = Strategy(cfg.strategy_profile)
    last_turn: tuple[str, int] | None = None
    log.info("Старт: %s (dry_run=%s, profile=%s)", cfg.base_url, cfg.dry_run, strategy.profile.name)

    while True:
        try:
            arena = api.arena()
            key = (str(arena.get("roundId")), int(arena.get("turnNo", -1)))
            if key == last_turn:
                # Ход ещё не сменился — ждём остаток времени.
                time.sleep(max(0.05, float(arena.get("nextTurnIn", 0.2)) + 0.02))
                continue

            if last_turn is None and cfg.record_dir:
                safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in key[0])
                restored = strategy.warm_start(cfg.record_dir / f"{safe}.jsonl", key[0], key[1])
                if restored:
                    log.info("Память о карте восстановлена из записи: %d ходов, ловушек %d",
                             restored, len(strategy.world.traps))

            t0 = time.monotonic()
            commands = strategy.decide(arena)
            calc_ms = (time.monotonic() - t0) * 1000

            if not cfg.dry_run and strategy.world.mice and (commands or strategy.want_recall):
                if strategy.want_recall:
                    log.info("Отзыв отряда")
                resp = api.move(key[0], key[1], commands, recall=strategy.want_recall)
                errors = resp.get("errors") if isinstance(resp, dict) else None
                if errors and strategy.want_recall and strategy.expedition.learn_recall_error(errors, key[1]):
                    # Отзыв не прошёл — запрос отклонён целиком; отправляем обычные команды.
                    strategy.want_recall = False
                    resp = api.move(key[0], key[1], commands)
                    errors = resp.get("errors") if isinstance(resp, dict) else None
                if errors:
                    log.warning("move errors: %s", errors)
            last_turn = key
            st = strategy.stats
            log.info("round=%s turn=%s mice=%d cmds=%d calc=%.0fms | сдано монет=%d эвакуировано=%d погибло=%d",
                     key[0], key[1], len(strategy.world.mice), len(commands), calc_ms,
                     st["coins"], st["evacuated"], st["dead"])
            time.sleep(max(0.05, float(arena.get("nextTurnIn", 0.5)) + 0.02))
        except requests.RequestException as e:  # сеть: одна строка в лог, без трассировки
            log.warning("Сеть: %s", type(e).__name__)
            time.sleep(0.3)
        except ApiError as e:
            if e.status == 400 and "no active game" in str(e.body).lower():
                log.info("Перерыв между раундами, ждём 10с...")
                time.sleep(10.0)
            else:
                log.warning("%s", e)
                time.sleep(1.0)
        except KeyboardInterrupt:
            log.info("Остановлено")
            return
        except Exception:  # бот не должен падать посреди раунда
            log.exception("Ошибка в цикле")
            time.sleep(1.0)


if __name__ == "__main__":
    run()
