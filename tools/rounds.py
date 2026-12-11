"""Показать расписание раундов: python -m tools.rounds"""
from __future__ import annotations

import json

from bot.api import GameApi
from bot.config import Config

if __name__ == "__main__":
    cfg = Config.from_env()
    print(json.dumps(GameApi(cfg.base_url, cfg.token, cfg.rps, proxy=cfg.proxy).rounds(), ensure_ascii=False, indent=2))
