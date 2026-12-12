"""Конфигурация из переменных окружения / файла .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SERVERS = {
    # HTTP вместо HTTPS экономит время на TLS-рукопожатии (совет из правил).
    "test": "http://games-test.datsteam.dev",
    "prod": "http://games.datsteam.dev",
}


def _load_dotenv(path: Path) -> None:
    """Минимальный загрузчик .env без внешних зависимостей."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Config:
    token: str
    base_url: str
    rps: float
    record_dir: Path | None
    dry_run: bool
    proxy: str | None = None
    strategy_profile: str = "baseline"

    @classmethod
    def from_env(cls) -> Config:
        _load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        server = os.environ.get("DATS_SERVER", "test")
        base_url = os.environ.get("DATS_BASE_URL") or SERVERS[server]
        token = os.environ.get("DATS_TOKEN", "")
        if not token:
            raise SystemExit("DATS_TOKEN не задан: скопируйте .env.example в .env и впишите токен")
        record = os.environ.get("DATS_RECORD_DIR", "records")
        return cls(
            token=token,
            base_url=base_url.rstrip("/"),
            rps=float(os.environ.get("DATS_RPS", "3")),
            record_dir=Path(record) if record else None,
            dry_run=os.environ.get("DATS_DRY_RUN", "0") == "1",
            proxy=os.environ.get("DATS_PROXY") or None,
            strategy_profile=os.environ.get("STRATEGY_PROFILE") or os.environ.get("DATS_STRATEGY_PROFILE", "baseline"),
        )
