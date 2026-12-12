"""Мониторинг записей и перезапуск бота после проверенных изменений bot/*.py.

Запуск: python -m tools.watch
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .live import summarize

log = logging.getLogger("tools.watch")
ROOT = Path(__file__).resolve().parents[1]


def source_signature(root: Path) -> tuple[tuple[str, str], ...]:
    """Хэширует только код бота; .env, записи и логи не читаются."""
    bot_dir = root / "bot"
    if not bot_dir.exists():
        return ()
    return tuple(
        (
            str(path.relative_to(root)),
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(bot_dir.rglob("*.py"))
    )


def run_checks(
    root: Path,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> bool:
    """Запускает обязательные тесты и lint; результат каждого выводит в лог."""
    checks = (
        ("pytest -q", [sys.executable, "-m", "pytest", "-q"]),
        ("ruff check .", ["ruff", "check", "."]),
    )
    passed = True
    for label, command in checks:
        try:
            result = runner(command, cwd=root, capture_output=True, text=True, check=False, timeout=300)
        except subprocess.TimeoutExpired:
            log.error("%s timed out after 300 seconds", label)
            passed = False
            continue
        except OSError as exc:
            log.error("%s не удалось запустить: %s", label, exc)
            passed = False
            continue
        if result.returncode == 0:
            log.info("%s: OK", label)
        else:
            log.error("%s завершился с кодом %d\n%s%s", label, result.returncode, result.stdout, result.stderr)
            passed = False
    return passed


def stop_process(process: subprocess.Popen[bytes]) -> None:
    """Останавливает только дочерний процесс бота, сначала посылая мягкий сигнал."""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            process.send_signal(signal.SIGINT)
        process.wait(timeout=5)
        return
    except (OSError, subprocess.TimeoutExpired):
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


class Watcher:
    def __init__(
        self,
        root: Path = ROOT,
        records: Path | None = None,
        poll_interval: float = 1.0,
        report_interval: float = 30.0,
        debounce: float = 2.0,
        restart_delay: float = 5.0,
    ) -> None:
        self.root = root
        self.records = records or root / "records"
        self.poll_interval = poll_interval
        self.report_interval = report_interval
        self.debounce = debounce
        self.restart_delay = restart_delay

    def _start_bot(self) -> subprocess.Popen[bytes]:
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        log.info("Запускаю бота")
        return subprocess.Popen(
            [sys.executable, "-m", "bot.main"],
            cwd=self.root,
            creationflags=creationflags,
        )

    def _report(self) -> None:
        files = sorted(self.records.glob("*.jsonl"), key=lambda path: path.stat().st_mtime)
        if not files:
            log.info("Пока нет записей в %s", self.records)
            return
        try:
            summary = summarize(files[-1])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Не удалось разобрать сводку %s: %s", files[-1].name, exc)
            return
        log.info("%s: %s", files[-1].stem, summary)

    def run(self) -> int:
        while True:
            signature = source_signature(self.root)
            if not run_checks(self.root):
                log.error("Бот не запущен: сначала исправьте ошибки тестов или lint")
                return 1
            if source_signature(self.root) == signature:
                break
            log.warning("Код изменился во время проверок; запускаю проверки заново")

        process = self._start_bot()
        pending_signature: tuple[tuple[str, str], ...] | None = None
        pending_since = 0.0
        blocked_signature: tuple[tuple[str, str], ...] | None = None
        next_report = time.monotonic()
        try:
            while True:
                time.sleep(self.poll_interval)
                now = time.monotonic()
                current = source_signature(self.root)
                if current != signature:
                    if pending_signature != current:
                        pending_signature = current
                        pending_since = now
                    elif now - pending_since >= self.debounce:
                        candidate = current
                        signature = candidate
                        pending_signature = None
                        if run_checks(self.root) and source_signature(self.root) == candidate:
                            blocked_signature = None
                            if process.poll() is None:
                                stop_process(process)
                            process = self._start_bot()
                        else:
                            blocked_signature = candidate
                            log.error(
                                "Проверки не пройдены или код изменился во время проверок; "
                                "текущий процесс не перезапускаю"
                            )

                if (
                    process.poll() is not None
                    and pending_signature is None
                    and signature != blocked_signature
                ):
                    log.warning("Бот завершился (код %s); перезапуск через %.0f с",
                                process.returncode, self.restart_delay)
                    time.sleep(self.restart_delay)
                    process = self._start_bot()

                if now >= next_report:
                    self._report()
                    next_report = now + self.report_interval
        except KeyboardInterrupt:
            log.info("Остановка watcher")
            stop_process(process)
            return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Сводка метрик и безопасный перезапуск бота после изменений")
    parser.add_argument("--poll", type=float, default=1.0, help="интервал проверки файлов, секунды")
    parser.add_argument("--report", type=float, default=30.0, help="интервал сводки records, секунды")
    parser.add_argument("--debounce", type=float, default=2.0, help="пауза после изменения перед тестами")
    args = parser.parse_args()
    if min(args.poll, args.report, args.debounce) <= 0:
        parser.error("интервалы должны быть больше нуля")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler()],
    )
    records_env = os.environ.get("DATS_RECORD_DIR", "records")
    records = Path(records_env)
    if not records.is_absolute():
        records = ROOT / records
    raise SystemExit(
        Watcher(
            records=records,
            poll_interval=args.poll,
            report_interval=args.report,
            debounce=args.debounce,
        ).run()
    )


if __name__ == "__main__":
    main()
