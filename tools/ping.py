"""Замер задержки HTTP vs HTTPS до игрового сервера: python -m tools.ping [test|prod]"""
from __future__ import annotations

import statistics
import sys
import time

import requests

HOSTS = {"test": "games-test.datsteam.dev", "prod": "games.datsteam.dev"}

if __name__ == "__main__":
    host = HOSTS[sys.argv[1] if len(sys.argv) > 1 else "test"]
    for scheme in ("http", "https"):
        s = requests.Session()
        times = []
        for _ in range(5):
            t0 = time.monotonic()
            try:
                s.get(f"{scheme}://{host}/api/rounds", timeout=5)
                times.append((time.monotonic() - t0) * 1000)
            except requests.RequestException as e:
                print(scheme, "ошибка:", e)
                break
            time.sleep(0.4)  # не превышаем 3 rps
        if times:
            print(f"{scheme}: первый {times[0]:.0f} мс, медиана {statistics.median(times):.0f} мс")
