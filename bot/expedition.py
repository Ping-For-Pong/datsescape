"""Синхронный поход (issue #17, docs/ANALYSIS.md §2).

Эвакуированная мышь уходит с карты, а новый отряд появляется, только когда наших
мышей на карте не осталось. Поэтому поход должен заканчиваться дружно:

* фаза СБОРА — мыши собирают добычу и исследуют карту;
* фаза ВОЗВРАТА — все идут к выходу, подбирая добычу только по пути;
* ОТЗЫВ — если на карте ≤2 мыши и ждать их дольше, чем стоит штраф, отзываем.

Фаза возврата включается, когда «готовы» (полны или уже ушли) RETURN_DONE_SHARE
отряда, когда поход длится дольше MAX_EXPEDITION_TURNS, или когда до конца раунда
осталось меньше, чем нужно на дорогу.
"""
from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, field

from .world import Cell, Mouse, World

log = logging.getLogger(__name__)

RETURN_DONE_SHARE = float(os.environ.get("DATS_RETURN_SHARE", "0.5"))
MAX_EXPEDITION_TURNS = int(os.environ.get("DATS_MAX_EXPEDITION", "260"))
END_MARGIN = 10  # запас ходов к концу раунда
# Отзыв доступен, только если активных мышей СТРОГО МЕНЬШЕ порога (сервер: "recall needs fewer
# than 3 active mice"). Порог уточняется по тексту ошибки сервера (learn_recall_error).
RECALL_THRESHOLD = int(os.environ.get("DATS_RECALL_THRESHOLD", "3"))
RESPAWN_WAIT = 5
MAX_RECALL_COINS = 1  # одну монету (15 очков) не жалко ради нового отряда из 5 мышей
DEFAULT_INCOME = 8.0  # очков за ход, пока нет статистики


@dataclass
class Expedition:
    round_id: str | None = None
    number: int = 0
    start_turn: int = 0
    initial: int = 0
    returning: bool = False
    prev_ids: set[str] = field(default_factory=set)
    prev_pos: dict[str, Cell] = field(default_factory=dict)
    gone: int = 0  # мыши, покинувшие карту в этом походе (эвакуация или смерть)
    dead: int = 0  # из них погибли (сообщает стратегия до update)
    recall_now: bool = False
    recall_threshold: int = RECALL_THRESHOLD
    recall_rejected_turn: int = -1  # после отказа сервера не просим отзыв в этом походе
    # Статистика для оценки дохода за ход.
    total_turns: int = 0
    total_coins_out: int = 0
    _coins_prev: dict[str, int] = field(default_factory=dict)
    # Параметры профиля стратегии (baseline = прежние константы); задаёт Strategy.
    return_done_share: float = RETURN_DONE_SHARE
    max_expedition_turns: int = MAX_EXPEDITION_TURNS
    max_recall_coins: int = MAX_RECALL_COINS

    def update(self, w: World, eta: dict[str, float], round_turns: int) -> None:
        if w.round_id != self.round_id:
            threshold = self.recall_threshold
            prof = (self.return_done_share, self.max_expedition_turns, self.max_recall_coins)
            self.__init__()
            self.round_id = w.round_id
            self.recall_threshold = threshold
            self.return_done_share, self.max_expedition_turns, self.max_recall_coins = prof
        ids = {m.id for m in w.mice}

        if ids and not self.prev_ids:
            self._start(w)
        elif self.prev_ids and not ids:
            self._finish(w)

        disappeared = self.prev_ids - ids
        if disappeared:
            self.gone += len(disappeared)
            for mid in disappeared:
                self.total_coins_out += self._coins_prev.get(mid, 0)  # верхняя оценка: считаем, что сдала

        self.prev_ids = ids
        self.prev_pos = {m.id: m.pos for m in w.mice}
        self._coins_prev = {m.id: m.coins for m in w.mice}
        if not ids:
            self.recall_now = False  # мышей нет — отзывать некого (иначе сервер ругается)
            return

        if not self.returning:
            # Погибшие — не «готовы»: раньше 3 смерти из 5 включали возврат двух выживших за 400 клеток.
            done = (self.gone - self.dead) + sum(1 for m in w.mice if m.coins >= m.coin_capacity)
            depleted = len(w.mice) < self.recall_threshold and self.dead > 0
            age = w.turn - self.start_turn
            turns_left = round_turns - w.turn
            max_eta = max(eta.values(), default=0)
            if (
                done >= self.return_done_share * max(1, self.initial)
                or age >= self.max_expedition_turns
                or depleted  # отряд выбит: выживших отзываем (если выгодно), новый отряд — 5 мышей
                or turns_left <= max_eta + END_MARGIN
            ):
                self.returning = True
                log.info("Поход %d: фаза возврата (ход %d, готово %d/%d, возраст %d)",
                         self.number, w.turn, done, self.initial, age)

        self.recall_now = self._should_recall(w, eta, round_turns)

    # --- решения ---
    def _should_recall(self, w: World, eta: dict[str, float], round_turns: int) -> bool:
        if not self.returning or not 0 < len(w.mice) < self.recall_threshold:
            return False
        if self.recall_rejected_turn >= self.start_turn:
            return False
        # Новый отряд должен успеть дойти от спавна до выхода (~140 ходов на большой карте;
        # на маленьких тестовых картах опираемся на max_eta).
        max_eta = max(eta.values(), default=0)
        if round_turns - w.turn <= RESPAWN_WAIT + END_MARGIN + max(2 * max_eta, 20):
            return False
        # Не отзываем первопроходца, если он уже близко к неизвестному выходу — пусть откроет его.
        if w.exit is None and max_eta < 25 and w.guess_exit() is not None and len(w.passable) > 500:
            return False
        if sum(m.coins for m in w.mice) > self.max_recall_coins:
            return False  # груз при отзыве сгорает — с заметным грузом не отзываем
        # Не сбрасываем поход, если мышь уже глубоко пробилась к центру или выжила здоровая пара!
        center = w.guess_exit()
        if center is not None and w.spawn_points:
            sx, sy = w.spawn_points[-1]
            init_r = math.hypot(sx - center[0], sy - center[1])
            if init_r >= 80.0:
                deepest_r = min(math.hypot(m.pos[0] - center[0], m.pos[1] - center[1]) for m in w.mice)
                healthy_cnt = sum(1 for m in w.mice if m.hp > 50 or m.cheese > 0)
                if deepest_r < 0.78 * init_r and (healthy_cnt > 0 or sum(m.coins for m in w.mice) > 0):
                    return False  # уже пробили >22% пути к центру и есть живой ресурс — дожимаем!
                if len(w.mice) >= 2 and healthy_cnt >= 2:
                    return False  # две здоровые мыши способны дойти, не теряем пробитый коридор
        carried = sum(m.coins for m in w.mice) * 15 + len(w.mice)  # что потеряем
        lost_so_far = max(0, self.gone - self._evacuated_guess())
        penalty_extra = math.ceil(w_score_guess(w) * 0.005 * (lost_so_far + len(w.mice))) - math.ceil(
            w_score_guess(w) * 0.005 * lost_so_far
        )
        wait = max((eta.get(m.id, 0) for m in w.mice), default=0)
        return carried + penalty_extra < wait * self.income()

    def learn_recall_error(self, errors: list[str], turn: int) -> bool:
        """Сервер отклонил отзыв: запоминаем порог из текста ошибки и больше не просим."""
        text = " ".join(map(str, errors))
        if "recall" not in text:
            return False
        m = re.search(r"fewer than (\d+)", text)
        if m:
            self.recall_threshold = int(m.group(1))
        self.recall_rejected_turn = turn
        log.warning("Отзыв отклонён сервером (порог %d): %s", self.recall_threshold, text)
        return True

    def note_death(self) -> None:
        self.dead += 1

    def _evacuated_guess(self) -> int:
        return self.gone - self.dead

    def income(self) -> float:
        if self.total_turns < 30 or self.total_coins_out == 0:
            return DEFAULT_INCOME
        return 15 * self.total_coins_out / self.total_turns

    def is_returning(self, m: Mouse) -> bool:
        return self.returning

    # --- события ---
    def _start(self, w: World) -> None:
        self.number += 1
        self.start_turn = w.turn
        self.initial = len(w.mice)
        self.returning = False
        self.gone = 0
        self.dead = 0
        xs = [m.pos[0] for m in w.mice]
        ys = [m.pos[1] for m in w.mice]
        spawn = (round(sum(xs) / len(xs)), round(sum(ys) / len(ys)))
        w.spawn_points.append(spawn)
        log.info("Поход %d начат на ходу %d, спавн %s, мышей %d", self.number, w.turn, spawn, self.initial)

    def _finish(self, w: World) -> None:
        self.total_turns += w.turn - self.start_turn + RESPAWN_WAIT
        log.info("Поход %d завершён на ходу %d (длина %d)", self.number, w.turn, w.turn - self.start_turn)


def w_score_guess(w: World) -> float:
    """Текущий счёт раунда, если сервер его отдаёт; иначе грубая оценка 0.
    TODO(#2): найти поле счёта в /api/arena."""
    return 0.0
