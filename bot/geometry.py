"""Геометрия круглой карты: центр по точкам на окружности."""
from __future__ import annotations

Cell = tuple[int, int]


def fit_circle(points: list[tuple[float, float]]) -> tuple[float, float, float] | None:
    """Окружность по ≥3 точкам методом наименьших квадратов (Kasa).

    Возвращает (cx, cy, r) или None, если точки почти на одной прямой.
    """
    pts = list(dict.fromkeys(points))
    if len(pts) < 3:
        return None
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    suu = suv = svv = suuu = svvv = suvv = svuu = 0.0
    for x, y in pts:
        u, v = x - mx, y - my
        suu += u * u
        suv += u * v
        svv += v * v
        suuu += u * u * u
        svvv += v * v * v
        suvv += u * v * v
        svuu += v * u * u
    det = suu * svv - suv * suv
    if abs(det) < 1e-6 * max(1.0, suu * svv):
        return None
    b1 = 0.5 * (suuu + suvv)
    b2 = 0.5 * (svvv + svuu)
    uc = (b1 * svv - b2 * suv) / det
    vc = (suu * b2 - suv * b1) / det
    r = (uc * uc + vc * vc + (suu + svv) / n) ** 0.5
    return uc + mx, vc + my, r


def center_cell(points: list[Cell]) -> Cell | None:
    fit = fit_circle([(float(x), float(y)) for x, y in points])
    if fit is None:
        return None
    return round(fit[0]), round(fit[1])
