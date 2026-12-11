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


def boundary_circle(points: set[Cell], min_points: int = 20) -> tuple[float, float, float] | None:
    """Окружность карты по видимому краю.

    Берём крайние известные клетки с каждой из 4 сторон (min x по каждому y и т.д.).
    Со стороны, где мы у внешней стены, они лежат на дуге окружности карты; с других
    сторон это рваная граница разведки. Выбираем подгонку с наименьшей невязкой.
    """
    sides: list[dict[int, int]] = [{}, {}, {}, {}]
    for x, y in points:
        if x < sides[0].get(y, 10**9):
            sides[0][y] = x
        if x > sides[1].get(y, -(10**9)):
            sides[1][y] = x
        if y < sides[2].get(x, 10**9):
            sides[2][x] = y
        if y > sides[3].get(x, -(10**9)):
            sides[3][x] = y
    best, best_res = None, 1e9
    for i, side in enumerate(sides):
        if len(side) < min_points:
            continue
        pts = [(float(v), float(k)) for k, v in side.items()] if i < 2 else [(float(k), float(v)) for k, v in side.items()]
        fit = fit_circle(pts)
        if fit is None:
            continue
        cx, cy, r = fit
        res = sum(abs(((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 - r) for x, y in pts) / len(pts)
        # Внешняя стена выпукла наружу: центр должен лежать по другую сторону от края.
        mean = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        outward_ok = [cx > mean[0], cx < mean[0], cy > mean[1], cy < mean[1]][i]
        if r >= 40 and outward_ok and res < best_res:
            best, best_res = fit, res
    return best if best is not None and best_res < 3.0 else None
