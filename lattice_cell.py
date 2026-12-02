#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lattice_cell.py - генератор элементарных ячеек решётчатых структур
для фотополимерной 3D-печати (исследование эффективной среды).

Формы ячейки (--shape):
    cross_cyl  перекрестие трёх ортогональных цилиндров диаметра D
    cross_box  перекрестие трёх ортогональных брусков сечением w x w
    bcc        ОЦК: 8 стоек от центра к вершинам куба (4 пространственные диагонали)
    octa       октаэдр: 12 рёбер октаэдра с вершинами в центрах граней куба

Вход : форма, объёмная доля материала f (0.01..0.99 или 1..99 %),
       размер ячейки a (мм) ИЛИ режим автоподбора минимально допустимого a.
Выход: STL ячейки (и опционально массива NxNxN), отчёт, PNG-превью.

Основная идея: все геометрические размеры линейно масштабируются с a, поэтому
безразмерный параметр s = D/a (или w/a) для заданной f решается один раз
(бисекция по ТОЧНОМУ объёму булевой операции над мешем, manifold3d).
Перекрытия цилиндров в узлах учитываются автоматически (объединение тел),
а не суммированием объёмов. Дополнительно есть проверка методом Монте-Карло
(как в Lattice_unit.docx) и аналитикой (формулы Штейнмеца) для cross_cyl/cross_box.

Зависимости: numpy scipy manifold3d trimesh matplotlib
    pip install numpy scipy manifold3d trimesh matplotlib

Примеры:
    python lattice_cell.py --shape cross_cyl --f 70 --a 10
    python lattice_cell.py --shape bcc --f 30 --auto --dmin 0.4 --gapmin 1.0
    python lattice_cell.py --sweep            # таблица для всех форм и f=10..90 %
    python lattice_cell.py --batch --shapes cross_box,bcc --fs 20,30,40,50,60 \\
        --dmin 0.3 --gapmin 0.5 --common-a --freq 12.4 --eps 3 --out series1
"""
import argparse
import csv
import itertools
import math
import os
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.optimize import brentq
from scipy.stats import qmc

import manifold3d as mf

TPMS = {   # ключ: (поверхность, тип: net - сплошной каркас phi<=t, sheet - стенка |phi|<=t)
    "gyroid_net": ("gyroid", "net"), "gyroid_sheet": ("gyroid", "sheet"),
    "schwarzp_net": ("schwarzp", "net"), "schwarzp_sheet": ("schwarzp", "sheet"),
    "schwarzd_net": ("schwarzd", "net"), "schwarzd_sheet": ("schwarzd", "sheet"),
    "neovius_sheet": ("neovius", "sheet"),
}
BOND_SHAPES = ("diamond", "octet")
SHAPES = ("cross_cyl", "cross_box", "bcc", "octa", "octet", "diamond") + tuple(TPMS)
VOXEL_SHAPES = {}          # имя -> bool-массив (N,N,N): пользовательские воксельные ячейки, ключ формы "vox:<имя>"


def is_voxel(shape):
    return isinstance(shape, str) and shape.startswith("vox:")


def voxel_array(shape):
    return VOXEL_SHAPES[shape[4:]]


def register_voxel(name, arr):
    VOXEL_SHAPES[name] = np.asarray(arr, bool)
    return "vox:" + name


def all_shapes():
    """Встроенные формы + зарегистрированные воксельные."""
    return SHAPES + tuple("vox:" + n for n in sorted(VOXEL_SHAPES))


class _Names(dict):
    def __missing__(self, key):
        if is_voxel(key):
            return "▦ " + key[4:]
        raise KeyError(key)


SHAPE_RU = _Names({"cross_cyl": "перекрестие цилиндров", "cross_box": "перекрестие брусков",
            "bcc": "ОЦК", "octa": "октаэдр", "octet": "октет-ферма", "diamond": "алмазная (стойки)",
            "gyroid_net": "гироид (каркас)", "gyroid_sheet": "гироид (стенка)",
            "schwarzp_net": "Шварц P (каркас)", "schwarzp_sheet": "Шварц P (стенка)",
            "schwarzd_net": "Шварц D (каркас)", "schwarzd_sheet": "Шварц D (стенка)",
            "neovius_sheet": "Невиус (стенка)"})


def feature_label(shape):
    if is_voxel(shape):
        return "мин. толщина материала"
    if shape == "cross_box":
        return "ширина бруска w"
    if shape in TPMS:
        return "мин. толщина стенки" if shape.endswith("sheet") else "мин. толщина каркаса"
    return "диаметр стойки D"
SEG_DEFAULT = 64        # число сегментов окружности в меше
Z_STEP = 0.05           # мм, шаг по Z принтера


# ----------------------------------------------------------------------------
# 1. Описание структуры в единичной ячейке [0,1]^3
# ----------------------------------------------------------------------------
def base_segments(shape):
    """Стойки (отрезки) в единичной ячейке. Для cross_cyl - длинные оси."""
    c = 0.5
    if shape == "cross_cyl":
        L = 3.0
        return [((-L, c, c), (L, c, c)), ((c, -L, c), (c, L, c)), ((c, c, -L), (c, c, L))]
    if shape == "bcc":
        return [((c, c, c), (x, y, z)) for x, y, z in itertools.product((0, 1), repeat=3)]
    if shape == "octa":
        v = [(c, c, 0), (c, c, 1), (c, 0, c), (c, 1, c), (0, c, c), (1, c, c)]
        opp = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
        return [(v[i], v[j]) for i in range(6) for j in range(i + 1, 6) if opp[i] != j]
    raise ValueError(shape)


_BOND_CACHE = {}


def _bond_segments(shape):
    """Все связи (стойки) решётки в окрестности единичной ячейки для алмазной и октет-ферм."""
    if shape in _BOND_CACHE:
        return _BOND_CACHE[shape]
    F = np.array([(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)], float)
    offs = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)
    A = (F[None] + offs[:, None]).reshape(-1, 3)
    segs = []
    if shape == "diamond":
        B = A + 0.25
        Ld = math.sqrt(3) / 4
        d = np.linalg.norm(A[:, None] - B[None], axis=2)
        for i, j in zip(*np.where(np.abs(d - Ld) < 1e-6)):
            segs.append((A[i].copy(), B[j].copy()))
    else:                                    # octet: связи между ближайшими узлами ГЦК
        Lo = math.sqrt(2) / 2
        d = np.linalg.norm(A[:, None] - A[None], axis=2)
        for i, j in zip(*np.where(np.abs(d - Lo) < 1e-6)):
            if i < j:
                segs.append((A[i].copy(), A[j].copy()))
    _BOND_CACHE[shape] = segs
    return segs


def periodic_segments(shape, r_max):
    """Стойки соседних ячеек (3x3x3), которые задевают единичный куб (с учётом радиуса)."""
    if shape in BOND_SHAPES:
        out = []
        for q0, q1 in _bond_segments(shape):
            t = np.linspace(0, 1, 41)[:, None]
            pts = q0 * (1 - t) + q1 * t
            if np.linalg.norm(np.maximum(np.maximum(-pts, pts - 1), 0), axis=1).min() <= r_max:
                out.append((q0, q1))
        return out
    base = base_segments(shape)
    out, seen = [], set()
    for off in itertools.product((-1, 0, 1), repeat=3):
        for p0, p1 in base:
            if shape == "cross_cyl":   # вдоль своей оси смещения не нужны
                ax = int(np.argmax(np.abs(np.subtract(p1, p0))))
                if off[ax] != 0:
                    continue
            q0 = tuple(np.add(p0, off)); q1 = tuple(np.add(p1, off))
            key = tuple(sorted((tuple(np.round(q0, 6)), tuple(np.round(q1, 6)))))
            if key in seen:
                continue
            seen.add(key)
            t = np.linspace(0, 1, 81)[:, None]
            pts = np.array(q0) * (1 - t) + np.array(q1) * t
            d = np.linalg.norm(np.maximum(np.maximum(-pts, pts - 1), 0), axis=1).min()
            if d <= r_max:
                out.append((np.array(q0, float), np.array(q1, float)))
    return out


# ----------------------------------------------------------------------------
# 2a. TPMS (гироид, Шварц P/D, Невиус)
# ----------------------------------------------------------------------------
def _phi(kind, x, y, z):
    X, Y, Z = 2 * np.pi * x, 2 * np.pi * y, 2 * np.pi * z
    if kind == "gyroid":
        return np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X)
    if kind == "schwarzp":
        return np.cos(X) + np.cos(Y) + np.cos(Z)
    if kind == "schwarzd":
        return (np.sin(X) * np.sin(Y) * np.sin(Z) + np.sin(X) * np.cos(Y) * np.cos(Z)
                + np.cos(X) * np.sin(Y) * np.cos(Z) + np.cos(X) * np.cos(Y) * np.sin(Z))
    if kind == "neovius":
        return 3 * (np.cos(X) + np.cos(Y) + np.cos(Z)) + 4 * np.cos(X) * np.cos(Y) * np.cos(Z)
    raise ValueError(kind)


def _tpms_field(shape, t, x, y, z):
    kind, typ = TPMS[shape]
    ph = _phi(kind, x, y, z)
    return t - (ph if typ == "net" else np.abs(ph))         # >0 - материал


def _tpms_t_for_f(shape, f, n=96):
    kind, typ = TPMS[shape]
    g = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    ph = _phi(kind, X, Y, Z)
    return float(np.quantile(ph if typ == "net" else np.abs(ph), f))


def _tpms_cell(shape, t, res):
    """Единичная ячейка TPMS (Manifold): marching cubes на расширенной сетке + точная обрезка кубом."""
    from skimage.measure import marching_cubes
    import trimesh
    pad = 2
    g = np.arange(-pad, res + pad + 1) / res
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    fld = _tpms_field(shape, t, X, Y, Z)
    fld[[0, -1], :, :] = -1; fld[:, [0, -1], :] = -1; fld[:, :, [0, -1]] = -1    # замыкаем меш
    v, f, _, _ = marching_cubes(fld, 0.0, spacing=(1.0 / res,) * 3)
    v = v - pad / res
    tm = trimesh.Trimesh(v, f, process=True)
    if tm.volume < 0:
        tm.invert()
    man = mf.Manifold(mf.Mesh(vert_properties=np.asarray(tm.vertices, np.float32),
                              tri_verts=np.asarray(tm.faces, np.uint32)))
    return man ^ mf.Manifold.cube((1, 1, 1))


def feature_ratio(shape, s, n=48):
    """Минимальный размер материала (стойка/стенка) в долях a.
    Для стоек и брусков - точно (s); для TPMS - оценка морфологическим раскрытием:
    наибольший шар r, при котором раскрытие сохраняет >=97 % материала."""
    if is_voxel(shape):
        # раскрытие кубическим элементом w x w x w (периодически): наибольшее w, при котором
        # сохраняется >= 97 % материала, то есть минимальная толщина стенки/стойки в вокселях
        from scipy.ndimage import minimum_filter, maximum_filter
        arr = voxel_array(shape).astype(np.uint8)
        vol, best = arr.sum(), 1
        for w in range(1, arr.shape[0] + 1):
            e = minimum_filter(arr, size=w, mode="wrap")
            d = maximum_filter(e, size=w, mode="wrap", origin=-1 if w % 2 == 0 else 0)
            if d.sum() / vol >= 0.97:
                best = w
            else:
                break
        return best / arr.shape[0]
    if shape not in TPMS:
        return s
    from scipy.ndimage import distance_transform_edt
    g = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    occ = _tpms_field(shape, s, X, Y, Z) > 0
    pad = n // 3
    occp = np.pad(occ, pad, mode="wrap")
    edt = distance_transform_edt(occp)
    vol0 = occ.sum()
    lo, hi = 0.0, float(edt.max())
    for _ in range(9):
        r = (lo + hi) / 2
        e = edt >= r
        d = distance_transform_edt(~e) <= r
        if d[pad:-pad, pad:-pad, pad:-pad].sum() / vol0 >= 0.97:
            lo = r
        else:
            hi = r
    return 2 * lo / n


# ----------------------------------------------------------------------------
# 2. Точная геометрия (меш) через manifold3d
# ----------------------------------------------------------------------------
def _rot_z_to(d):
    z = np.array([0, 0, 1.0]); d = d / np.linalg.norm(d)
    v = np.cross(z, d); s = np.linalg.norm(v); c = float(z @ d)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * ((1 - c) / s ** 2)


def _cylinder(p0, p1, r, seg):
    d = p1 - p0; L = np.linalg.norm(d)
    M = np.hstack([_rot_z_to(d), p0[:, None]])
    return mf.Manifold.cylinder(L, r, r, seg).transform(M)


def voxel_boxes(arr):
    """Жадное объединение вокселей в прямоугольные блоки: список (i, j, k, li, lj, lk) в индексах."""
    N0, N1, N2 = arr.shape
    used = np.zeros(arr.shape, bool)
    boxes = []
    for k in range(N2):
        for j in range(N1):
            for i in range(N0):
                if not arr[i, j, k] or used[i, j, k]:
                    continue
                li = 1
                while i + li < N0 and arr[i + li, j, k] and not used[i + li, j, k]:
                    li += 1
                lj = 1
                while j + lj < N1 and arr[i:i + li, j + lj, k].all() and not used[i:i + li, j + lj, k].any():
                    lj += 1
                lk = 1
                while k + lk < N2 and arr[i:i + li, j:j + lj, k + lk].all() and \
                        not used[i:i + li, j:j + lj, k + lk].any():
                    lk += 1
                used[i:i + li, j:j + lj, k:k + lk] = True
                boxes.append((i, j, k, li, lj, lk))
    return boxes


def voxel_manifold(arr):
    """Воксельная фигура (bool N0xN1xN2) -> Manifold в единичном кубе [0,1]^3 (по осям пропорционально)."""
    boxes = voxel_boxes(np.asarray(arr, bool))
    N = arr.shape
    if not boxes:
        raise ValueError("Воксельная ячейка пуста")
    parts = [mf.Manifold.cube((li, lj, lk)).translate((i, j, k)) for i, j, k, li, lj, lk in boxes]
    m = mf.Manifold.batch_boolean(parts, mf.OpType.Add) if len(parts) > 1 else parts[0]
    return m.scale((1.0 / N[0], 1.0 / N[1], 1.0 / N[2]))


def build_cell(shape, s, a=1.0, seg=SEG_DEFAULT):
    """Ячейка a x a x a из параметра s (D/a или w/a). Возвращает Manifold в мм."""
    box = mf.Manifold.cube((1, 1, 1))
    if is_voxel(shape):
        return voxel_manifold(voxel_array(shape)).scale((a, a, a))
    if shape in TPMS:
        return _tpms_cell(shape, s, max(40, seg)).scale((a, a, a))
    if shape == "cross_box":
        w = s; c = 0.5
        parts = [mf.Manifold.cube((3, w, w)).translate((-1, c - w / 2, c - w / 2)),
                 mf.Manifold.cube((w, 3, w)).translate((c - w / 2, -1, c - w / 2)),
                 mf.Manifold.cube((w, w, 3)).translate((c - w / 2, c - w / 2, -1))]
    else:
        r = s / 2
        segs = periodic_segments(shape, r)
        parts = [_cylinder(p0, p1, r, seg) for p0, p1 in segs]
        if shape != "cross_cyl":        # узлы bcc/octa - сферы (капсульная модель)
            verts = {tuple(np.round(p, 6)) for sg in segs for p in sg}
            sph = mf.Manifold.sphere(r, seg)
            parts += [sph.translate(v) for v in verts]
    body = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    return (body ^ box).scale((a, a, a))


def mesh_fraction(shape, s, seg=SEG_DEFAULT):
    return build_cell(shape, s, 1.0, seg).volume()


def s_max(shape):
    return 1.0 if shape == "cross_box" else 1.8


def solve_s(shape, f, seg=SEG_DEFAULT, refine=True, npts=2 ** 18):
    """Безразмерный параметр s(f): f=V_материала/a^3.
    1) быстрая бисекция по квази-Монте-Карло (фиксированный набор точек Соболя);
    2) уточнение по ТОЧНОМУ объёму меша (булевы операции) - это и есть f печатаемой модели."""
    if is_voxel(shape):
        return 0.0                              # воксельная форма: параметра толщины нет, f задаётся фигурой
    if shape in TPMS:
        t0 = _tpms_t_for_f(shape, f)
        if not refine:
            return t0
        ta, tb = t0 - 0.01, t0 + 0.01
        fa, fb = mesh_fraction(shape, ta, seg), mesh_fraction(shape, tb, seg)
        tc = t0
        for _ in range(3):
            tc = ta + (f - fa) * (tb - ta) / (fb - fa)
            fc = mesh_fraction(shape, tc, seg)
            if abs(fc - f) < 2e-4:
                break
            ta, fa, tb, fb = tb, fb, tc, fc
        return tc
    if shape in ("cross_cyl", "cross_box") and not (shape == "cross_cyl" and f > 0.9):
        s0 = brentq(lambda s: f_analytic(shape, s) - f, 1e-3, 1.0 if shape == "cross_box" else 1.0,
                    xtol=1e-9)
    else:
        pts = qmc.Sobol(3, seed=1).random(npts)
        s0 = brentq(lambda s: occupancy(shape, s, pts).mean() - f, 1e-3, s_max(shape), xtol=1e-5)
    if not refine:
        return s0
    # секущая по мешу в узкой скобке
    s_a, s_b = s0 * 0.985, s0 * 1.015
    f_a, f_b = mesh_fraction(shape, s_a, seg), mesh_fraction(shape, s_b, seg)
    for _ in range(4):
        s_c = s_a + (f - f_a) * (s_b - s_a) / (f_b - f_a)
        f_c = mesh_fraction(shape, s_c, seg)
        if abs(f_c - f) < 2e-4:
            return s_c
        s_a, f_a, s_b, f_b = s_b, f_b, s_c, f_c
    return s_c


# ----------------------------------------------------------------------------
# 3. Аналитика (для проверки) и метод Монте-Карло (как в Lattice_unit.docx)
# ----------------------------------------------------------------------------
def f_analytic(shape, s):
    """Аналитические f(s). cross_cyl - формула Штейнмеца (верна при D<=a)."""
    if shape == "cross_cyl":
        rho = s / 2
        return 3 * math.pi * rho ** 2 - 8 * math.sqrt(2) * rho ** 3
    if shape == "cross_box":
        return 3 * s ** 2 - 2 * s ** 3
    return None


def occupancy(shape, s, pts):
    """Булев массив: точка (в единицах a, в [0,1]^3) лежит внутри материала."""
    if is_voxel(shape):
        arr = voxel_array(shape)
        N = np.array(arr.shape)
        idx = np.minimum(np.floor((pts % 1.0) * N).astype(int), N - 1)
        return arr[idx[:, 0], idx[:, 1], idx[:, 2]]
    if shape in TPMS:
        return _tpms_field(shape, s, pts[:, 0], pts[:, 1], pts[:, 2]) > 0
    if shape == "cross_box":
        h = s / 2; q = np.abs(pts - 0.5)
        return ((q[:, 1] < h) & (q[:, 2] < h)) | ((q[:, 0] < h) & (q[:, 2] < h)) | \
               ((q[:, 0] < h) & (q[:, 1] < h))
    r = s / 2
    segs = periodic_segments(shape, r)
    inside = np.zeros(len(pts), bool)
    for p0, p1 in segs:
        d = p1 - p0; L2 = d @ d
        t = np.clip(((pts - p0) @ d) / L2, 0, 1)
        proj = p0 + t[:, None] * d
        inside |= np.sum((pts - proj) ** 2, axis=1) < r * r
    return inside


def f_monte_carlo(shape, s, n=2 ** 18, seed=0):
    """f ~ m/n: Монте-Карло (последовательность Соболя - быстрее сходится, чем random)."""
    pts = qmc.Sobol(3, seed=seed).random(n)
    m = occupancy(shape, s, pts).sum()
    return m / n


# ----------------------------------------------------------------------------
# 4. Технологичность: минимальный просвет (горло поры) для стока смолы
# ----------------------------------------------------------------------------
def pore_throat(shape, s, n=48):
    """Диаметр максимальной сферы, способной пройти сквозь воздушный каркас
    (в долях a). Определяется по перколяции карты расстояний воздуха."""
    g = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    occ = occupancy(shape, s, pts).reshape(n, n, n)
    air = ~occ
    if not air.any():
        return 0.0
    tile = np.tile(air, (3, 3, 3))
    edt = distance_transform_edt(tile)
    lo, hi = n // 2, n * 5 // 2
    core = edt[lo:hi, lo:hi, lo:hi]

    def percolates(t):
        lab, k = label(core >= t)
        if k == 0:
            return False
        for ax in range(3):
            a0 = np.take(lab, 0, axis=ax); a1 = np.take(lab, -1, axis=ax)
            if set(np.unique(a0)) & set(np.unique(a1)) - {0}:
                return True
        return False

    tl, th = 0.0, float(core.max())
    for _ in range(14):
        tm = (tl + th) / 2
        if percolates(tm):
            tl = tm
        else:
            th = tm
    return 2 * tl / n          # диаметр просвета / a


# ----------------------------------------------------------------------------
# 5. Оптимизация размера: минимальное a под ограничения принтера
# ----------------------------------------------------------------------------
def optimise(shape, f, d_min=0.4, gap_min=1.0, a_req=None, z_step=Z_STEP, seg=SEG_DEFAULT, refine=True):
    if is_voxel(shape):
        f = float(voxel_array(shape).mean())
    s = solve_s(shape, f, seg, refine=refine)
    g = pore_throat(shape, s)
    feat = feature_ratio(shape, s)
    a_strut = d_min / feat                    # из толщины стойки/стенки
    closed = g < 1.5 / 48               # просвет не разрешается -> поры практически замкнуты
    a_gap = float("inf") if closed else gap_min / g     # из просвета
    a_min = max(a_strut, a_gap)
    if closed:
        a_rec = float("nan")
    else:
        steps = math.ceil(a_min / (2 * z_step) - 1e-9)  # кратно 0.1 мм (2 слоя)
        a_rec = steps * 2 * z_step
    a = a_req if a_req else a_rec
    return dict(shape=shape, f=f, s=s, strut=feat * a, gap=g * a, s_over_a=s, feat_over_a=feat, gap_over_a=g,
                a_min=a_min, a_rec=a_rec, a=a,
                limited_by="стойка/стенка" if a_strut >= a_gap else "просвет (сток смолы)",
                closed=closed,
                ok=(not closed and feat * a >= d_min - 1e-9 and g * a >= gap_min - 1e-9))


def a_max_effective_medium(freq_ghz, eps_max, k=10.0):
    """Верхняя граница a из условия a <= lambda/(k*sqrt(eps)); k=10 - классика."""
    lam = 299.792458 / freq_ghz     # мм в вакууме
    return lam / (k * math.sqrt(eps_max))


# ----------------------------------------------------------------------------
# 6a. Волноводы, эффективная ε, четвертьволновая толщина
# ----------------------------------------------------------------------------
# EIA-прямоугольные волноводы: имя -> (a, b, f_min, f_max): размеры внутреннего сечения, мм; рабочий диапазон, ГГц
WAVEGUIDES = {
    "WR-650": (165.100, 82.550, 1.12, 1.70), "WR-430": (109.220, 54.610, 1.70, 2.60),
    "WR-340": (86.360, 43.180, 2.20, 3.30), "WR-284": (72.136, 34.036, 2.60, 3.95),
    "WR-229": (58.166, 29.083, 3.30, 4.90), "WR-187": (47.549, 22.149, 3.95, 5.85),
    "WR-159": (40.386, 20.193, 4.90, 7.05), "WR-137": (34.849, 15.799, 5.85, 8.20),
    "WR-112": (28.499, 12.624, 7.05, 10.00), "WR-90": (22.860, 10.160, 8.20, 12.40),
    "WR-75": (19.050, 9.525, 10.00, 15.00), "WR-62": (15.799, 7.899, 12.40, 18.00),
    "WR-51": (12.954, 6.477, 15.00, 22.00), "WR-42": (10.668, 4.318, 18.00, 26.50),
    "WR-34": (8.636, 4.318, 22.00, 33.00), "WR-28": (7.112, 3.556, 26.50, 40.00),
    "WR-22": (5.689, 2.845, 33.00, 50.00), "WR-19": (4.775, 2.388, 40.00, 60.00),
    "WR-15": (3.759, 1.880, 50.00, 75.00), "WR-12": (3.099, 1.549, 60.00, 90.00),
    "WR-10": (2.540, 1.270, 75.00, 110.00),
}
EPS_RULES = {"bruggeman": "Бруггеман", "mg_solid": "Максвелл Гарнетт (материал - включения)",
             "mg_air": "Максвелл Гарнетт (воздух - включения)"}


def eps_effective(f, eps, rule="bruggeman"):
    """Грубая оценка эффективной ε структуры (материал eps, доля f, остальное - воздух).
    Это формула смешения, не расчёт реальной геометрии - для первого приближения.
    eps может быть комплексной (потери): ε' - j ε'' (зависимость exp(j w t))."""
    import cmath
    cplx = isinstance(eps, complex)
    if rule == "mg_solid":
        e = 1 + 3 * f * (eps - 1) / ((eps + 2) - f * (eps - 1))
    elif rule == "mg_air":
        p = 1 - f
        e = eps + 3 * p * eps * (1 - eps) / ((1 + 2 * eps) - p * (1 - eps))
    else:
        B = (1 - f) * (2 - eps) + f * (2 * eps - 1)
        r = cmath.sqrt(B * B + 8 * eps)
        r1, r2 = (B + r) / 4, (B - r) / 4
        e = r1 if r1.real >= r2.real else r2
    return e if cplx else (e.real if isinstance(e, complex) else e)


def f_for_eps(eps_target, eps, rule="bruggeman"):
    """Обратная задача: доля f, дающая заданную (вещественную) эффективную ε' (по формуле смешения)."""
    eps_r = eps.real if isinstance(eps, complex) else eps
    lo_e, hi_e = 1.0, eps_effective(1.0, eps_r, rule)
    t = min(max(eps_target, lo_e), hi_e)
    return brentq(lambda f: eps_effective(f, eps_r, rule) - t, 0.0, 1.0, xtol=1e-6)


def quarter_wave_mm(f_ghz, eps_eff):
    """Толщина четверть длины волны (свободное пространство, без поправки на волновод) в материале."""
    return 299.792458 / (4 * f_ghz * math.sqrt(eps_eff))


def directional_E(C, theta_deg, plane="100"):
    """Модуль Юнга E(направление) из тензора жёсткости C (6x6) в плоскости (001) либо (110)."""
    S = np.linalg.inv(C)
    th = np.radians(np.asarray(theta_deg, float))
    if plane == "100":
        n = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=1)
    else:
        n = np.stack([np.cos(th) / math.sqrt(2), np.cos(th) / math.sqrt(2), np.sin(th)], axis=1)
    a = np.stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 2] ** 2, n[:, 1] * n[:, 2],
                  n[:, 0] * n[:, 2], n[:, 0] * n[:, 1]], axis=1)
    return 1.0 / np.einsum("ni,ij,nj->n", a, S, a)


def mc_convergence(shape, s, kmax=18, seed=0):
    """Сходимость f по Монте-Карло: (N, f_N) для N = 2^8 ... 2^kmax точек Соболя."""
    pts = qmc.Sobol(3, seed=seed).random(2 ** kmax)
    occ = occupancy(shape, s, pts)
    cs = np.cumsum(occ)
    ns = np.array([2 ** k for k in range(8, kmax + 1)])
    return ns, cs[ns - 1] / ns


# ----------------------------------------------------------------------------
# 6. Экспорт
# ----------------------------------------------------------------------------
def to_trimesh(man):
    import trimesh
    me = man.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(me.vert_properties)[:, :3],
                           faces=np.asarray(me.tri_verts), process=True)


def build_sample(shape, s, a, dims, mode="clip", seg=SEG_DEFAULT):
    """Структура, заполняющая образец W x H x T (мм) - например, сечение волновода и толщина.
    mode="clip"   : ячейки кубические размера a, массив обрезается точно по размерам образца
                    (на границах остаются неполные ячейки);
    mode="stretch": число ячеек по каждой оси округляется (n=round(размер/a)), ячейка слегка
                    растягивается до размер/n - образец заполнен целыми ячейками без обрезки
                    (доля f сохраняется, но стойки становятся слегка эллиптичными).
    Возвращает (Manifold, info)."""
    W, H, T = dims
    dims = np.array(dims, float)
    if mode == "stretch":
        n = np.maximum(1, np.round(dims / a)).astype(int)
        ax_ = dims / n
        cell = build_cell(shape, s, 1.0, seg).scale(tuple(ax_))
        step = ax_
    else:
        n = np.ceil(dims / a - 1e-9).astype(int)
        ax_ = np.array([a, a, a])
        cell = build_cell(shape, s, a, seg)
        step = ax_
    copies = [cell.translate((i * step[0], j * step[1], k * step[2]))
              for i in range(n[0]) for j in range(n[1]) for k in range(n[2])]
    body = mf.Manifold.batch_boolean(copies, mf.OpType.Add) if len(copies) > 1 else copies[0]
    if mode != "stretch":
        body = body ^ mf.Manifold.cube(tuple(dims))
    info = dict(n=tuple(int(x) for x in n), a_axes=tuple(float(x) for x in ax_),
                f_sample=body.volume() / float(np.prod(dims)),
                dev=float(np.max(np.abs(ax_ / a - 1)) * 100) if mode == "stretch" else 0.0,
                n_cells=int(np.prod(n)))
    return body, info


def tile_cells(cell, n, a):
    return mf.Manifold.batch_boolean(
        [cell.translate((i * a, j * a, k * a)) for i in range(n) for j in range(n)
         for k in range(n)], mf.OpType.Add)


def save_preview(man, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    tm = to_trimesh(man)
    fig = plt.figure(figsize=(5, 5)); ax = fig.add_subplot(111, projection="3d")
    tri = tm.vertices[tm.faces]
    nrm = tm.face_normals; shade = 0.55 + 0.45 * np.clip(nrm @ np.array([0.4, -0.5, 0.75]), 0, 1)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=plt.cm.Blues(shade * 0.8),
                                         edgecolor="none"))
    lo, hi = tm.bounds; ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo); ax.set_title(title, fontsize=9); ax.set_axis_off()
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)


def save_mc_voxels(shape, s, path, n=22):
    """Рис. типа 'Рис. 3' из документа: воксели в местах попадания точек Монте-Карло."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    vox = occupancy(shape, s, pts).reshape(n, n, n)
    fig = plt.figure(figsize=(5, 5)); ax = fig.add_subplot(111, projection="3d")
    ax.voxels(vox, facecolors=(0.2, 0.45, 0.8, 0.85), edgecolor=(0, 0, 0, 0.15))
    ax.set_axis_off(); ax.set_box_aspect((1, 1, 1))
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)


# --- 8. Механика: конечно-элементная гомогенизация (периодическая вокселная сетка hex8) ---
def _hex8_B(xi, eta, zeta, h=1.0):
    """B-матрица (6x24) и dN/dx для hex8 в точке (xi,eta,zeta), узлы в порядке _NODES."""
    sg = np.array(_NODES, float) * 2 - 1                    # знаки узлов (-1/+1)
    dN = np.zeros((3, 8))
    dN[0] = sg[:, 0] * (1 + sg[:, 1] * eta) * (1 + sg[:, 2] * zeta) / 8
    dN[1] = sg[:, 1] * (1 + sg[:, 0] * xi) * (1 + sg[:, 2] * zeta) / 8
    dN[2] = sg[:, 2] * (1 + sg[:, 0] * xi) * (1 + sg[:, 1] * eta) / 8
    dN *= 2.0 / h
    B = np.zeros((6, 24))
    for a in range(8):
        bx, by, bz = dN[:, a]
        c = 3 * a
        B[0, c] = bx; B[1, c + 1] = by; B[2, c + 2] = bz
        B[3, c + 1] = bz; B[3, c + 2] = by
        B[4, c] = bz; B[4, c + 2] = bx
        B[5, c] = by; B[5, c + 1] = bx
    return B


_NODES = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def _iso_C(E, nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu)); mu = E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam; C[range(3), range(3)] += 2 * mu; C[range(3, 6), range(3, 6)] = mu
    return C


def _density_grid(shape, s, n, sub=4):
    """Доля материала в каждом из n^3 вокселей (суперсэмплинг sub^3 точек)."""
    g = (np.arange(n * sub) + 0.5) / (n * sub)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    occ = occupancy(shape, s, np.c_[X.ravel(), Y.ravel(), Z.ravel()]).reshape(n * sub, n * sub, n * sub)
    return occ.reshape(n, sub, n, sub, n, sub).mean(axis=(1, 3, 5)).ravel()


def homogenize(shape, s, n=16, nu=0.35, void_cut=0.03, fields=False):
    """Эффективная жёсткость и оценка прочности структуры (модуль материала = 1).
    Периодическая КЭ-гомогенизация на вокселной сетке hex8 (n^3 элементов); жёсткость
    элемента ~ его доле материала (пустые элементы < void_cut исключаются из расчёта).
    Возвращает dict: E (Ex,Ey,Ez)/Es, G (Gyz,Gxz,Gxy)/Es, C (6x6), strength - отношение
    макронапряжения первой текучести (по 99-му перцентилю von Mises в материале) к пределу
    текучести материала при одноосной нагрузке вдоль оси. Это инженерная ОЦЕНКА:
    ступенчатая сетка завышает концентрации напряжений и занижает жёсткость на ~5-15 %."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu
    if is_voxel(shape):                                  # сетка КЭ кратна воксельной - плотности точные 0/1
        n0 = voxel_array(shape).shape[0]
        n = n0 * max(1, int(round(n / n0)))
    dens = _density_grid(shape, s, n)
    nel = n ** 3
    C0 = _iso_C(1.0, nu)
    gp = 1 / math.sqrt(3)
    Ke0 = np.zeros((24, 24))
    for xi in (-gp, gp):
        for eta in (-gp, gp):
            for ze in (-gp, gp):
                B = _hex8_B(xi, eta, ze)
                Ke0 += B.T @ C0 @ B * 0.125                    # det J = (1/2)^3
    Bc = _hex8_B(0, 0, 0)
    I, J, K = np.meshgrid(*(np.arange(n),) * 3, indexing="ij")
    I, J, K = I.ravel(), J.ravel(), K.ravel()
    nodes_all = np.stack([(I + di) % n + n * ((J + dj) % n + n * ((K + dk) % n))
                          for di, dj, dk in _NODES], axis=1)
    kept = dens >= void_cut
    Ee = dens[kept]
    nk = int(kept.sum())
    uniq, inv = np.unique(nodes_all[kept], return_inverse=True)
    nodes = inv.reshape(nk, 8)
    nn = len(uniq)
    # связность: плавающие куски дали бы вырожденную матрицу
    rr = np.repeat(np.arange(nk), 8)
    from scipy.sparse import csr_matrix
    A = csr_matrix((np.ones(nk * 8), (rr, nodes.ravel())), shape=(nk, nn))
    ncomp, _ = connected_components((A @ A.T).tocsr() > 0, directed=False)
    if ncomp > 1:      # малая жёсткость в пустоте, чтобы связать все куски
        kept = np.ones(nel, bool)
        Ee = np.maximum(dens, 1e-6)
        nodes = nodes_all
        nn = n ** 3
        nk = nel
        uniq = np.arange(nn)
    edof = (3 * nodes[:, :, None] + np.arange(3)).reshape(nk, 24)
    ndof = 3 * nn
    loc = (np.array(_NODES, float) - 0.5)
    chi0 = np.zeros((24, 6))
    for i in range(6):
        eps = np.zeros((3, 3))
        if i < 3:
            eps[i, i] = 1
        else:
            a_, b_ = {3: (1, 2), 4: (0, 2), 5: (0, 1)}[i]
            eps[a_, b_] = eps[b_, a_] = 0.5
        chi0[:, i] = (loc @ eps.T).ravel()
    rows = np.repeat(edof, 24, axis=1).ravel()
    cols = np.tile(edof, (1, 24)).ravel()
    vals = (Ee[:, None] * Ke0.ravel()[None, :]).ravel()
    Kg = coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsc()
    fe = Ke0 @ chi0
    F = np.zeros((ndof, 6))
    for i in range(6):
        F[:, i] = np.bincount(edof.ravel(), weights=(Ee[:, None] * fe[None, :, i]).ravel(), minlength=ndof)
    free = np.arange(3, ndof)
    lu = splu(Kg[free][:, free].tocsc())
    U = np.zeros((ndof, 6))
    U[free] = lu.solve(F[free])
    d = chi0[None, :, :] - U[edof]                                 # (nk,24,6)
    Cm = np.zeros((6, 6))
    for i in range(6):
        Kd = d[:, :, i] @ Ke0
        for j in range(i, 6):
            Cm[i, j] = Cm[j, i] = np.sum(Ee * np.einsum("ek,ek->e", Kd, d[:, :, j]))
    Cm /= nel
    S = np.linalg.inv(Cm)
    E = tuple(float(1.0 / S[i, i]) for i in range(3))
    Gs = tuple(float(1.0 / S[i, i]) for i in range(3, 6))
    strength = {}
    mat = Ee > 0.5                                                  # напряжения считаем в "материале"
    for ax_i, name in enumerate("xyz"):
        coef = np.einsum("ekj,j->ek", d, S[:, ax_i])
        eps_el = coef @ Bc.T
        sig = eps_el @ C0.T                                         # напряжение в материале (E=1)
        sx, sy, sz, tyz, txz, txy = sig.T
        vm = np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                     + 3 * (tyz ** 2 + txz ** 2 + txy ** 2))
        strength[name] = float(1.0 / np.percentile(vm[mat], 99))
        if fields and name == "x":
            full = np.full(nel, np.nan)
            full[np.where(kept)[0][mat]] = vm[mat] * strength["x"]      # 1 = текучесть при макронапряжении strength["x"]
            vm_x = full.reshape(n, n, n)
    out = dict(E=E, G=Gs, C=Cm, strength=strength, f_voxel=float(dens.mean()), n=n)
    if fields:
        out["vm_x"] = vm_x
        out["dens"] = dens.reshape(n, n, n)
    return out


def mech_summary(shape, f, s=None, n=16, E_s=2000.0, sigma_s=50.0, nu=0.35, seg=SEG_DEFAULT):
    """Для заданной f: относительная жёсткость/прочность и физические значения (E_s в МПа,
    sigma_s в МПа). Возвращает dict."""
    if s is None:
        s = solve_s(shape, f, seg)
    h = homogenize(shape, s, n=n, nu=nu)
    Eavg = float(np.mean(h["E"])); Emin = float(min(h["E"]))
    st = float(min(h["strength"].values()))
    return dict(shape=shape, f=f, s=s, E_rel=Eavg, E_rel_min=Emin, E_aniso=max(h["E"]) / Emin,
                E_over_f=Emin / f, strength_rel=st, E_MPa=Emin * E_s, sigma_MPa=st * sigma_s,
                spec_stiff=Emin / f, hom=h)


def mech_text(m, E_s, sigma_s):
    """Текстовый блок механической оценки (список строк)."""
    h = m["hom"]
    L_ = []
    L_.append(f"МЕХАНИКА (КЭ-гомогенизация, сетка {h['n']}^3; E_s = {E_s:g} МПа, sigma_s = {sigma_s:g} МПа)")
    L_.append(f"E_эфф вдоль осей x,y,z : " + ", ".join(f"{e * E_s:.0f}" for e in h["E"]) +
              f" МПа   ({min(h['E']) * 100:.1f} % от E материала; анизотропия {m['E_aniso']:.2f})")
    L_.append(f"G_эфф (yz,xz,xy)       : " + ", ".join(f"{g * E_s / (1) :.0f}" for g in h["G"]) + " МПа")
    L_.append(f"Эффективность E/f      : {m['E_over_f']:.3f}   (1.0 - предел «параллельной» схемы Фойгта)")
    L_.append(f"Прочность (1-я текучесть) вдоль осей: "
              + ", ".join(f"{h['strength'][k] * sigma_s:.1f}" for k in 'xyz') +
              f" МПа   ({m['strength_rel'] * 100:.1f} % от sigma_s)")
    L_.append("Это инженерная оценка: линейный расчёт на ступенчатой сетке, не учитывает анизотропию")
    L_.append("слоёв, дефекты печати и пост-отверждение; реальная прочность обычно ниже - проверьте")
    L_.append("на образцах (напр. сжатие кубиков 10-15 мм).")
    return L_


def compare_shapes(f, E_s=2000.0, sigma_s=50.0, n=16, d_min=0.4, gap_min=1.0, nu=0.35,
                   shapes=SHAPES, seg=32):
    """Сравнение всех форм по жёсткости/прочности при одной f + технологичность."""
    rows = []
    for sh in shapes:
        sv = solve_s(sh, f, seg, refine=False, npts=2 ** 16)
        m = mech_summary(sh, f, s=sv, n=n, E_s=E_s, sigma_s=sigma_s, nu=nu)
        g = pore_throat(sh, sv)
        feat = feature_ratio(sh, sv)                  # реальный размер стойки/стенки, а не параметр формы
        closed = g < 1.5 / 48 or feat < 1e-4
        a_min = float("nan") if closed else max(d_min / feat, gap_min / g)
        rows.append(dict(shape=sh, E_rel=m["E_rel_min"], E_MPa=m["E_MPa"], eff=m["E_over_f"],
                         strength=m["strength_rel"], sigma_MPa=m["sigma_MPa"], G=min(m["hom"]["G"]),
                         a_min=a_min, closed=closed))
    return rows


def compare_text(rows, f, E_s, sigma_s):
    out = [f"СРАВНЕНИЕ ФОРМ при f = {f * 100:.0f} %  (E_s = {E_s:g} МПа, sigma_s = {sigma_s:g} МПа)", "",
           f"{'форма':<22}{'E_эфф,МПа':>10}{'E/f':>7}{'σ_эфф,МПа':>11}{'G,МПа':>8}{'a_мин,мм':>10}"]
    for r in sorted(rows, key=lambda r: -r["E_rel"]):
        am = "замкнуты" if r["closed"] else f"{r['a_min']:.2f}"
        out.append(f"{SHAPE_RU[r['shape']]:<22}{r['E_MPa']:>10.0f}{r['eff']:>7.2f}{r['sigma_MPa']:>11.1f}"
                   f"{r['G'] * E_s:>8.0f}{am:>10}")
    ok = [r for r in rows if not r["closed"]]
    if ok:
        b = max(ok, key=lambda r: r["E_rel"])
        bs = max(ok, key=lambda r: r["strength"])
        out += ["", f"Самая жёсткая из печатаемых : {SHAPE_RU[b['shape']]}",
                f"Самая прочная из печатаемых : {SHAPE_RU[bs['shape']]}"]
    srt = sorted(ok, key=lambda r: -r["E_rel"])
    if len(srt) > 1 and srt[1]["E_rel"] > 0.92 * srt[0]["E_rel"]:
        out.append(f"Разница между «{SHAPE_RU[srt[0]['shape']]}» и «{SHAPE_RU[srt[1]['shape']]}» в пределах "
                   "точности оценки (~5-10 %) - выбирайте по технологичности.")
    out.append("Оценка приближённая (сетка 16^3, линейный расчёт); реальные образцы проверьте испытанием.")
    return out


def f_for_stiffness(shape, E_target_MPa, E_s=2000.0, n=16, nu=0.35, seg=32):
    """Минимальная f, при которой E_эфф (по наименьшей оси) >= E_target. None, если недостижимо."""
    tgt = E_target_MPa / E_s
    if not 0 < tgt < 1:
        return None

    def g(f):
        sv = solve_s(shape, f, seg, refine=False)
        return min(homogenize(shape, sv, n=n, nu=nu)["E"]) - tgt
    lo, hi = 0.05, 0.95
    if g(hi) < 0:
        return None
    if g(lo) > 0:
        return lo
    return brentq(g, lo, hi, xtol=0.004)


def curve_point(shape, f, n_mech=12, nu=0.35):
    """Одна точка для графиков: размеры в долях a, просвет, (опционально) жёсткость/прочность."""
    sv = solve_s(shape, f, refine=False, npts=2 ** 16)
    feat = feature_ratio(shape, sv)
    g = pore_throat(shape, sv)
    d = dict(shape=shape, f=f, s=sv, feat=feat, gap=g, closed=g < 1.5 / 48)
    if n_mech:
        h = homogenize(shape, sv, n=n_mech, nu=nu)
        d.update(E=min(h["E"]), G=min(h["G"]), strength=min(h["strength"].values()),
                 eff=min(h["E"]) / f)
    return d


def export_3mf(tm, path, name="lattice"):
    """Запись меша (trimesh) в 3MF (единицы - мм) без внешних зависимостей."""
    import zipfile
    v = np.asarray(tm.vertices); f = np.asarray(tm.faces)
    vx = "".join(f'<vertex x="{x:.5f}" y="{y:.5f}" z="{z:.5f}"/>' for x, y, z in v)
    tx = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
    model = ('<?xml version="1.0" encoding="UTF-8"?>'
             '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources><object id="1" type="model" name="{name}"><mesh><vertices>{vx}</vertices>'
             f'<triangles>{tx}</triangles></mesh></object></resources>'
             '<build><item objectid="1"/></build></model>')
    ct = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)


# ----------------------------------------------------------------------------
# 7. CLI
# ----------------------------------------------------------------------------
def run_sweep(args):
    fs = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    rows = []
    print(f"{'форма':<10}{'f,%':>5}{'s=D/a':>8}{'просвет/a':>11}{'a_мин,мм':>10}{'a_рек,мм':>10}  лимит")
    for sh in SHAPES:
        for fp in fs:
            r = optimise(sh, fp / 100, args.dmin, args.gapmin, seg=min(args.seg, 32))
            rows.append(r)
            if r["closed"]:
                print(f"{sh:<10}{fp:>5}{r['s']:>8.3f}{r['gap_over_a']:>11.3f}{'--':>10}{'--':>10}  поры замкнуты (смола не стечёт)")
            else:
                print(f"{sh:<10}{fp:>5}{r['s']:>8.3f}{r['gap_over_a']:>11.3f}"
                      f"{r['a_min']:>10.2f}{r['a_rec']:>10.2f}  {r['limited_by']}")
    out = os.path.join(args.out, "sweep.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["shape", "f", "s=D/a (w/a)", "gap/a", "a_min_mm", "a_rec_mm", "limited_by"])
        for r in rows:
            w.writerow([r["shape"], r["f"], f"{r['s']:.4f}", f"{r['gap_over_a']:.4f}",
                        "" if r["closed"] else f"{r['a_min']:.3f}",
                        "" if r["closed"] else f"{r['a_rec']:.2f}",
                        "поры замкнуты" if r["closed"] else r["limited_by"]])
    print("->", out)


def run_batch(args):
    """Пакетная генерация: все комбинации форм и долей -> STL + batch_summary.csv.
    --a задан            : один и тот же a для всех образцов (проверяются ограничения);
    --common-a           : общий a = максимум из рекомендуемых для всей серии (удобно для
                           сравнения образцов при одинаковом периоде);
    иначе                : для каждого образца свой минимальный допустимый a."""
    shapes = [x.strip() for x in args.shapes.split(",") if x.strip()]
    for sh in shapes:
        if sh not in SHAPES:
            sys.exit(f"Неизвестная форма: {sh}. Допустимо: {', '.join(SHAPES)}")
    fs = [float(x) / 100 if float(x) > 1 else float(x) for x in args.fs.split(",")]
    if any(not 0.01 <= f <= 0.99 for f in fs):
        sys.exit("Все f должны быть в диапазоне 1..99 %")

    # 1) расчёт параметров всех образцов
    plan = []
    for sh in shapes:
        for f in fs:
            plan.append(optimise(sh, f, args.dmin, args.gapmin, a_req=args.a, seg=args.seg))
    ok_plan = [r for r in plan if not r["closed"]]
    common = None
    if args.common_a and not args.a:
        common = max(r["a_rec"] for r in ok_plan)
        plan = [optimise(r["shape"], r["f"], args.dmin, args.gapmin, a_req=common, seg=args.seg)
                for r in plan]
        print(f"Общий размер ячейки серии: a = {common:.2f} мм")

    # 2) генерация
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for r in plan:
        sh, f, a, s_ = r["shape"], r["f"], r["a"], r["s"]
        tag = f"{sh}_f{int(round(f * 100)):02d}_a{a:.2f}mm"
        if r["closed"] and not args.a:
            print(f"[пропуск] {tag}: поры замкнуты, автоподбор a невозможен")
            rows.append([sh, f"{f*100:.1f}", "", "", "", "", "", "поры замкнуты", ""])
            continue
        cell = build_cell(sh, s_, a, args.seg)
        f_mesh = cell.volume() / a ** 3
        to_trimesh(cell).export(os.path.join(args.out, tag + ".stl"))
        if args.tile:
            to_trimesh(tile_cells(cell, args.tile, a)).export(
                os.path.join(args.out, f"{tag}_tile{args.tile}.stl"))
        if args.previews:
            save_preview(cell, os.path.join(args.out, tag + "_preview.png"),
                         f"{SHAPE_RU[sh]}, f={f*100:.0f}%, a={a:.2f} мм")
        warn = "" if r["ok"] else "не проходит ограничения (dmin/gapmin)"
        if args.freq and a > a_max_effective_medium(args.freq, args.eps):
            warn = (warn + "; " if warn else "") + f"a > lambda/10 на {args.freq} ГГц"
        print(f"{tag}: D/w={r['strut']:.3f} мм, просвет={r['gap']:.2f} мм, "
              f"f_STL={f_mesh*100:.2f}% {('[' + warn + ']') if warn else ''}")
        rows.append([sh, f"{f*100:.1f}", f"{a:.3f}", f"{r['strut']:.3f}", f"{r['gap']:.3f}",
                     f"{f_mesh*100:.3f}", f"{s_:.4f}", warn or "ok", tag + ".stl"])

    out = os.path.join(args.out, "batch_summary.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["shape", "f_target_%", "a_mm", "strut_D_or_w_mm", "gap_mm",
                    "f_STL_%", "s=D/a", "status", "file"])
        w.writerows(rows)
    print("->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", choices=SHAPES)
    ap.add_argument("--f", type=float, help="объёмная доля материала: 0.01..0.99 либо 1..99 (%%)")
    ap.add_argument("--a", type=float, help="размер ячейки, мм")
    ap.add_argument("--auto", action="store_true", help="подобрать минимальное допустимое a")
    ap.add_argument("--dmin", type=float, default=0.4, help="мин. толщина стойки, мм (по умолч. 0.4)")
    ap.add_argument("--gapmin", type=float, default=1.0, help="мин. просвет для стока смолы, мм (1.0)")
    ap.add_argument("--tile", type=int, default=0, help="дополнительно сохранить массив NxNxN ячеек")
    ap.add_argument("--seg", type=int, default=SEG_DEFAULT, help="сегментов окружности в STL")
    ap.add_argument("--mc", type=int, default=2 ** 18, help="число точек Монте-Карло для проверки")
    ap.add_argument("--freq", type=float, help="ГГц: проверить условие эффективной среды a<lambda/10")
    ap.add_argument("--eps", type=float, default=3.0, help="eps материала для --freq")
    ap.add_argument("--out", default=".", help="папка вывода")
    ap.add_argument("--sample", help="размеры образца W,H,T в мм (напр. 22.86,10.16,10): "
                                      "заполнить его структурой")
    ap.add_argument("--wg", choices=sorted(WAVEGUIDES), help="стандартный волновод: сечение образца a x b")
    ap.add_argument("--quarter", action="store_true",
                    help="с --wg: толщина образца = lambda/4 в материале (на частоте --freq или центре диапазона), "
                         "округлённая до целого числа ячеек; ε смолы из --eps")
    ap.add_argument("--rule", choices=sorted(EPS_RULES), default="bruggeman",
                    help="формула смешения для эффективной ε")
    ap.add_argument("--fit", choices=("clip", "stretch"), default="clip",
                    help="для --sample: clip - обрезка массива по размерам; "
                         "stretch - целое число ячеек, ячейка слегка растягивается")
    ap.add_argument("--mech", action="store_true", help="оценить жёсткость и прочность структуры (КЭ)")
    ap.add_argument("--compare", action="store_true",
                    help="сравнить все формы по прочности при заданной --f")
    ap.add_argument("--need-E", type=float, help="требуемая жёсткость E_эфф, МПа: найти минимальную f")
    ap.add_argument("--Es", type=float, default=2000.0, help="модуль упругости материала, МПа")
    ap.add_argument("--sigma", type=float, default=50.0, help="предел текучести/прочности материала, МПа")
    ap.add_argument("--nu", type=float, default=0.35, help="коэффициент Пуассона")
    ap.add_argument("--mech-n", type=int, default=16, help="сетка КЭ n^3 (12 быстро, 16 норма, 24 точно)")
    ap.add_argument("--sweep", action="store_true", help="таблица для всех форм, f=10..90%%")
    ap.add_argument("--batch", action="store_true",
                    help="пакетная генерация: все комбинации --shapes x --fs")
    ap.add_argument("--shapes", default=",".join(SHAPES),
                    help="для --batch: формы через запятую (по умолч. все)")
    ap.add_argument("--fs", default="20,30,40,50,60",
                    help="для --batch: доли f в %% через запятую, напр. 20,30,40,50,60")
    ap.add_argument("--common-a", action="store_true",
                    help="для --batch: общий a для серии = максимум из рекомендуемых")
    ap.add_argument("--previews", action="store_true", help="для --batch: сохранять PNG-превью")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.sweep:
        return run_sweep(args)
    if args.batch:
        return run_batch(args)
    if args.need_E is not None:
        if not args.shape:
            ap.error("для --need-E нужен --shape")
        fr = f_for_stiffness(args.shape, args.need_E, args.Es, args.mech_n, args.nu)
        if fr is None:
            sys.exit("Требуемая жёсткость недостижима для этой формы (даже при f=95 %).")
        print(f"{SHAPE_RU[args.shape]}: для E_эфф >= {args.need_E:g} МПа нужна f >= {fr * 100:.1f} %")
        return
    if args.compare:
        if args.f is None:
            ap.error("для --compare нужен --f")
        ff = args.f / 100 if args.f > 1 else args.f
        rows = compare_shapes(ff, args.Es, args.sigma, args.mech_n, args.dmin, args.gapmin, args.nu)
        print("\n".join(compare_text(rows, ff, args.Es, args.sigma)))
        return
    if not args.shape or args.f is None:
        ap.error("нужны --shape и --f (или --sweep)")
    f = args.f / 100 if args.f > 1 else args.f
    if not 0.01 <= f <= 0.99:
        ap.error("f должно быть в диапазоне 1..99 %")

    if args.auto or not args.a:
        r = optimise(args.shape, f, args.dmin, args.gapmin, seg=args.seg)
    else:
        r = optimise(args.shape, f, args.dmin, args.gapmin, a_req=args.a, seg=args.seg)
    if r["closed"] and not args.a:
        sys.exit("При такой f воздушные поры замкнуты (смола не стечёт) - автоподбор a невозможен. "
                 "Уменьшите f или задайте --a вручную и предусмотрите дренажные отверстия.")
    a, s = r["a"], r["s"]

    cell = build_cell(args.shape, s, a, args.seg)
    f_mesh = cell.volume() / a ** 3
    f_mc = f_monte_carlo(args.shape, s, args.mc)
    f_an = f_analytic(args.shape, s)

    tag = f"{args.shape}_f{int(round(f * 100)):02d}_a{a:.2f}mm"
    stl = os.path.join(args.out, tag + ".stl")
    to_trimesh(cell).export(stl)
    save_preview(cell, os.path.join(args.out, tag + "_preview.png"),
                 f"{SHAPE_RU[args.shape]}, f={f*100:.0f}%, a={a:.2f} мм")
    save_mc_voxels(args.shape, s, os.path.join(args.out, tag + "_mc_voxels.png"))
    if args.tile:
        to_trimesh(tile_cells(cell, args.tile, a)).export(
            os.path.join(args.out, f"{tag}_tile{args.tile}.stl"))

    print(f"Форма            : {SHAPE_RU[args.shape]}")
    print(f"Заданная f       : {f*100:.2f} %")
    print(f"Размер ячейки a  : {a:.3f} мм  (a_min={r['a_min']:.3f}, рек. кратно 0.1 мм = {r['a_rec']:.2f})")
    print(f"Параметр s       : {s:.4f} -> {feature_label(args.shape)} = {r['strut']:.3f} мм")
    print(f"Просвет (горло)  : {r['gap']:.3f} мм (приближённо, разрешение a/48)")
    print(f"f по мешу (STL)  : {f_mesh*100:.3f} %")
    print(f"f Монте-Карло    : {f_mc*100:.3f} %  (n={args.mc})")
    if f_an is not None:
        print(f"f аналитическая  : {f_an*100:.3f} %" + ("" if args.shape != "cross_cyl" or s <= 1 else "  (формула верна только при D<=a)"))
    print(f"Лимитирует       : {r['limited_by']}")
    if r["closed"]:
        print("ВНИМАНИЕ: воздушные поры практически замкнуты - нужны дренажные отверстия.")
    elif not r["ok"]:
        print(f"ВНИМАНИЕ: при a={a:.2f} мм стойка={r['strut']:.2f} мм, просвет={r['gap']:.2f} мм "
              f"- не проходят ограничения (dmin={args.dmin}, gapmin={args.gapmin}). Увеличьте a до {r['a_rec']:.2f} мм.")
    if args.freq:
        am = a_max_effective_medium(args.freq, args.eps)
        print(f"Эфф. среда       : при {args.freq} ГГц, eps={args.eps}: a <= lambda/10 = {am:.2f} мм"
              + ("  <-- ПРЕВЫШЕНО" if a > am else ""))
    print("Файл             :", stl)
    if args.mech:
        m = mech_summary(args.shape, f, s=s, n=args.mech_n, E_s=args.Es, sigma_s=args.sigma, nu=args.nu)
        print("\n".join(mech_text(m, args.Es, args.sigma)))
    if args.sample or args.wg:
        if args.wg:
            wa, wb, fmin, fmax = WAVEGUIDES[args.wg]
            if args.quarter:
                f0 = args.freq or (fmin + fmax) / 2
                ee = eps_effective(f, args.eps, args.rule)
                tq = quarter_wave_mm(f0, ee)
                nT = max(1, round(tq / a))
                dims = (wa, wb, nT * a)
                print(f"Волновод {args.wg}: {wa} x {wb} мм; f0 = {f0:g} ГГц, eps_эфф = {ee:.3f} ({EPS_RULES[args.rule]}); "
                      f"lambda/4 = {tq:.2f} мм -> {nT} ячеек = {nT * a:.2f} мм")
            else:
                dims = (wa, wb, float(args.sample.split(",")[2]) if args.sample else wa)
        else:
            dims = tuple(float(x) for x in args.sample.replace(";", ",").split(","))
        if len(dims) != 3:
            sys.exit("--sample: нужно три числа W,H,T")
        man, inf = build_sample(args.shape, s, a, dims, args.fit, args.seg)
        sf = os.path.join(args.out, f"{tag}_sample_{dims[0]:g}x{dims[1]:g}x{dims[2]:g}_{args.fit}.stl")
        to_trimesh(man).export(sf)
        print(f"Образец {dims[0]:g} x {dims[1]:g} x {dims[2]:g} мм: ячеек {inf['n'][0]}x{inf['n'][1]}x{inf['n'][2]}"
              f" = {inf['n_cells']}, a по осям = " + ", ".join(f"{v:.3f}" for v in inf['a_axes']) + " мм")
        print(f"f образца        : {inf['f_sample']*100:.3f} %"
              + (f"   (растяжение до {inf['dev']:.1f} %)" if args.fit == 'stretch' else "   (с учётом обрезки по границам)"))
        print("Файл образца     :", sf)


if __name__ == "__main__":
    sys.exit(main())
