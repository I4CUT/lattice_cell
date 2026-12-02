#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lattice_voxels.py - воксельный конструктор элементарной ячейки («как в Майнкрафте»).

Ячейка = кубическая сетка N x N x N вокселей (True - материал). Размер вокселя v (мм) задаёт
размер ячейки a = N * v. Фигуру можно сохранить в библиотеку (JSON) и использовать как
обычную форму во всех расчётах (ключ формы "vox:<имя>"): прочность, Монте-Карло, образец,
слои, база данных.

Модуль не зависит от tkinter: модель редактора (VoxelEditor), генераторы, анализ связности,
библиотека.
"""
import itertools
import json
import os

import numpy as np
from scipy.ndimage import label

import lattice_cell as L

MIN_N, MAX_N = 2, 32


class VoxelEditor:
    """Модель редактора: массив вокселей, симметрии, слои, отмена."""

    def __init__(self, N=8):
        self.N = N
        self.arr = np.zeros((N, N, N), bool)
        self.undo_stack = []
        self.mirror = {"x": False, "y": False, "z": False}
        self.cubic = False                      # полная кубическая симметрия (48 преобразований)

    # --- служебное
    def push(self):
        self.undo_stack.append(self.arr.copy())
        if len(self.undo_stack) > 60:
            self.undo_stack.pop(0)

    def undo(self):
        if self.undo_stack:
            self.arr = self.undo_stack.pop()
            self.N = self.arr.shape[0]
            return True
        return False

    def images(self, i, j, k):
        """Все воксели, эквивалентные (i,j,k) при включённых симметриях."""
        N = self.N
        pts = {(i, j, k)}
        if self.cubic:
            base = set()
            for p in itertools.permutations((i, j, k)):
                for m in itertools.product((False, True), repeat=3):
                    base.add(tuple(N - 1 - c if f else c for c, f in zip(p, m)))
            return base
        for ax, key in enumerate("xyz"):
            if self.mirror[key]:
                pts |= {tuple(N - 1 - c if a == ax else c for a, c in enumerate(p)) for p in pts}
        return pts

    # --- редактирование
    def paint(self, i, j, k, value=True):
        if not (0 <= i < self.N and 0 <= j < self.N and 0 <= k < self.N):
            return
        for a, b, c in self.images(i, j, k):
            self.arr[a, b, c] = value

    @staticmethod
    def _sl(k, axis):
        idx = [slice(None)] * 3
        idx[axis] = k
        return tuple(idx)

    def clear_layer(self, k, axis=2):
        self.push(); self.arr[self._sl(k, axis)] = False

    def fill_layer(self, k, axis=2):
        self.push(); self.arr[self._sl(k, axis)] = True

    def copy_layer(self, k, to, axis=2):
        if 0 <= to < self.N:
            self.push(); self.arr[self._sl(to, axis)] = self.arr[self._sl(k, axis)]

    def layer(self, k, axis=2):
        """Двумерное сечение [h, v]: ось z -> (x, y); ось x -> (y, z); ось y -> (x, z)."""
        return self.arr[self._sl(k, axis)]

    @staticmethod
    def ijk(h, v, k, axis=2):
        """Координаты клетки сечения (h, v) в слое k -> индексы (i, j, k) массива."""
        return {2: (h, v, k), 0: (k, h, v), 1: (h, k, v)}[axis]

    def clear_all(self):
        self.push(); self.arr[:] = False

    def invert(self):
        self.push(); self.arr = ~self.arr

    def shift(self, axis, step=1):
        self.push(); self.arr = np.roll(self.arr, step, axis=axis)

    def resize(self, N):
        """Изменить N (ближайший сосед: структура сохраняется как можно точнее)."""
        N = int(min(max(N, MIN_N), MAX_N))
        if N == self.N:
            return
        self.push()
        idx = np.minimum((np.arange(N) + 0.5) * self.N / N, self.N - 1).astype(int)
        self.arr = self.arr[np.ix_(idx, idx, idx)].copy()
        self.N = N

    def set_array(self, arr):
        self.push()
        self.arr = np.asarray(arr, bool).copy()
        self.N = self.arr.shape[0]

    @property
    def fraction(self):
        return float(self.arr.mean())


# ----------------------------------------------------------------------------
# Генераторы
# ----------------------------------------------------------------------------
def gen_sphere(N, r_frac=0.4):
    g = (np.arange(N) + 0.5) / N - 0.5
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    return X ** 2 + Y ** 2 + Z ** 2 <= r_frac ** 2


def gen_shell(N, t=1):
    a = np.zeros((N, N, N), bool)
    a[:] = True
    t = int(min(max(t, 1), N // 2 - 1 if N > 3 else 1))
    a[t:N - t, t:N - t, t:N - t] = False
    return a


def gen_cross(N, w=2):
    w = int(min(max(w, 1), N))
    c0 = (N - w) // 2
    a = np.zeros((N, N, N), bool)
    a[c0:c0 + w, :, c0:c0 + w] = True
    a[:, c0:c0 + w, c0:c0 + w] = True
    a[c0:c0 + w, c0:c0 + w, :] = True
    return a


def gen_checker(N):
    i, j, k = np.indices((N, N, N))
    return (i + j + k) % 2 == 0


def gen_random(N, f=0.4, seed=0):
    return np.random.default_rng(seed).random((N, N, N)) < f


def gen_from_shape(N, shape, f):
    """Дискретизация встроенной формы (стойки/TPMS) на N^3 вокселей при доле f."""
    s = L.solve_s(shape, f, refine=False, npts=2 ** 16)
    g = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    return L.occupancy(shape, s, np.c_[X.ravel(), Y.ravel(), Z.ravel()]).reshape(N, N, N)


# ----------------------------------------------------------------------------
# Анализ
# ----------------------------------------------------------------------------
def _periodic_labels(a):
    """Метки связных областей в периодической решётке (6-связность): тайлим 3x3x3."""
    t = np.tile(a, (3, 3, 3))
    lab, n = label(t)
    return lab, n


def analyze(arr):
    """f, число воксельных, периодически связных компонент материала, перколяция материала и пор."""
    arr = np.asarray(arr, bool)
    N = arr.shape[0]
    out = dict(N=N, count=int(arr.sum()), f=float(arr.mean()))
    for name, a in (("solid", arr), ("air", ~arr)):
        if not a.any():
            out[name + "_components"] = 0
            out[name + "_percolates"] = (False, False, False)
            continue
        lab, n = _periodic_labels(a)
        center = lab[N:2 * N, N:2 * N, N:2 * N]
        out[name + "_components"] = int(len(np.unique(center[center > 0])))
        perc = []
        for ax in range(3):
            first = np.take(lab, 0, axis=ax)
            last = np.take(lab, 3 * N - 1, axis=ax)
            perc.append(bool(set(np.unique(first)) & set(np.unique(last)) - {0}))
        out[name + "_percolates"] = tuple(perc)
    return out


def analysis_text(info):
    ax = "xyz"
    sp = ", ".join(f"{ax[i]}:{'да' if v else 'нет'}" for i, v in enumerate(info["solid_percolates"]))
    ap = ", ".join(f"{ax[i]}:{'да' if v else 'нет'}" for i, v in enumerate(info["air_percolates"]))
    lines = [f"Вокселей материала: {info['count']} из {info['N'] ** 3}  (f = {info['f'] * 100:.2f} %)",
             f"Компонент материала (периодически): {info['solid_components']}",
             f"Материал сквозной по осям - {sp}",
             f"Воздух сквозной (сток смолы) по осям - {ap}"]
    if info["solid_components"] > 1:
        lines.append("ВНИМАНИЕ: материал состоит из нескольких несвязанных частей - "
                     "часть вокселей «висит в воздухе», механика и печать будут некорректны")
    if not any(info["solid_percolates"]):
        lines.append("ВНИМАНИЕ: материал не образует сквозного каркаса ни по одной оси")
    if not any(info["air_percolates"]):
        lines.append("ВНИМАНИЕ: поры замкнуты - смола не стечёт, нужны дренажные отверстия")
    return lines


# ----------------------------------------------------------------------------
# Библиотека форм (JSON-файлы)
# ----------------------------------------------------------------------------
def _safe(name):
    return "".join(c if (c.isalnum() or c in "-_ ") else "_" for c in name).strip() or "shape"


def save_shape(folder, name, arr, voxel_mm=None, notes=""):
    os.makedirs(folder, exist_ok=True)
    arr = np.asarray(arr, bool)
    data = dict(name=name, N=int(arr.shape[0]), bits="".join("1" if v else "0" for v in arr.ravel()),
                voxel_mm=voxel_mm, notes=notes)
    path = os.path.join(folder, _safe(name) + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    return path


def load_shape_file(path):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    N = int(d["N"])
    arr = np.array([c == "1" for c in d["bits"]], bool).reshape(N, N, N)
    return d["name"], arr, d


def load_library(folder):
    """Читает все *.json из папки, регистрирует формы в lattice_cell. Возвращает {имя: (arr, meta)}."""
    lib = {}
    if not os.path.isdir(folder):
        return lib
    for fn in sorted(os.listdir(folder)):
        if fn.lower().endswith(".json"):
            try:
                name, arr, meta = load_shape_file(os.path.join(folder, fn))
                L.register_voxel(name, arr)
                lib[name] = (arr, meta)
            except Exception:                                        # noqa: BLE001
                continue
    return lib


def delete_shape(folder, name):
    p = os.path.join(folder, _safe(name) + ".json")
    if os.path.exists(p):
        os.remove(p)
    L.VOXEL_SHAPES.pop(name, None)
