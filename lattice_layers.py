#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lattice_layers.py - многослойные и градиентные решётчатые структуры.

Образец W x H (сечение, например волновода) состоит из слоёв, уложенных по толщине (ось z).
Слой 1 - со стороны падающей волны (z = 0), последний - у подложки / второго порта.
Каждый слой: форма ячейки, объёмная доля f, толщина, размер ячейки a (или авто).

Слои с одинаковым размером ячейки в плоскости XY совпадают по сетке, поэтому соседние слои
механически связаны. Если размеры разные или формы разные, связность не гарантируется -
модуль проверяет число связных компонент итоговой модели.

Электромагнитный расчёт по реальной геометрии выполняет lattice_em. Здесь ε слоя по формуле смешения -
только оценка для графика профиля.
"""


import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import bicgstab

import lattice_cell as L
import manifold3d as mf

SOLID = "solid"                                  # слой из сплошного материала (без решётки)
L.SHAPE_RU[SOLID] = "сплошной материал"
_HOM = {}


def homogenize(shape, s, eps_mat, axis=0, n=24):
    """Эффективная комплексная ε решётки с учётом геометрии ячейки: квазистатическая гомогенизация
    (периодическая задача div(ε grad φ) = 0, поле вдоль axis). Справедлива при a много меньше длины волны
    в материале; границы слоёв и резонансы не учитывает."""
    eps_mat = complex(eps_mat)
    if shape == SOLID:
        return eps_mat
    if L.is_voxel(shape):
        n0 = L.voxel_array(shape).shape[0]
        n = n0 * max(1, int(round(n / n0)))
    g = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    occ = L.occupancy(shape, s, np.c_[X.ravel(), Y.ravel(), Z.ravel()]).reshape(n, n, n)
    key = (np.packbits(occ).tobytes(), n, eps_mat, axis)
    if key not in _HOM:
        e = np.where(occ, eps_mat, 1.0 + 0j)
        idx = np.arange(n ** 3).reshape(n, n, n)
        rows, cols, vals, faces = [], [], [], []
        diag = np.zeros(n ** 3, complex)
        rhs = np.zeros(n ** 3, complex)
        for ax in range(3):
            en = np.roll(e, -1, ax)
            face = (2 * e * en / (e + en)).ravel()           # гармоническое среднее на грани
            i, j = idx.ravel(), np.roll(idx, -1, ax).ravel()
            rows += [i, j]; cols += [j, i]; vals += [-face, -face]
            np.add.at(diag, i, face); np.add.at(diag, j, face)
            if ax == axis:
                np.add.at(rhs, i, -face); np.add.at(rhs, j, face)
            faces.append(face)
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n ** 3,) * 2)
        A = A + sp.diags(diag)
        phi, info = bicgstab(A, rhs, rtol=1e-7, maxiter=5000, M=sp.diags(1 / diag))
        if info:
            raise ValueError("Гомогенизация слоя не сошлась")
        i, j = idx.ravel(), np.roll(idx, -1, axis).ravel()
        _HOM[key] = complex(np.mean(faces[axis] * (1 - (phi[j] - phi[i]))))
    return _HOM[key]


def plan_layers(layers, dmin=0.3, gapmin=0.5, common_a=True, seg=32):
    """layers: список dict(shape, f, thickness, a). Возвращает (plan, warnings).
    plan[i]: shape, f, s, a, nz, T_req, T_used, z0, z1, feat_mm, gap_mm, ok, a_min."""
    warns, base = [], []
    layers = [dict(x, f=float(L.voxel_array(x["shape"]).mean())) if L.is_voxel(x["shape"]) else x
              for x in layers]                         # у воксельных слоёв f задаётся фигурой
    for i, ly in enumerate(layers, 1):
        if ly["shape"] == SOLID:
            base.append(None)
            continue
        r = L.optimise(ly["shape"], ly["f"], dmin, gapmin, a_req=ly.get("a") or None, seg=seg, refine=True)
        if r["closed"] and not ly.get("a"):
            raise ValueError(f"Слой {i}: при f = {ly['f'] * 100:.0f} % ({L.SHAPE_RU[ly['shape']]}) поры замкнуты - "
                             "задайте другую форму или f, либо размер a вручную.")
        base.append(r)
    if common_a:
        cands = [(ly.get("a") or r["a_rec"]) for ly, r in zip(layers, base)
                 if r is not None and (not r["closed"] or ly.get("a"))]
        a_common = max(cands, default=1.0)
    plan, z = [], 0.0
    for i, (ly, r) in enumerate(zip(layers, base), 1):
        if r is None:
            T = float(ly["thickness"])
            plan.append(dict(i=i, shape=SOLID, f=1.0, s=0.0, a=T, nz=1, T_req=T, T_used=T, z0=z, z1=z + T,
                             feat_mm=T, gap_mm=0.0, ok=True, a_min=0.0, a_rec=0.0))
            z += T
            continue
        a = a_common if common_a else (ly.get("a") or r["a_rec"])
        nz = max(1, int(round(ly["thickness"] / a)))
        T = nz * a
        feat_mm, gap_mm = r["feat_over_a"] * a, r["gap_over_a"] * a
        ok = (not r["closed"]) and feat_mm >= dmin - 1e-9 and gap_mm >= gapmin - 1e-9
        if not ok:
            warns.append(f"Слой {i}: стойка/стенка {feat_mm:.2f} мм или просвет {gap_mm:.2f} мм не проходят "
                         f"ограничения (d_min = {dmin}, просвет_min = {gapmin}); нужно a ≥ {r['a_rec']:.2f} мм")
        if abs(T / ly["thickness"] - 1) > 0.15:
            warns.append(f"Слой {i}: толщина {ly['thickness']:.2f} мм округлена до {nz} ячеек = {T:.2f} мм "
                         f"({(T / ly['thickness'] - 1) * 100:+.0f} %) - уменьшите a или скорректируйте толщину")
        plan.append(dict(i=i, shape=ly["shape"], f=ly["f"], s=r["s"], a=a, nz=nz, T_req=ly["thickness"],
                         T_used=T, z0=z, z1=z + T, feat_mm=feat_mm, gap_mm=gap_mm, ok=ok, a_min=r["a_min"],
                         a_rec=r["a_rec"]))
        z += T
    if not common_a and len({round(x["a"], 4) for x in plan if x["shape"] != SOLID}) > 1:
        warns.append("Размеры ячеек слоёв различаются: сетки в плоскости XY не совпадают, слои могут быть "
                     "связаны лишь частично (проверка связности выполняется при построении модели)")
    return plan, warns


def build_stack(plan, W, H, fit="stretch", seg=32):
    """Единая модель всех слоёв. Возвращает (Manifold, info)."""
    parts = []
    for ly in plan:
        if ly["shape"] == SOLID:
            m = mf.Manifold.cube((W, H, ly["T_used"]))
        else:
            m, _ = L.build_sample(ly["shape"], ly["s"], ly["a"], (W, H, ly["T_used"]), fit, seg)
        parts.append(m.translate((0, 0, ly["z0"])))
    body = mf.Manifold.batch_boolean(parts, mf.OpType.Add) if len(parts) > 1 else parts[0]
    Ttot = plan[-1]["z1"]
    try:
        ncomp = len(body.decompose())
    except Exception:                                                # noqa: BLE001
        ncomp = -1
    return body, dict(T=Ttot, f_total=body.volume() / (W * H * Ttot), n_components=ncomp,
                      n_cells=sum(ly["nz"] for ly in plan if ly["shape"] != SOLID))


def layer_eps(plan, eps_mat, axis=0):
    """Комплексная эффективная ε каждого слоя с учётом геометрии (см. homogenize)."""
    return [homogenize(ly["shape"], ly["s"], eps_mat, axis) for ly in plan]


def plan_text(plan, warns, W, H, info=None, eps_resin=None, axis=0):
    out = [f"МНОГОСЛОЙНАЯ СТРУКТУРА: сечение {W:g} x {H:g} мм, слоёв: {len(plan)}, "
           f"полная толщина {plan[-1]['z1']:.2f} мм", "",
           f"{'№':>2} {'форма':<22}{'f,%':>6}{'a,мм':>7}{'яч.z':>5}{'T,мм':>7}{'стойка':>8}{'просвет':>8}"
           + (f"{'ε′ эфф':>8}" if eps_resin is not None else "")]
    eps = layer_eps(plan, eps_resin, axis) if eps_resin is not None else None
    for k, ly in enumerate(plan):
        out.append(f"{ly['i']:>2} {L.SHAPE_RU[ly['shape']]:<22}{ly['f'] * 100:>6.1f}{ly['a']:>7.2f}{ly['nz']:>5}"
                   f"{ly['T_used']:>7.2f}{ly['feat_mm']:>8.2f}{ly['gap_mm']:>8.2f}"
                   + (f"{eps[k].real:>8.3f}" if eps is not None else ""))
    if info:
        out += ["", f"f всего (по мешу): {info['f_total'] * 100:.2f} %, ячеек по толщине: {info['n_cells']}"]
        if info["n_components"] == 1:
            out.append("Связность: модель цельная (1 компонента)")
        elif info["n_components"] > 1:
            out.append(f"ВНИМАНИЕ: модель распалась на {info['n_components']} несвязанных частей - "
                       "слои не соединены (проверьте единый a и формы соседних слоёв)")
    if warns:
        out.append("")
        out += ["ВНИМАНИЕ: " + w for w in warns]
    if eps is not None:
        out += ["", "ε′ эфф. слоя - квазистатическая гомогенизация ячейки (геометрия учтена; границы слоёв и "
                    "резонансы - нет)."]
    return out
