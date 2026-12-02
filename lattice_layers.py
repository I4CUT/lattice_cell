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

Электромагнитная оценка - метод матриц передачи (ТММ) по эффективной ε каждого слоя
(формула смешения - грубое приближение, не расчёт реальной геометрии).
"""
import math

import numpy as np

import lattice_cell as L
import manifold3d as mf

PROFILES = {
    "linear": "Линейный по f",
    "power": "Степенной по f (показатель p)",
    "eps_lin": "Линейный по ε эфф.",
    "eps_exp": "Экспоненциальный по ε эфф. (ln ε линейно)",
}


def gradient_fs(f0, f1, n, profile="linear", p=2.0, eps_resin=3.0, rule="bruggeman"):
    """Доли f для n слоёв (по центрам слоёв) от f0 (слой 1) до f1 (последний слой)."""
    t = (np.arange(n) + 0.5) / n
    if profile == "linear":
        f = f0 + (f1 - f0) * t
    elif profile == "power":
        f = f0 + (f1 - f0) * t ** p
    else:
        e0 = L.eps_effective(f0, eps_resin, rule)
        e1 = L.eps_effective(f1, eps_resin, rule)
        e = e0 + (e1 - e0) * t if profile == "eps_lin" else e0 * (e1 / e0) ** t
        f = np.array([L.f_for_eps(x, eps_resin, rule) for x in e])
    return [float(min(max(x, 0.01), 0.99)) for x in f]


def plan_layers(layers, dmin=0.3, gapmin=0.5, common_a=True, seg=32):
    """layers: список dict(shape, f, thickness, a). Возвращает (plan, warnings).
    plan[i]: shape, f, s, a, nz, T_req, T_used, z0, z1, feat_mm, gap_mm, ok, a_min."""
    warns, base = [], []
    layers = [dict(x, f=float(L.voxel_array(x["shape"]).mean())) if L.is_voxel(x["shape"]) else x
              for x in layers]                         # у воксельных слоёв f задаётся фигурой
    for i, ly in enumerate(layers, 1):
        r = L.optimise(ly["shape"], ly["f"], dmin, gapmin, a_req=ly.get("a") or None, seg=seg, refine=True)
        if r["closed"] and not ly.get("a"):
            raise ValueError(f"Слой {i}: при f = {ly['f'] * 100:.0f} % ({L.SHAPE_RU[ly['shape']]}) поры замкнуты - "
                             "задайте другую форму или f, либо размер a вручную.")
        base.append(r)
    if common_a:
        cands = [(ly.get("a") or r["a_rec"]) for ly, r in zip(layers, base) if not r["closed"] or ly.get("a")]
        a_common = max(cands)
    plan, z = [], 0.0
    for i, (ly, r) in enumerate(zip(layers, base), 1):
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
    if not common_a and len({round(x["a"], 4) for x in plan}) > 1:
        warns.append("Размеры ячеек слоёв различаются: сетки в плоскости XY не совпадают, слои могут быть "
                     "связаны лишь частично (проверка связности выполняется при построении модели)")
    return plan, warns


def build_stack(plan, W, H, fit="stretch", seg=32):
    """Единая модель всех слоёв. Возвращает (Manifold, info)."""
    parts = []
    for ly in plan:
        m, _ = L.build_sample(ly["shape"], ly["s"], ly["a"], (W, H, ly["T_used"]), fit, seg)
        parts.append(m.translate((0, 0, ly["z0"])))
    body = mf.Manifold.batch_boolean(parts, mf.OpType.Add) if len(parts) > 1 else parts[0]
    Ttot = plan[-1]["z1"]
    try:
        ncomp = len(body.decompose())
    except Exception:                                                # noqa: BLE001
        ncomp = -1
    return body, dict(T=Ttot, f_total=body.volume() / (W * H * Ttot), n_components=ncomp,
                      n_cells=sum(ly["nz"] for ly in plan))


def layer_eps(plan, eps_resin, rule="bruggeman"):
    """Комплексная эффективная ε каждого слоя (оценка по формуле смешения)."""
    return [L.eps_effective(ly["f"], eps_resin, rule) for ly in plan]


def tmm(plan, eps_resin, rule, freqs_ghz, mode="twoport", wave="te10", a_wg=22.86):
    """Метод матриц передачи.
    mode : "twoport" - образец в линии, с обеих сторон воздух (S11, S21);
           "metal"   - за образцом металлическая стенка (коэффициент отражения Г).
    wave : "te10" - волна H10 в прямоугольном волноводе шириной a_wg (мм); "plane" - нормальное падение.
    ε = ε' - jε'' (зависимость exp(j w t)). Возвращает dict(f, S11, S21, A)."""
    f = np.asarray(freqs_ghz, float)
    k0 = 2 * np.pi * f / 299.792458                                   # 1/мм
    kc = np.pi / a_wg if wave == "te10" else 0.0
    eps_l = layer_eps(plan, eps_resin, rule)
    d = [ly["T_used"] for ly in plan]
    kz0 = np.sqrt(np.maximum(k0 ** 2 - kc ** 2, 0).astype(complex))
    valid = k0 > kc
    Z0 = np.where(valid, k0 / np.where(valid, kz0, 1), np.nan)
    A = np.ones_like(f, complex); B = np.zeros_like(A); C = np.zeros_like(A); D = np.ones_like(A)
    for e, dd in zip(eps_l, d):
        kz = np.sqrt(e * k0 ** 2 - kc ** 2 + 0j)
        Z = k0 / kz
        dl = kz * dd
        a11, a12, a21, a22 = np.cos(dl), 1j * Z * np.sin(dl), 1j * np.sin(dl) / Z, np.cos(dl)
        A, B, C, D = A * a11 + B * a21, A * a12 + B * a22, C * a11 + D * a21, C * a12 + D * a22
    if mode == "twoport":
        den = A + B / Z0 + C * Z0 + D
        S11 = (A + B / Z0 - C * Z0 - D) / den
        S21 = 2 / den
        Aabs = 1 - np.abs(S11) ** 2 - np.abs(S21) ** 2
    else:
        Zin = B / D
        S11 = (Zin - Z0) / (Zin + Z0)
        S21 = np.zeros_like(S11)
        Aabs = 1 - np.abs(S11) ** 2
    nan = ~valid
    S11[nan] = np.nan; S21[nan] = np.nan; Aabs[nan] = np.nan
    return dict(f=f, S11=S11, S21=S21, A=Aabs, eps=eps_l)


def plan_text(plan, warns, W, H, info=None, eps_resin=None, rule="bruggeman"):
    out = [f"МНОГОСЛОЙНАЯ СТРУКТУРА: сечение {W:g} x {H:g} мм, слоёв: {len(plan)}, "
           f"полная толщина {plan[-1]['z1']:.2f} мм", "",
           f"{'№':>2} {'форма':<22}{'f,%':>6}{'a,мм':>7}{'яч.z':>5}{'T,мм':>7}{'стойка':>8}{'просвет':>8}"
           + (f"{'ε′ эфф':>8}" if eps_resin is not None else "")]
    eps = layer_eps(plan, eps_resin, rule) if eps_resin is not None else None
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
    out += ["", "ε эфф. слоя - оценка по формуле смешения (не учитывает реальную геометрию, анизотропию "
                "и резонансы решётки); для точных данных используйте измерения или численное моделирование."]
    return out
