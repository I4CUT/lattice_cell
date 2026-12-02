#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lattice_gui.py - графический интерфейс (tkinter) к lattice_cell.py

Слева - параметры, справа - просмотр результатов (3D-модель с вращением мышью,
воксельная картинка Монте-Карло, текстовый отчёт).

Запуск:   python lattice_gui.py      (lattice_cell.py должен лежать рядом)
Зависимости: numpy scipy manifold3d trimesh matplotlib
"""
import contextlib
import csv
import json
import os
import math
import queue
import sys
import threading
import traceback
from argparse import Namespace
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
import matplotlib.image
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lattice_cell as L
import lattice_db as D
import lattice_layers as Y
import lattice_voxels as V

SHAPE_BY_LABEL = {}
LABELS = []


def _rebuild_labels():
    """Список форм = встроенные + воксельные из библиотеки (обновляется на месте)."""
    LABELS[:] = [L.SHAPE_RU[k] for k in L.all_shapes()]
    SHAPE_BY_LABEL.clear()
    SHAPE_BY_LABEL.update({L.SHAPE_RU[k]: k for k in L.all_shapes()})


_rebuild_labels()
RULE_BY_LABEL = {v: k for k, v in L.EPS_RULES.items()}
WG_VALUES = ["Свой размер"] + [f"{n}  ({a:g}×{b:g} мм, {lo:g}–{hi:g} ГГц)"
                               for n, (a, b, lo, hi) in L.WAVEGUIDES.items()]
DB_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lattice_db")
LIB_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_shapes")


# ----------------------------------------------------------------------------
# Расчёт (не зависит от Tk, выполняется в фоновом потоке)
# ----------------------------------------------------------------------------
def compute(p):
    """p: dict(shape, f, auto, a, dmin, gapmin, seg, tile, mc, use_freq, freq, eps)."""
    r = L.optimise(p["shape"], p["f"], p["dmin"], p["gapmin"],
                   a_req=None if p["auto"] else p["a"], seg=p["seg"])
    if r["closed"] and p["auto"]:
        raise ValueError("При такой f воздушные поры замкнуты (смола не стечёт): автоподбор a "
                         "невозможен. Уменьшите f или задайте a вручную (с дренажными отверстиями).")
    a, s = r["a"], r["s"]
    cell = L.build_cell(p["shape"], s, a, p["seg"])
    f_mesh = cell.volume() / a ** 3
    kmax = max(8, int(round(math.log2(p["mc"]))))
    mc_ns, mc_fs = L.mc_convergence(p["shape"], s, kmax)
    f_mc = float(mc_fs[-1])
    f_an = L.f_analytic(p["shape"], s)

    sample = info = wg = None
    seg_view = 32 if p["tile"] < 2 else 20
    if p["sample"] and p.get("wg_name"):
        wg = dict(name=p["wg_name"], f0=p.get("f0"), eps=p.get("eps_r"), eps_eff=None,
                  rule=L.EPS_RULES.get(p.get("rule", ""), ""), t_quarter=None, n_T=None)
    if p["sample"] and p.get("quarter"):
        ee = L.eps_effective(p["f"], p["eps_r"], p["rule"])
        tq = L.quarter_wave_mm(p["f0"], ee)
        nT = max(1, int(round(tq / a)))
        p = dict(p, dims=(p["dims"][0], p["dims"][1], nT * a))
        wg = dict(wg or dict(name=""), f0=p["f0"], eps=p["eps_r"], eps_eff=ee,
                  rule=L.EPS_RULES[p["rule"]], t_quarter=tq, n_T=nT)
    if p["sample"]:
        sample, info = L.build_sample(p["shape"], s, a, p["dims"], p["fit"], p["seg"])
        tm = L.to_trimesh(sample)
        if len(tm.faces) > 40000:                      # прореживаем только для просмотра
            try:
                tm = tm.simplify_quadric_decimation(face_count=40000)
            except Exception:                          # noqa: BLE001
                cell_v = cell if p["seg"] <= 32 else L.build_cell(p["shape"], s, a, 32)
                tm = L.to_trimesh(cell_v)
                info["preview_note"] = "прореживание недоступно (pip install fast-simplification) - показана одна ячейка"
    else:
        cell_v = cell if p["seg"] <= seg_view else L.build_cell(p["shape"], s, a, seg_view)
        view = L.tile_cells(cell_v, p["tile"], a) if p["tile"] >= 1 else cell_v
        tm = L.to_trimesh(view)

    n = 24
    g = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    vox = L.occupancy(p["shape"], s, np.c_[X.ravel(), Y.ravel(), Z.ravel()]).reshape(n, n, n)

    lines = []
    A = lines.append
    A(f"Форма             : {L.SHAPE_RU[p['shape']]}")
    A(f"Заданная f        : {p['f'] * 100:.2f} %")
    A(f"Размер ячейки a   : {a:.3f} мм" + (f"   (минимум {r['a_min']:.3f}, рекомендуемо кратно 0,1 мм: {r['a_rec']:.2f})"
                                           if not r["closed"] else ""))
    name = L.feature_label(p["shape"])
    A(f"Параметр формы    : {s:.4f}   ->   {name} = {r['strut']:.3f} мм  ({r['feat_over_a']:.3f} a)")
    A(f"Просвет (горло)   : {r['gap']:.3f} мм   (приближённо, разрешение ~a/48)")
    A("")
    A(f"f по мешу (STL)   : {f_mesh * 100:.3f} %")
    A(f"f Монте-Карло     : {f_mc * 100:.3f} %   (n = {p['mc']})")
    if f_an is not None:
        extra = "   (формула верна только при D <= a)" if p["shape"] == "cross_cyl" and s > 1 else ""
        A(f"f аналитическая   : {f_an * 100:.3f} %{extra}")
    A("")
    A(f"Лимитирует        : {r['limited_by']}" if not r["closed"] else "Лимитирует        : замкнутые поры")
    warns = []
    if r["closed"]:
        warns.append("воздушные поры практически замкнуты - нужны дренажные отверстия")
    elif not r["ok"]:
        warns.append(f"при a = {a:.2f} мм стойка = {r['strut']:.2f} мм, просвет = {r['gap']:.2f} мм "
                     f"- не проходят ограничения (d_min = {p['dmin']}, просвет_min = {p['gapmin']}); "
                     f"увеличьте a до {r['a_rec']:.2f} мм")
    if p["use_freq"]:
        am = L.a_max_effective_medium(p["freq"], p["eps"])
        A("")
        A(f"Эфф. среда        : {p['freq']} ГГц, eps = {p['eps']}:  a <= lambda/10 = {am:.2f} мм")
        if a > am:
            warns.append(f"a = {a:.2f} мм превышает lambda/10 = {am:.2f} мм - условие эффективной среды нарушено")
    if L.is_voxel(p["shape"]):
        A("")
        A("ВОКСЕЛЬНАЯ ФИГУРА (анализ связности):")
        for line in V.analysis_text(V.analyze(L.voxel_array(p["shape"]))):
            if line.startswith("ВНИМАНИЕ: "):
                warns.append(line[len("ВНИМАНИЕ: "):])
            else:
                A("  " + line)
    mech = None
    if p["mech"]:
        mech = L.mech_summary(p["shape"], p["f"], s=s, n=p["mech_n"], E_s=p["Es"], sigma_s=p["sigma"], nu=p["nu"])
        A("")
        for l in L.mech_text(mech, p["Es"], p["sigma"]):
            A(l)
        if p["sample"]:
            A("Для образца: оценка относится к бесконечной решётке, влияние границ/обрезки не учтено.")
    if warns:
        A("")
        for w in warns:
            A("ВНИМАНИЕ: " + w)
    if info:
        W, H, T = p["dims"]
        A("")
        A(f"ОБРАЗЕЦ {W:g} x {H:g} x {T:g} мм  (режим: " + ("обрезка по размерам)" if p["fit"] == "clip"
                                                         else "целые ячейки, растяжение)"))
        if wg and wg.get("t_quarter"):
            A(f"Волновод {wg.get('name') or '(свой размер)'}: f0 = {wg['f0']:g} ГГц, ε смолы = {wg['eps']:g}, "
              f"ε эфф. ≈ {wg['eps_eff']:.3f} ({wg['rule']})")
            A(f"λ/4 в материале = {wg['t_quarter']:.2f} мм (λ в свободном пространстве, без поправки на волновод) "
              f"-> {wg['n_T']} ячеек по толщине = {wg['n_T'] * a:.2f} мм "
              f"(отклонение {((wg['n_T'] * a) / wg['t_quarter'] - 1) * 100:+.1f} %)")
        A(f"Ячеек           : {info['n'][0]} x {info['n'][1]} x {info['n'][2]} = {info['n_cells']}")
        A("Период по осям   : " + ", ".join(f"{v:.3f}" for v in info["a_axes"]) + " мм")
        A(f"f образца        : {info['f_sample'] * 100:.3f} %" +
          ("   (с учётом обрезки по границам)" if p["fit"] == "clip" else ""))
        if p["fit"] == "stretch":
            amin = min(info["a_axes"])
            d_eff, g_eff = r["feat_over_a"] * amin, r["gap_over_a"] * amin
            A(f"Растяжение ячейки до {info['dev']:.1f} %; наименьшая стойка ~{d_eff:.2f} мм, просвет ~{g_eff:.2f} мм")
            if info["dev"] > 10:
                warns.append(f"растяжение ячейки {info['dev']:.1f} % велико - структура заметно анизотропна; "
                             "подберите a так, чтобы размеры были ближе к кратным")
            if d_eff < p["dmin"] - 1e-9 or g_eff < p["gapmin"] - 1e-9:
                warns.append("после растяжения стойка/просвет меньше заданных ограничений")
        bv = sorted((211.68, 118.37, 220.0))
        if any(x > y + 1e-9 for x, y in zip(sorted(p["dims"]), bv)):
            warns.append("образец не помещается в область печати Saturn 4 Ultra 16K (211,68 x 118,37 x 220 мм) ни в какой ориентации")
        if info["n_cells"] * 2000 > 1.5e6 and p["seg"] > 32:
            warns.append(f"{info['n_cells']} ячеек при {p['seg']} сегментах дадут очень тяжёлый STL; для образца достаточно 32-48 сегментов")
        if "preview_note" in info:
            warns.append(info["preview_note"])
        A("")
        A("На 3D-вкладке показан образец (прорежен для просмотра).")
    elif p["tile"] >= 1:
        A("")
        A(f"На 3D-вкладке показан массив {p['tile']}x{p['tile']}x{p['tile']} ячеек "
          f"(облегчённый меш, {seg_view} сегментов).")

    # предупреждения образца добавляются после формирования блока - пересоберём отчёт
    if info:
        lines = [l for l in lines if not l.startswith("ВНИМАНИЕ")]
        lines.append("")
        lines += ["ВНИМАНИЕ: " + w for w in warns]
    return dict(r=r, cell=cell, a=a, s=s, tm=tm, vox=vox, report="\n".join(lines), warns=warns,
                sample=sample, info=info, mech=mech, p=p, wg=wg,
                mc=(mc_ns, mc_fs), f_mesh=f_mesh)


# ----------------------------------------------------------------------------
# Интерфейс
# ----------------------------------------------------------------------------
class App(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.master = master
        self.q = queue.Queue()
        self.last = None
        self.busy = False
        self.curve_cache = {}
        self.db_root = DB_DEFAULT
        self.layers = []
        self.ly_res = None
        self._db_img_paths = {}
        self.curve_stop = threading.Event()
        master.title("Генератор решётчатых ячеек для фотополимерной печати")
        master.geometry("1320x800")
        master.minsize(1000, 640)
        self.pack(fill="both", expand=True)

        self.lib_dir = LIB_DEFAULT
        V.load_library(self.lib_dir)
        _rebuild_labels()
        self._shape_cbs = []
        self.ed = V.VoxelEditor(8)
        self.ed.arr[:] = V.gen_cross(8, 2)
        self.vx_layer = 0
        self.vx_items = []
        self._vx_after = None
        self._init_shared_vars()
        self._build_statusbar()
        self.top = ttk.Notebook(self)
        self.top.pack(fill="both", expand=True)
        self.pg_cell = ttk.Frame(self.top)
        self.pg_vx = ttk.Frame(self.top)
        self.pg_str = ttk.Frame(self.top)
        self.pg_ly = ttk.Frame(self.top)
        self.pg_db = ttk.Frame(self.top)
        for pg, title in ((self.pg_cell, "Эффективная среда"), (self.pg_vx, "Конструктор ячейки"),
                          (self.pg_str, "Прочность"),
                          (self.pg_ly, "Многослойная структура"), (self.pg_db, "База данных")):
            self.top.add(pg, text=title)
        self._build_left(self.pg_cell)
        self._build_right(self.pg_cell)
        self._build_voxel_page(self.pg_vx)
        self._build_strength_page(self.pg_str)
        self._build_layers_tab(self.pg_ly)
        self._build_db_page(self.pg_db)
        self._build_menu()
        self.after(100, self._poll)
        self._clear_plots()

    # -------------------------------------------------------------- общие переменные и строка состояния
    def _init_shared_vars(self):
        """Переменные, которые показываются в нескольких разделах (значения синхронны)."""
        self.v_Es, self.v_sig, self.v_nu = tk.StringVar(value="2000"), tk.StringVar(value="50"), tk.StringVar(value="0.35")
        self.v_mn = tk.StringVar(value="16")
        self.v_needE = tk.StringVar(value="300")
        self.v_mech = tk.BooleanVar(value=False)
        self.v_dmin, self.v_gap = tk.StringVar(value="0.3"), tk.StringVar(value="0.5")

    def _build_statusbar(self):
        sb = ttk.Frame(self, padding=(8, 2, 8, 4))
        sb.pack(side="bottom", fill="x")
        self.v_status = tk.StringVar(value="Готово к расчёту")
        ttk.Label(sb, textvariable=self.v_status, foreground="#555").pack(side="left")
        self.pb = ttk.Progressbar(sb, mode="indeterminate", length=220)
        self.pb.pack(side="right")

    # -------------------------------------------------------------- левая часть
    def _build_left(self, parent):
        outer = ttk.Frame(parent)
        outer.pack(side="left", fill="y")
        left = self._scrollable(outer, 345)

        def box(title):
            lf = ttk.LabelFrame(left, text=title, padding=8)
            lf.pack(fill="x", pady=(0, 8))
            lf.columnconfigure(1, weight=1)
            return lf

        # --- структура
        b = box("Структура")
        ttk.Label(b, text="Форма ячейки").grid(row=0, column=0, sticky="w")
        self.v_shape = tk.StringVar(value=LABELS[0])
        self.cb_shape = ttk.Combobox(b, textvariable=self.v_shape, values=LABELS, state="readonly", width=26)
        self.cb_shape.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=2)
        self._shape_cbs.append(self.cb_shape)
        ttk.Label(b, text="Доля материала f, %").grid(row=1, column=0, sticky="w")
        self.v_f = tk.StringVar(value="70")
        ttk.Spinbox(b, from_=1, to=99, increment=1, textvariable=self.v_f, width=8,
                    command=self._sync_scale).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=2)
        self.sc_f = ttk.Scale(b, from_=1, to=99, orient="horizontal", command=self._on_scale)
        self.sc_f.set(70)
        self.sc_f.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        self.v_f.trace_add("write", lambda *_: self._sync_scale())

        # --- размер
        b = box("Размер ячейки")
        self.v_auto = tk.BooleanVar(value=True)
        ttk.Radiobutton(b, text="Авто: минимально допустимый", variable=self.v_auto, value=True,
                        command=self._toggle_a).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(b, text="Задать вручную, мм", variable=self.v_auto, value=False,
                        command=self._toggle_a).grid(row=1, column=0, sticky="w")
        self.v_a = tk.StringVar(value="2.0")
        self.e_a = ttk.Entry(b, textvariable=self.v_a, width=8, state="disabled")
        self.e_a.grid(row=1, column=1, sticky="w", padx=(8, 0))

        # --- образец
        b = box("Образец (заполнить объём структурой)")
        self.v_sample = tk.BooleanVar(value=False)
        ttk.Checkbutton(b, text="Формировать структуру под размер образца", variable=self.v_sample,
                        command=self._toggle_sample).grid(row=0, column=0, columnspan=2, sticky="w")
        self.v_W, self.v_H, self.v_T = tk.StringVar(value="22.86"), tk.StringVar(value="10.16"), tk.StringVar(value="10")
        self.sample_entries = []
        for i, (lab, var) in enumerate((("Ширина, мм", self.v_W), ("Высота, мм", self.v_H),
                                        ("Толщина, мм", self.v_T))):
            ttk.Label(b, text=lab).grid(row=1 + i, column=0, sticky="w")
            e = ttk.Entry(b, textvariable=var, width=8, state="disabled")
            e.grid(row=1 + i, column=1, sticky="w", padx=(8, 0), pady=1)
            self.sample_entries.append(e)
        ttk.Label(b, text="Волновод").grid(row=4, column=0, sticky="w", pady=(2, 0))
        self.v_wg = tk.StringVar(value=WG_VALUES[0])
        self.cb_wg = ttk.Combobox(b, textvariable=self.v_wg, values=WG_VALUES, state="disabled", width=30)
        self.cb_wg.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(0, 2))
        self.cb_wg.bind("<<ComboboxSelected>>", lambda e: self._wg_selected())
        self.v_quarter = tk.BooleanVar(value=False)
        self.ck_q = ttk.Checkbutton(b, text="Толщина = λ/4 в материале (целое число ячеек)",
                                    variable=self.v_quarter, state="disabled", command=self._toggle_quarter)
        self.ck_q.grid(row=6, column=0, columnspan=2, sticky="w")
        ttk.Label(b, text="f0 и ε смолы берутся из блока «Эффективная среда»", foreground="#777").grid(
            row=7, column=0, columnspan=2, sticky="w")
        ttk.Label(b, text="Формула ε эфф.").grid(row=8, column=0, sticky="w")
        self.v_rule = tk.StringVar(value=L.EPS_RULES["bruggeman"])
        self.cb_rule = ttk.Combobox(b, textvariable=self.v_rule, values=list(L.EPS_RULES.values()),
                                    state="disabled", width=30)
        self.cb_rule.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        self.v_fit = tk.StringVar(value="clip")
        self.rb_fit = [ttk.Radiobutton(b, text="Обрезать массив по размерам", variable=self.v_fit, value="clip",
                                       state="disabled"),
                       ttk.Radiobutton(b, text="Целые ячейки (слегка растянуть)", variable=self.v_fit,
                                       value="stretch", state="disabled")]
        self.rb_fit[0].grid(row=10, column=0, columnspan=2, sticky="w")
        self.rb_fit[1].grid(row=11, column=0, columnspan=2, sticky="w")

        # --- механика (параметры материала и сетка КЭ - в разделе «Прочность»)
        b = box("Механика")
        ttk.Checkbutton(b, text="Оценивать жёсткость и прочность при расчёте", variable=self.v_mech).grid(
            row=0, column=0, sticky="w")
        ttk.Label(b, text="Параметры материала, сетка КЭ, сравнение форм и графики - в разделе «Прочность»",
                  foreground="#777", wraplength=300).grid(row=1, column=0, sticky="w")

        # --- ограничения принтера
        b = box("Ограничения печати")
        ttk.Label(b, text="Мин. толщина стойки, мм").grid(row=0, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.v_dmin, width=8).grid(row=0, column=1, sticky="w", padx=(8, 0), pady=2)
        ttk.Label(b, text="Мин. просвет (сток смолы), мм").grid(row=1, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.v_gap, width=8).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=2)

        # --- эффективная среда
        b = box("Эффективная среда (проверка a ≤ λ/10)")
        self.v_usef = tk.BooleanVar(value=False)
        ttk.Checkbutton(b, text="Проверять", variable=self.v_usef,
                        command=self._toggle_freq).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(b, text="Частота, ГГц").grid(row=1, column=0, sticky="w")
        self.v_freq = tk.StringVar(value="12.4")
        self.e_freq = ttk.Entry(b, textvariable=self.v_freq, width=8, state="disabled")
        self.e_freq.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=2)
        ttk.Label(b, text="ε материала").grid(row=2, column=0, sticky="w")
        self.v_eps = tk.StringVar(value="3.0")
        self.e_eps = ttk.Entry(b, textvariable=self.v_eps, width=8, state="disabled")
        self.e_eps.grid(row=2, column=1, sticky="w", padx=(8, 0), pady=2)

        # --- модель
        b = box("Модель и проверка")
        ttk.Label(b, text="Сегментов окружности").grid(row=0, column=0, sticky="w")
        self.v_seg = tk.StringVar(value="64")
        ttk.Combobox(b, textvariable=self.v_seg, values=["24", "32", "48", "64", "96", "128"],
                     state="readonly", width=6).grid(row=0, column=1, sticky="w", padx=(8, 0), pady=2)
        ttk.Label(b, text="Массив N×N×N (0 - одна ячейка)").grid(row=1, column=0, sticky="w")
        self.v_tile = tk.StringVar(value="0")
        ttk.Spinbox(b, from_=0, to=4, textvariable=self.v_tile, width=6).grid(
            row=1, column=1, sticky="w", padx=(8, 0), pady=2)
        ttk.Label(b, text="Точек Монте-Карло").grid(row=2, column=0, sticky="w")
        self.v_mc = tk.StringVar(value="262144")
        ttk.Combobox(b, textvariable=self.v_mc, values=["16384", "65536", "262144", "1048576"],
                     state="readonly", width=9).grid(row=2, column=1, sticky="w", padx=(8, 0), pady=2)

        # --- кнопки
        self.btn_calc = ttk.Button(left, text="Рассчитать", command=self.on_calc)
        self.btn_calc.pack(fill="x", pady=(2, 4), ipady=3)
        self.btn_save = ttk.Button(left, text="Сохранить STL ячейки…", command=self.on_save, state="disabled")
        self.btn_save.pack(fill="x", pady=2)
        self.btn_save_tile = ttk.Button(left, text="Сохранить STL массива…", command=self.on_save_tile,
                                        state="disabled")
        self.btn_save_tile.pack(fill="x", pady=2)
        self.btn_save_sample = ttk.Button(left, text="Сохранить STL образца…", command=self.on_save_sample,
                                          state="disabled")
        self.btn_save_sample.pack(fill="x", pady=2)
        self.btn_db = ttk.Button(left, text="Сохранить в базу данных…", command=self.on_save_db, state="disabled")
        self.btn_db.pack(fill="x", pady=(8, 2))
        ttk.Button(left, text="Пакетная генерация…", command=self.on_batch).pack(fill="x", pady=(8, 2))

    # -------------------------------------------------------------- правая часть
    def _build_right(self, parent):
        right = ttk.Frame(parent, padding=(6, 10, 10, 10))
        right.pack(side="left", fill="both", expand=True)
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)

        # 3D
        t1 = ttk.Frame(self.nb)
        self.nb.add(t1, text="3D-модель")
        self.fig3d = Figure(figsize=(6, 6), dpi=100)
        self.ax3d = self.fig3d.add_subplot(111, projection="3d")
        self.cv3d = FigureCanvasTkAgg(self.fig3d, master=t1)
        self.cv3d.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cv3d, t1).update()

        # воксели
        t2 = ttk.Frame(self.nb)
        self.nb.add(t2, text="Воксели (Монте-Карло)")
        self.figv = Figure(figsize=(6, 6), dpi=100)
        self.axv = self.figv.add_subplot(111, projection="3d")
        self.cvv = FigureCanvasTkAgg(self.figv, master=t2)
        self.cvv.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cvv, t2).update()

        # сходимость Монте-Карло
        t2b = ttk.Frame(self.nb)
        self.nb.add(t2b, text="Монте-Карло: сходимость")
        self.fig_mc = Figure(figsize=(6, 5), dpi=100)
        self.cv_mc = FigureCanvasTkAgg(self.fig_mc, master=t2b)
        self.cv_mc.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cv_mc, t2b).update()

        # отчёт
        t3 = ttk.Frame(self.nb)
        self.nb.add(t3, text="Отчёт")
        self.txt = tk.Text(t3, wrap="word", font=("Consolas" if sys.platform.startswith("win") else "Courier", 11),
                           padx=10, pady=10, state="disabled")
        sb = ttk.Scrollbar(t3, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)
        self.txt.tag_configure("warn", foreground="#b00020")

    # -------------------------------------------------------------- раздел «Прочность»
    def _build_strength_page(self, page):
        lf = ttk.Frame(page)
        lf.pack(side="left", fill="y")
        inner = self._scrollable(lf, 400)

        def box(title):
            b = ttk.LabelFrame(inner, text=title, padding=8)
            b.pack(fill="x", pady=(0, 8))
            b.columnconfigure(1, weight=1)
            return b

        b = box("Материал и КЭ-сетка")
        for i, (lab, var) in enumerate((("E материала, МПа", self.v_Es), ("σ текучести/прочн., МПа", self.v_sig),
                                        ("Коэф. Пуассона ν", self.v_nu))):
            ttk.Label(b, text=lab).grid(row=i, column=0, sticky="w")
            ttk.Entry(b, textvariable=var, width=8).grid(row=i, column=1, sticky="w", padx=(8, 0), pady=1)
        ttk.Label(b, text="Сетка КЭ").grid(row=3, column=0, sticky="w")
        ttk.Combobox(b, textvariable=self.v_mn, values=["12", "16", "20", "24"], state="readonly",
                     width=6).grid(row=3, column=1, sticky="w", padx=(8, 0), pady=1)

        b = box("Ограничения печати")
        ttk.Label(b, text="Мин. толщина стойки, мм").grid(row=0, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.v_dmin, width=8).grid(row=0, column=1, sticky="w", padx=(8, 0), pady=1)
        ttk.Label(b, text="Мин. просвет (сток смолы), мм").grid(row=1, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.v_gap, width=8).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=1)

        b = box("Для ячейки из раздела «Эффективная среда»")
        ttk.Label(b, text="Форма и f берутся из раздела «Эффективная среда»", foreground="#777").grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Button(b, text="Сравнить формы по прочности (при этой f)", command=self.on_compare).grid(
            row=1, column=0, columnspan=2, sticky="ew", pady=(6, 2))
        ttk.Label(b, text="Требуемая жёсткость E_эфф, МПа").grid(row=2, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.v_needE, width=8).grid(row=2, column=1, sticky="w", padx=(8, 0))
        ttk.Button(b, text="Подобрать минимальную f для выбранной формы", command=self.on_needE).grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(2, 0))

        b = box("Карта напряжений и E по направлениям")
        ttk.Label(b, text="Для ячейки из раздела «Эффективная среда» (форма, f); сетка КЭ - выше",
                  foreground="#777", wraplength=330).grid(row=0, column=0, sticky="w")
        self.btn_smaps = ttk.Button(b, text="Построить карту напряжений и E(направление)", command=self.on_strength_maps)
        self.btn_smaps.grid(row=1, column=0, sticky="ew", pady=(6, 0))

        b = box("Графики от f")
        ttk.Label(b, text="Формы (Ctrl/Shift - несколько)").grid(row=0, column=0, columnspan=2, sticky="w")
        lbf = ttk.Frame(b)
        lbf.grid(row=1, column=0, columnspan=2, sticky="ew")
        lb = tk.Listbox(lbf, selectmode="extended", height=8, exportselection=False, width=30)
        lsb = ttk.Scrollbar(lbf, orient="vertical", command=lb.yview)
        lb.configure(yscrollcommand=lsb.set)
        lb.pack(side="left", fill="both", expand=True)
        lsb.pack(side="left", fill="y")
        for k in L.SHAPES:
            lb.insert("end", L.SHAPE_RU[k])
        for k in ("cross_cyl", "bcc", "gyroid_net"):
            lb.selection_set(L.SHAPES.index(k))
        self.lb_shapes = lb
        ttk.Label(b, text="Доли f, % (через запятую)").grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.v_gfs = tk.StringVar(value="10,20,30,40,50,60,70,80,90")
        ttk.Entry(b, textvariable=self.v_gfs).grid(row=3, column=0, columnspan=2, sticky="ew")
        ttk.Label(b, text="Величина").grid(row=4, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.QUANT = {
            "Размер стойки/стенки, доля a": ("feat", False),
            "Просвет (горло поры), доля a": ("gap", False),
            "Минимальный a для печати, мм": ("a_min", False),
            "E_эфф / E материала": ("E", True),
            "E_эфф, МПа": ("E_MPa", True),
            "Прочность σ_эфф, МПа": ("sig_MPa", True),
            "Эффективность E/f": ("eff", True),
            "Модуль сдвига G_эфф, МПа": ("G_MPa", True),
        }
        self.v_gq = tk.StringVar(value=list(self.QUANT)[0])
        cb = ttk.Combobox(b, textvariable=self.v_gq, values=list(self.QUANT), state="readonly", width=32)
        cb.grid(row=5, column=0, columnspan=2, sticky="ew")
        cb.bind("<<ComboboxSelected>>", lambda e: self._draw_curves())
        self.v_gmech = tk.BooleanVar(value=False)
        ttk.Checkbutton(b, text="Считать механику (медленнее)", variable=self.v_gmech).grid(
            row=6, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.btn_gcalc = ttk.Button(b, text="Построить", command=self.on_curves)
        self.btn_gcalc.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(6, 1))
        bf = ttk.Frame(b)
        bf.grid(row=8, column=0, columnspan=2, sticky="ew")
        for txt, cmd in (("Остановить", lambda: self.curve_stop.set()), ("Данные в CSV…", self.on_curves_csv),
                         ("Очистить кэш", self._clear_curves)):
            ttk.Button(bf, text=txt, command=cmd).pack(side="left", expand=True, fill="x", padx=1)

        rf = ttk.Frame(page, padding=(6, 6, 6, 6))
        rf.pack(side="left", fill="both", expand=True)
        self.nb_str = ttk.Notebook(rf)
        self.nb_str.pack(fill="both", expand=True)
        t4 = ttk.Frame(self.nb_str)
        self.nb_str.add(t4, text="Графики")
        self.figg = Figure(figsize=(6, 5), dpi=100)
        self.axg = self.figg.add_subplot(111)
        self.cvg = FigureCanvasTkAgg(self.figg, master=t4)
        self.cvg.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cvg, t4).update()
        self.axg.text(0.5, 0.5, "Выберите формы и нажмите «Построить»", transform=self.axg.transAxes,
                      ha="center", va="center", color="#777")
        self.axg.set_axis_off()
        t_vm = ttk.Frame(self.nb_str)
        self.nb_str.add(t_vm, text="Карта напряжений")
        self.fig_vm = Figure(figsize=(8, 4), dpi=100)
        self.cv_vm = FigureCanvasTkAgg(self.fig_vm, master=t_vm)
        self.cv_vm.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cv_vm, t_vm).update()
        t_pe = ttk.Frame(self.nb_str)
        self.nb_str.add(t_pe, text="E по направлениям")
        self.fig_pe = Figure(figsize=(8, 4), dpi=100)
        self.cv_pe = FigureCanvasTkAgg(self.fig_pe, master=t_pe)
        self.cv_pe.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cv_pe, t_pe).update()
        t5 = ttk.Frame(self.nb_str)
        self.nb_str.add(t5, text="Результаты (сравнение, подбор f)")
        self.str_txt = tk.Text(t5, wrap="word", font=("Consolas" if sys.platform.startswith("win") else "Courier", 11),
                               padx=10, pady=10, state="disabled")
        sb = ttk.Scrollbar(t5, command=self.str_txt.yview)
        self.str_txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.str_txt.pack(side="left", fill="both", expand=True)

    # -------------------------------------------------------------- раздел «База данных»
    def _build_db_page(self, page):
        pw = ttk.PanedWindow(page, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=4, pady=4)
        lf = ttk.Frame(pw, padding=(4, 4, 4, 4))
        pw.add(lf, weight=2)
        self.v_dbroot = tk.StringVar(value=self.db_root)
        ttk.Label(lf, text="Папка БД:").pack(anchor="w")
        ttk.Label(lf, textvariable=self.v_dbroot, foreground="#555", wraplength=520).pack(anchor="w", pady=(0, 6))
        bt = ttk.Frame(lf)
        bt.pack(fill="x", pady=(0, 6))
        for i, (txt, cmd) in enumerate((("Сменить папку…", self._db_choose_root), ("Обновить", self._db_refresh),
                                        ("Открыть папку записи", self._db_open_folder),
                                        ("Загрузить параметры в форму", self._db_load_params),
                                        ("Экспорт xlsx…", self._db_export_xlsx), ("Удалить запись", self._db_delete))):
            ttk.Button(bt, text=txt, command=cmd).grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
        bt.columnconfigure(0, weight=1)
        bt.columnconfigure(1, weight=1)
        tf = ttk.Frame(lf)
        tf.pack(fill="both", expand=True)
        cols = ("id", "date", "name", "shape", "f", "a", "sample", "E", "sigma")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", selectmode="browse",
                                 displaycolumns=("id", "name", "shape", "f", "a", "E", "sigma"))
        for c_, t_, w_ in (("id", "ID", 35), ("date", "Дата", 130), ("name", "Название", 150),
                           ("shape", "Форма", 120), ("f", "f, %", 40), ("a", "a, мм", 45),
                           ("sample", "Образец", 190), ("E", "E, МПа", 55), ("sigma", "σ, МПа", 55)):
            self.tree.heading(c_, text=t_)
            self.tree.column(c_, width=w_, anchor="w")
        ts = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ts.set)
        self.tree.pack(side="left", fill="both", expand=True)
        ts.pack(side="left", fill="y")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._db_select())

        rf = ttk.PanedWindow(pw, orient="vertical")
        pw.add(rf, weight=3)
        top = ttk.Frame(rf)
        self.v_dbimg = tk.StringVar()
        self.cb_dbimg = ttk.Combobox(top, textvariable=self.v_dbimg, state="readonly")
        self.cb_dbimg.pack(fill="x")
        self.cb_dbimg.bind("<<ComboboxSelected>>", lambda e: self._db_show_image())
        self.figdb = Figure(figsize=(6, 4), dpi=100)
        self.axdb = self.figdb.add_subplot(111)
        self.axdb.set_axis_off()
        self.cvdb = FigureCanvasTkAgg(self.figdb, master=top)
        self.cvdb.get_tk_widget().pack(fill="both", expand=True)
        rf.add(top, weight=3)
        bot = ttk.Frame(rf)
        self.db_txt = tk.Text(bot, wrap="word", height=10, state="disabled", font=("Courier", 9))
        sb2 = ttk.Scrollbar(bot, command=self.db_txt.yview)
        self.db_txt.configure(yscrollcommand=sb2.set)
        sb2.pack(side="right", fill="y")
        self.db_txt.pack(side="left", fill="both", expand=True)
        rf.add(bot, weight=1)
        self.after(300, self._db_refresh)

    def _clear_plots(self):
        for ax, cv in ((self.ax3d, self.cv3d), (self.axv, self.cvv)):
            ax.clear()
            ax.set_axis_off()
            ax.text2D(0.5, 0.5, "Задайте параметры и нажмите «Рассчитать»", transform=ax.transAxes,
                      ha="center", va="center", color="#777")
            cv.draw_idle()

    # -------------------------------------------------------------- вспомогательное
    def _on_scale(self, val):
        v = int(round(float(val)))
        if self.v_f.get() != str(v):
            self.v_f.set(str(v))

    def _sync_scale(self):
        try:
            v = float(self.v_f.get().replace(",", "."))
            if 1 <= v <= 99:
                self.sc_f.set(v)
        except ValueError:
            pass

    def _toggle_a(self):
        self.e_a.configure(state="disabled" if self.v_auto.get() else "normal")

    def _toggle_sample(self):
        on = self.v_sample.get()
        st = "normal" if on else "disabled"
        for e in self.sample_entries + self.rb_fit:
            e.configure(state=st)
        self.cb_wg.configure(state="readonly" if on else "disabled")
        self.cb_rule.configure(state="readonly" if on else "disabled")
        self.ck_q.configure(state=st)
        self._toggle_quarter()

    def _toggle_quarter(self):
        q = self.v_sample.get() and self.v_quarter.get()
        self.sample_entries[2].configure(state="disabled" if q else ("normal" if self.v_sample.get() else "disabled"))
        self._toggle_freq()

    def _wg_selected(self):
        name = self.v_wg.get().split()[0]
        if name in L.WAVEGUIDES:
            a_, b_, lo, hi = L.WAVEGUIDES[name]
            self.v_W.set(f"{a_:g}")
            self.v_H.set(f"{b_:g}")
            self.v_freq.set(f"{(lo + hi) / 2:g}")

    def _toggle_freq(self):
        st = "normal" if (self.v_usef.get() or (self.v_sample.get() and self.v_quarter.get())) else "disabled"
        self.e_freq.configure(state=st)
        self.e_eps.configure(state=st)

    @staticmethod
    def _num(s, name, lo=None, hi=None):
        try:
            v = float(str(s).replace(",", "."))
        except ValueError:
            raise ValueError(f"Поле «{name}»: введите число")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise ValueError(f"Поле «{name}»: допустимо {lo}..{hi}")
        return v

    def _params(self):
        p = dict(
            shape=SHAPE_BY_LABEL[self.v_shape.get()],
            f=self._num(self.v_f.get(), "f, %", 1, 99) / 100,
            auto=self.v_auto.get(),
            a=None,
            dmin=self._num(self.v_dmin.get(), "Мин. толщина стойки", 0.01, 10),
            gapmin=self._num(self.v_gap.get(), "Мин. просвет", 0.01, 20),
            seg=int(self.v_seg.get()),
            tile=int(self._num(self.v_tile.get(), "Массив N", 0, 4)),
            mc=int(self.v_mc.get()),
            use_freq=self.v_usef.get(), freq=None, eps=None,
            sample=self.v_sample.get(), dims=None, fit=self.v_fit.get(),
            mech=self.v_mech.get(), Es=self._num(self.v_Es.get(), "E материала, МПа", 1, 1e6),
            sigma=self._num(self.v_sig.get(), "σ материала, МПа", 0.1, 1e5),
            nu=self._num(self.v_nu.get(), "ν", 0.05, 0.49), mech_n=int(self.v_mn.get()),
            quarter=False, wg_name="", f0=None, eps_r=None, rule=RULE_BY_LABEL[self.v_rule.get()],
        )
        if p["sample"]:
            wgv = self.v_wg.get().split()[0] if self.v_wg.get() else ""
            p["wg_name"] = wgv if wgv in L.WAVEGUIDES else ""
            p["quarter"] = self.v_quarter.get()
            p["dims"] = (self._num(self.v_W.get(), "Ширина образца", 0.5, 400),
                         self._num(self.v_H.get(), "Высота образца", 0.5, 400),
                         1.0 if p["quarter"] else self._num(self.v_T.get(), "Толщина образца", 0.5, 400))
            if p["quarter"]:
                p["f0"] = self._num(self.v_freq.get(), "Частота f0 (блок «Эффективная среда»)", 0.1, 1000)
                p["eps_r"] = self._num(self.v_eps.get(), "ε смолы (блок «Эффективная среда»)", 1, 100)
        if L.is_voxel(p["shape"]):
            if p["shape"][4:] not in L.VOXEL_SHAPES:
                raise ValueError("Воксельная форма не найдена в библиотеке: " + p["shape"][4:])
            p["f"] = float(L.voxel_array(p["shape"]).mean())            # f задаётся самой фигурой
            self.v_f.set(f"{p['f'] * 100:.2f}")
        if not p["auto"]:
            p["a"] = self._num(self.v_a.get(), "Размер ячейки a", 0.1, 100)
        if p["use_freq"]:
            p["freq"] = self._num(self.v_freq.get(), "Частота", 0.1, 1000)
            p["eps"] = self._num(self.v_eps.get(), "ε", 1, 100)
        return p

    def _set_busy(self, busy, msg=None):
        self.busy = busy
        self.btn_calc.configure(state="disabled" if busy else "normal")
        if busy:
            self.pb.start(12)
        else:
            self.pb.stop()
        if msg:
            self.v_status.set(msg)

    # -------------------------------------------------------------- расчёт
    def on_calc(self):
        if self.busy:
            return
        try:
            p = self._params()
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        self._set_busy(True, "Идёт расчёт…")
        self.btn_save.configure(state="disabled")
        self.btn_save_tile.configure(state="disabled")
        self.btn_save_sample.configure(state="disabled")
        self.btn_db.configure(state="disabled")

        def work():
            try:
                self.q.put(("done", p, compute(p)))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "done":
                    self._show(msg[1], msg[2])
                elif msg[0] == "curve":
                    _, sh, f, d, i, tot = msg
                    if d is not None:
                        self.curve_cache[(sh, round(f, 4))] = d
                    self.v_status.set(f"Расчёт точек графиков: {i}/{tot}")
                    if i == tot or i % 3 == 0:
                        self._draw_curves()
                elif msg[0] == "lydone":
                    self._ly_show(msg[1])
                    self.top.select(self.pg_ly)
                elif msg[0] == "dbstatus":
                    self.v_status.set(msg[1])
                elif msg[0] == "dbdone":
                    self._set_busy(False, f"Сохранено в базу (запись {msg[1]})")
                    self._db_refresh()
                    self.top.select(self.pg_db)
                elif msg[0] == "curve_done":
                    self.btn_gcalc.configure(state="normal")
                    self._set_busy(False, "Графики построены")
                    self._draw_curves()
                    self.top.select(self.pg_str)
                    self.nb_str.select(0)
                elif msg[0] == "smaps":
                    self._show_smaps(msg[1], msg[2])
                elif msg[0] == "text":
                    self._set_busy(False, "Готово")
                    self._put_report(msg[1], target=msg[2] if len(msg) > 2 else "main")
                elif msg[0] == "setf":
                    self.v_f.set(str(msg[1]))
                elif msg[0] == "saved":
                    self._set_busy(False, f"Сохранено: {msg[1]}")
                elif msg[0] == "error":
                    self._set_busy(False, "Ошибка расчёта")
                    if isinstance(msg[1], ValueError):
                        messagebox.showwarning("Невозможно рассчитать", str(msg[1]))
                    else:
                        messagebox.showerror("Ошибка", f"{msg[1]}\n\n{msg[2][-900:]}")
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _show(self, p, res):
        p = res["p"]
        self.last = (p, res)
        self._set_busy(False, "Готово" + ("  (есть предупреждения, см. «Отчёт»)" if res["warns"] else ""))
        self.btn_save.configure(state="normal")
        self.btn_save_tile.configure(state="normal")
        self.btn_save_sample.configure(state="normal" if res["sample"] is not None else "disabled")
        self.btn_db.configure(state="normal")

        # 3D
        ax = self.ax3d
        ax.clear()
        tm = res["tm"]
        tri = tm.vertices[tm.faces]
        shade = 0.55 + 0.45 * np.clip(tm.face_normals @ np.array([0.4, -0.5, 0.75]), 0, 1)
        col = matplotlib.cm.Blues(shade * 0.8)
        ax.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolor="none"))
        lo, hi = tm.bounds
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo)
        ax.set_xlabel("x, мм"); ax.set_ylabel("y, мм"); ax.set_zlabel("z, мм")
        ttl = f"{L.SHAPE_RU[p['shape']]}: f = {p['f'] * 100:.0f} %, a = {res['a']:.2f} мм"
        if res["info"]:
            W, H, T = p["dims"]
            ttl += f"\nобразец {W:g}×{H:g}×{T:g} мм, {res['info']['n_cells']} ячеек"
        ax.set_title(ttl, fontsize=10)
        self.cv3d.draw_idle()

        # воксели
        ax = self.axv
        ax.clear()
        ax.voxels(res["vox"], facecolors=(0.2, 0.45, 0.8, 0.85), edgecolor=(0, 0, 0, 0.15))
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.set_title("Воксели в местах попадания точек (одна ячейка)", fontsize=10)
        self.cvv.draw_idle()

        D.draw_mc_convergence(self.fig_mc, res["mc"][0], res["mc"][1], p["f"], res["f_mesh"])
        self.cv_mc.draw_idle()
        self._put_report(res["report"], switch=False)

    # -------------------------------------------------------------- графики
    def _graph_params(self):
        idx = self.lb_shapes.curselection()
        if not idx:
            raise ValueError("Выберите хотя бы одну форму в списке")
        shapes = [L.SHAPES[i] for i in idx]
        try:
            fs = sorted({float(x.replace(",", ".")) / 100 for x in self.v_gfs.get().replace(";", ",").split(",")
                         if x.strip()})
        except ValueError:
            raise ValueError("Доли f: введите числа через запятую, напр. 10,20,30")
        if not fs or any(not 0.01 <= f <= 0.99 for f in fs):
            raise ValueError("Доли f должны быть в диапазоне 1..99 %")
        return shapes, fs

    def on_curves(self):
        if self.busy:
            return
        try:
            shapes, fs = self._graph_params()
            p = self._params()
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        mech_n = p["mech_n"] if self.v_gmech.get() else 0
        jobs = [(sh, f) for sh in shapes for f in fs
                if not ((sh, round(f, 4)) in self.curve_cache and
                        (not mech_n or "E" in self.curve_cache[(sh, round(f, 4))]))]
        self.curve_stop.clear()
        self._set_busy(True, f"Расчёт точек графиков: 0/{len(jobs)}")
        self.btn_gcalc.configure(state="disabled")
        nu = p["nu"]

        def work():
            for i, (sh, f) in enumerate(jobs, 1):
                if self.curve_stop.is_set():
                    break
                try:
                    d = L.curve_point(sh, f, n_mech=mech_n, nu=nu)
                except Exception:                                    # noqa: BLE001
                    d = None
                self.q.put(("curve", sh, f, d, i, len(jobs)))
            self.q.put(("curve_done",))

        threading.Thread(target=work, daemon=True).start()
        self._draw_curves()

    def _clear_curves(self):
        self.curve_cache.clear()
        self.axg.clear()
        self.axg.set_axis_off()
        self.cvg.draw_idle()

    def _curve_value(self, d, key, p):
        if d is None:
            return None
        if key == "feat":
            return d["feat"]
        if key == "gap":
            return d["gap"]
        if key == "a_min":
            return None if d["closed"] else max(p["dmin"] / d["feat"], p["gapmin"] / d["gap"])
        if "E" not in d:
            return None
        return {"E": d["E"], "E_MPa": d["E"] * p["Es"], "sig_MPa": d["strength"] * p["sigma"],
                "eff": d["eff"], "G_MPa": d["G"] * p["Es"]}[key]

    def _draw_curves(self):
        try:
            p = self._params()
            shapes, fs = self._graph_params()
        except ValueError:
            return
        key, need_mech = self.QUANT[self.v_gq.get()]
        ax = self.axg
        ax.clear()
        have = False
        for sh in shapes:
            xs, ys = [], []
            for f in fs:
                v = self._curve_value(self.curve_cache.get((sh, round(f, 4))), key, p)
                if v is not None:
                    xs.append(f * 100); ys.append(v)
            if xs:
                have = True
                ax.plot(xs, ys, marker="o", label=L.SHAPE_RU[sh])
        if have:
            ax.set_axis_on()
            ax.set_xlabel("Объёмная доля материала f, %")
            ax.set_ylabel(self.v_gq.get())
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            if key == "a_min":
                ax.set_title(f"Ограничения: стойка ≥ {p['dmin']} мм, просвет ≥ {p['gapmin']} мм "
                             "(пропуски - поры замкнуты)", fontsize=9)
        else:
            ax.set_axis_off()
            msg = "Нет данных" if not need_mech else "Нет данных: включите «Считать механику» и нажмите «Построить»"
            ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", color="#777")
        self.cvg.draw_idle()

    def on_curves_csv(self):
        if not self.curve_cache:
            messagebox.showinfo("Данные", "Сначала постройте графики")
            return
        try:
            p = self._params()
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="curves.csv",
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["shape", "f_%", "param_s", "feature/a", "gap/a", "a_min_mm", "E/Es", "E_MPa",
                        "G_MPa", "sigma_MPa", "E/f"])
            for (sh, f), d in sorted(self.curve_cache.items()):
                if d is None:
                    continue
                row = [sh, f"{f * 100:.1f}", f"{d['s']:.4f}", f"{d['feat']:.4f}", f"{d['gap']:.4f}"]
                am = self._curve_value(d, "a_min", p)
                row.append("" if am is None else f"{am:.3f}")
                if "E" in d:
                    row += [f"{d['E']:.4f}", f"{d['E'] * p['Es']:.1f}", f"{d['G'] * p['Es']:.1f}",
                            f"{d['strength'] * p['sigma']:.2f}", f"{d['eff']:.4f}"]
                w.writerow(row)
        self.v_status.set(f"Данные сохранены: {path}")

    # -------------------------------------------------------------- проект и экспорт
    def _vars(self):
        return {"shape": self.v_shape, "f": self.v_f, "auto": self.v_auto, "a": self.v_a,
                "dmin": self.v_dmin, "gap": self.v_gap, "usef": self.v_usef, "freq": self.v_freq,
                "eps": self.v_eps, "seg": self.v_seg, "tile": self.v_tile, "mc": self.v_mc,
                "sample": self.v_sample, "wg": self.v_wg, "quarter": self.v_quarter, "rule": self.v_rule, "W": self.v_W, "H": self.v_H, "T": self.v_T, "fit": self.v_fit,
                "mech": self.v_mech, "Es": self.v_Es, "sig": self.v_sig, "nu": self.v_nu, "mn": self.v_mn,
                "needE": self.v_needE, "gfs": self.v_gfs, "gq": self.v_gq, "gmech": self.v_gmech}

    def _build_menu(self):
        m = tk.Menu(self.master)
        fm = tk.Menu(m, tearoff=0)
        fm.add_command(label="Открыть проект…", command=self.on_open_project)
        fm.add_command(label="Сохранить проект…", command=self.on_save_project)
        fm.add_separator()
        fm.add_command(label="Экспорт 3MF (ячейка)…", command=lambda: self.on_export_3mf(False))
        fm.add_command(label="Экспорт 3MF (образец)…", command=lambda: self.on_export_3mf(True))
        fm.add_separator()
        fm.add_command(label="Выход", command=self.master.destroy)
        m.add_cascade(label="Проект", menu=fm)
        self.master.config(menu=m)

    def on_save_project(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", initialfile="lattice_project.json",
                                            filetypes=[("Проект", "*.json")])
        if not path:
            return
        data = {k: v.get() for k, v in self._vars().items()}
        data["graph_shapes"] = [L.SHAPES[i] for i in self.lb_shapes.curselection()]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        self.v_status.set(f"Проект сохранён: {path}")

    def on_open_project(self):
        path = filedialog.askopenfilename(filetypes=[("Проект", "*.json")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            for k, v in self._vars().items():
                if k in data:
                    v.set(data[k])
            if "graph_shapes" in data:
                self.lb_shapes.selection_clear(0, "end")
                for sh in data["graph_shapes"]:
                    if sh in L.SHAPES:
                        self.lb_shapes.selection_set(L.SHAPES.index(sh))
            self._toggle_a(); self._toggle_sample(); self._toggle_freq()
            self.v_status.set(f"Проект загружен: {path}")
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Ошибка", f"Не удалось открыть проект: {e}")

    def on_export_3mf(self, sample):
        if not self.last:
            messagebox.showinfo("Экспорт", "Сначала выполните расчёт")
            return
        p, res = self.last
        man = res["sample"] if sample else res["cell"]
        if man is None:
            messagebox.showinfo("Экспорт", "Образец не рассчитан: включите режим «Образец» и нажмите «Рассчитать»")
            return
        tag = self._default_name() + ("_sample" if sample else "")
        path = filedialog.asksaveasfilename(defaultextension=".3mf", initialfile=tag + ".3mf",
                                            filetypes=[("3MF", "*.3mf")])
        if not path:
            return
        self._set_busy(True, "Запись 3MF…")

        def work():
            try:
                L.export_3mf(L.to_trimesh(man), path, tag)
                self.q.put(("saved", path))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    # -------------------------------------------------------------- многослойная структура
    def _scrollable(self, parent, width):
        """Прокручиваемая панель: ширина подстраивается под содержимое (не меньше width), область прокрутки
        не центрируется, полоса прокрутки видна, когда содержимое выше окна."""
        cv = tk.Canvas(parent, width=width, highlightthickness=0)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        cv.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(cv, padding=(6, 6, 6, 6))
        win = cv.create_window((0, 0), window=inner, anchor="nw")

        def fit(_e=None):
            w = max(inner.winfo_reqwidth() or 1, width)
            h = max(inner.winfo_reqheight() or 1, cv.winfo_height() or 1)
            cv.configure(scrollregion=(0, 0, w, h))
            if int(cv.cget("width") or 0) != w:
                cv.configure(width=w)
            cv.itemconfigure(win, width=w)
        inner.bind("<Configure>", fit)
        cv.bind("<Configure>", fit)

        def wheel(e):
            cv.yview_scroll(int(-1 * (e.delta / 120)) if e.delta else (1 if e.num == 5 else -1), "units")
        cv.bind("<Enter>", lambda e: [cv.bind_all(ev, wheel) for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>")])
        cv.bind("<Leave>", lambda e: [cv.unbind_all(ev) for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>")])
        return inner

    def _build_layers_tab(self, tab):
        pw = ttk.PanedWindow(tab, orient="horizontal")
        pw.pack(fill="both", expand=True)
        lf = ttk.Frame(pw)
        inner = self._scrollable(lf, 430)
        pw.add(lf, weight=0)

        def box(title):
            b = ttk.LabelFrame(inner, text=title, padding=6)
            b.pack(fill="x", pady=(0, 6))
            b.columnconfigure(1, weight=1)
            return b

        # --- слои
        b = box("Слои (слой 1 - со стороны падающей волны)")
        cols = ("n", "shape", "f", "T", "a", "au", "nz")
        self.ly_tree = ttk.Treeview(b, columns=cols, show="headings", height=7, selectmode="browse")
        for c_, t_, w_ in (("n", "№", 28), ("shape", "Форма", 130), ("f", "f, %", 42), ("T", "T, мм", 48),
                           ("a", "a задано", 62), ("au", "a расч.", 52), ("nz", "яч. z", 40)):
            self.ly_tree.heading(c_, text=t_)
            self.ly_tree.column(c_, width=w_, anchor="w")
        self.ly_tree.grid(row=0, column=0, columnspan=4, sticky="ew")
        self.ly_tree.bind("<<TreeviewSelect>>", lambda e: self._ly_select())
        self.vl_shape = tk.StringVar(value=LABELS[0])
        self.vl_f, self.vl_T, self.vl_a = tk.StringVar(value="30"), tk.StringVar(value="2.0"), tk.StringVar(value="")
        ttk.Label(b, text="Форма").grid(row=1, column=0, sticky="w", pady=(6, 0))
        cb_ = ttk.Combobox(b, textvariable=self.vl_shape, values=LABELS, state="readonly", width=24)
        cb_.grid(row=1, column=1, columnspan=3, sticky="ew", pady=(6, 0), padx=(6, 0))
        self._shape_cbs.append(cb_)
        for r_, (lab, var) in enumerate((("f слоя, %", self.vl_f), ("Толщина слоя, мм", self.vl_T),
                                         ("a, мм (пусто = авто)", self.vl_a)), start=2):
            ttk.Label(b, text=lab).grid(row=r_, column=0, sticky="w")
            ttk.Entry(b, textvariable=var, width=8).grid(row=r_, column=1, sticky="w", padx=(6, 0), pady=1)
        bf = ttk.Frame(b)
        bf.grid(row=5, column=0, columnspan=4, sticky="ew", pady=(4, 0))
        for txt, cmd in (("Добавить", self._ly_add), ("Применить", self._ly_apply), ("Дублировать", self._ly_dup),
                         ("Удалить", self._ly_del), ("↑", lambda: self._ly_move(-1)), ("↓", lambda: self._ly_move(1)),
                         ("Очистить", self._ly_clear)):
            ttk.Button(bf, text=txt, command=cmd, width=len(txt) + 2 if len(txt) > 1 else 3).pack(side="left", padx=1)

        # --- градиент
        b = box("Генератор градиента (заполняет таблицу слоёв)")
        self.vg_shape = tk.StringVar(value=LABELS[0])
        self.vg_f0, self.vg_f1, self.vg_n = tk.StringVar(value="15"), tk.StringVar(value="60"), tk.StringVar(value="5")
        self.vg_T, self.vg_p = tk.StringVar(value="8.0"), tk.StringVar(value="2.0")
        self.vg_prof = tk.StringVar(value=Y.PROFILES["eps_exp"])
        ttk.Label(b, text="Форма").grid(row=0, column=0, sticky="w")
        cb_ = ttk.Combobox(b, textvariable=self.vg_shape, values=LABELS, state="readonly", width=24)
        cb_.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self._shape_cbs.append(cb_)
        for r_, (lab, var) in enumerate((("f слоя 1 (у воздуха), %", self.vg_f0), ("f последнего слоя, %", self.vg_f1),
                                         ("Число слоёв", self.vg_n), ("Полная толщина, мм", self.vg_T)), start=1):
            ttk.Label(b, text=lab).grid(row=r_, column=0, sticky="w")
            ttk.Entry(b, textvariable=var, width=8).grid(row=r_, column=1, sticky="w", padx=(6, 0), pady=1)
        ttk.Label(b, text="Профиль").grid(row=5, column=0, sticky="w")
        ttk.Combobox(b, textvariable=self.vg_prof, values=list(Y.PROFILES.values()), state="readonly",
                     width=34).grid(row=5, column=1, sticky="ew", padx=(6, 0))
        ttk.Label(b, text="Показатель p (степенной)").grid(row=6, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.vg_p, width=8).grid(row=6, column=1, sticky="w", padx=(6, 0), pady=1)
        ttk.Button(b, text="Сгенерировать слои", command=self._ly_generate).grid(
            row=7, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        # --- образец
        b = box("Образец")
        self.vl_wg = tk.StringVar(value=WG_VALUES[0])
        ttk.Label(b, text="Волновод").grid(row=0, column=0, sticky="w")
        cbw = ttk.Combobox(b, textvariable=self.vl_wg, values=WG_VALUES, state="readonly", width=30)
        cbw.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        cbw.bind("<<ComboboxSelected>>", lambda e: self._ly_wg())
        self.vl_W, self.vl_H = tk.StringVar(value="22.86"), tk.StringVar(value="10.16")
        for r_, (lab, var) in enumerate((("Ширина, мм", self.vl_W), ("Высота, мм", self.vl_H)), start=1):
            ttk.Label(b, text=lab).grid(row=r_, column=0, sticky="w")
            ttk.Entry(b, textvariable=var, width=8).grid(row=r_, column=1, sticky="w", padx=(6, 0), pady=1)
        self.vl_common = tk.BooleanVar(value=True)
        ttk.Checkbutton(b, text="Единый размер ячейки a для всех слоёв (рекомендуется: слои связаны)",
                        variable=self.vl_common).grid(row=3, column=0, columnspan=2, sticky="w")
        self.vl_fit = tk.StringVar(value="stretch")
        ttk.Radiobutton(b, text="Целые ячейки (слегка растянуть)", variable=self.vl_fit, value="stretch").grid(
            row=4, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(b, text="Обрезать по размерам", variable=self.vl_fit, value="clip").grid(
            row=5, column=0, columnspan=2, sticky="w")

        b = box("Ограничения печати (общие для всех разделов)")
        ttk.Label(b, text="Мин. толщина стойки, мм").grid(row=0, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.v_dmin, width=8).grid(row=0, column=1, sticky="w", padx=(6, 0), pady=1)
        ttk.Label(b, text="Мин. просвет, мм").grid(row=1, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.v_gap, width=8).grid(row=1, column=1, sticky="w", padx=(6, 0), pady=1)
        ttk.Label(b, text="Сегментов окружности").grid(row=2, column=0, sticky="w")
        ttk.Combobox(b, textvariable=self.v_seg, values=["24", "32", "48", "64", "96", "128"], state="readonly",
                     width=6).grid(row=2, column=1, sticky="w", padx=(6, 0), pady=1)

        # --- ЭМ
        b = box("ЭМ-оценка (метод матриц передачи)")
        self.ve_eps, self.ve_tan = self.v_eps, tk.StringVar(value="0.02")      # ε смолы - общая с разделом «Эффективная среда»
        self.ve_rule = self.v_rule
        self.ve_mode = tk.StringVar(value="Образец в линии: S11, S21")
        self.ve_wave = tk.StringVar(value="H10 в волноводе")
        self.ve_f0, self.ve_f1, self.ve_np = tk.StringVar(value="8.2"), tk.StringVar(value="12.4"), tk.StringVar(value="121")
        rows = (("ε′ смолы", ttk.Entry, self.ve_eps, {}), ("tg δ смолы", ttk.Entry, self.ve_tan, {}),
                ("f мин, ГГц", ttk.Entry, self.ve_f0, {}), ("f макс, ГГц", ttk.Entry, self.ve_f1, {}),
                ("Точек", ttk.Entry, self.ve_np, {}))
        r_ = 0
        for lab, cls, var, kw in rows:
            ttk.Label(b, text=lab).grid(row=r_, column=0, sticky="w")
            cls(b, textvariable=var, width=8, **kw).grid(row=r_, column=1, sticky="w", padx=(6, 0), pady=1)
            r_ += 1
        for lab, var, vals in (("Формула ε эфф.", self.ve_rule, list(L.EPS_RULES.values())),
                               ("Режим", self.ve_mode, ["Образец в линии: S11, S21", "Металлическая стенка за образцом"]),
                               ("Волна", self.ve_wave, ["H10 в волноводе", "Плоская волна (нормально)"])):
            ttk.Label(b, text=lab).grid(row=r_, column=0, sticky="w")
            ttk.Combobox(b, textvariable=var, values=vals, state="readonly", width=32).grid(
                row=r_, column=1, sticky="ew", padx=(6, 0), pady=1)
            r_ += 1

        # --- кнопки
        self.btn_ly = ttk.Button(inner, text="Рассчитать план слоёв и ЭМ (быстро)",
                                 command=lambda: self.on_ly_calc(False))
        self.btn_ly.pack(fill="x", pady=2, ipady=2)
        self.btn_ly3d = ttk.Button(inner, text="Построить 3D-модель стека", command=lambda: self.on_ly_calc(True))
        self.btn_ly3d.pack(fill="x", pady=2, ipady=2)
        self.btn_lysave = ttk.Button(inner, text="Сохранить STL стека…", command=lambda: self.on_ly_save("stl"),
                                     state="disabled")
        self.btn_lysave.pack(fill="x", pady=2)
        self.btn_ly3mf = ttk.Button(inner, text="Экспорт 3MF стека…", command=lambda: self.on_ly_save("3mf"),
                                    state="disabled")
        self.btn_ly3mf.pack(fill="x", pady=2)
        fb = ttk.Frame(inner)
        fb.pack(fill="x", pady=2)
        ttk.Button(fb, text="Стек → JSON…", command=self._ly_save_json).pack(side="left", expand=True, fill="x")
        ttk.Button(fb, text="JSON → стек…", command=self._ly_load_json).pack(side="left", expand=True, fill="x")

        # --- правая часть
        rf = ttk.Frame(pw)
        pw.add(rf, weight=1)
        sub = ttk.Notebook(rf)
        sub.pack(fill="both", expand=True)
        self.ly_nb = sub
        t = ttk.Frame(sub); sub.add(t, text="3D-модель")
        self.fig_l3 = Figure(figsize=(6, 6), dpi=100)
        self.ax_l3 = self.fig_l3.add_subplot(111, projection="3d")
        self.cv_l3 = FigureCanvasTkAgg(self.fig_l3, master=t)
        self.cv_l3.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cv_l3, t).update()
        self.ax_l3.set_axis_off()
        t = ttk.Frame(sub); sub.add(t, text="Профиль f(z), ε(z)")
        self.fig_lp = Figure(figsize=(6, 6), dpi=100)
        self.cv_lp = FigureCanvasTkAgg(self.fig_lp, master=t)
        self.cv_lp.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cv_lp, t).update()
        t = ttk.Frame(sub); sub.add(t, text="Отражение / S-параметры")
        self.fig_ls = Figure(figsize=(6, 6), dpi=100)
        self.cv_ls = FigureCanvasTkAgg(self.fig_ls, master=t)
        self.cv_ls.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cv_ls, t).update()
        t = ttk.Frame(sub); sub.add(t, text="Отчёт")
        self.ly_txt = tk.Text(t, wrap="word", font=("Courier", 10), padx=8, pady=8, state="disabled")
        sb = ttk.Scrollbar(t, command=self.ly_txt.yview)
        self.ly_txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.ly_txt.pack(side="left", fill="both", expand=True)
        self.ly_txt.tag_configure("warn", foreground="#b00020")
        self._ly_generate(silent=True)

    # --- таблица слоёв
    def _ly_read_form(self):
        f = self._num(self.vl_f.get(), "f слоя, %", 1, 99) / 100
        T = self._num(self.vl_T.get(), "Толщина слоя, мм", 0.1, 200)
        a = self.vl_a.get().strip()
        a = self._num(a, "a, мм", 0.1, 100) if a else None
        return dict(shape=SHAPE_BY_LABEL[self.vl_shape.get()], f=f, thickness=T, a=a)

    def _ly_refresh(self, select=None, plan=None):
        self.ly_tree.delete(*self.ly_tree.get_children())
        for i, ly in enumerate(self.layers):
            au = nz = ""
            if plan and len(plan) == len(self.layers):
                au, nz = f"{plan[i]['a']:.2f}", str(plan[i]["nz"])
            self.ly_tree.insert("", "end", iid=str(i), values=(
                i + 1, L.SHAPE_RU[ly["shape"]], f"{ly['f'] * 100:g}", f"{ly['thickness']:g}",
                f"{ly['a']:g}" if ly["a"] else "авто", au, nz))
        if select is not None and 0 <= select < len(self.layers):
            self.ly_tree.selection_set(str(select))

    def _ly_sel(self):
        s = self.ly_tree.selection()
        return int(s[0]) if s else None

    def _ly_select(self):
        i = self._ly_sel()
        if i is None:
            return
        ly = self.layers[i]
        self.vl_shape.set(L.SHAPE_RU[ly["shape"]])
        self.vl_f.set(f"{ly['f'] * 100:g}")
        self.vl_T.set(f"{ly['thickness']:g}")
        self.vl_a.set(f"{ly['a']:g}" if ly["a"] else "")

    def _ly_add(self):
        try:
            self.layers.append(self._ly_read_form())
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        self._ly_refresh(len(self.layers) - 1)

    def _ly_apply(self):
        i = self._ly_sel()
        if i is None:
            messagebox.showinfo("Слои", "Выберите слой в таблице")
            return
        try:
            self.layers[i] = self._ly_read_form()
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        self._ly_refresh(i)

    def _ly_dup(self):
        i = self._ly_sel()
        if i is not None:
            self.layers.insert(i + 1, dict(self.layers[i]))
            self._ly_refresh(i + 1)

    def _ly_del(self):
        i = self._ly_sel()
        if i is not None:
            del self.layers[i]
            self._ly_refresh(min(i, len(self.layers) - 1))

    def _ly_move(self, d):
        i = self._ly_sel()
        if i is None or not 0 <= i + d < len(self.layers):
            return
        self.layers[i], self.layers[i + d] = self.layers[i + d], self.layers[i]
        self._ly_refresh(i + d)

    def _ly_clear(self):
        self.layers = []
        self._ly_refresh()

    def _ly_wg(self):
        name = self.vl_wg.get().split()[0]
        if name in L.WAVEGUIDES:
            a_, b_, lo, hi = L.WAVEGUIDES[name]
            self.vl_W.set(f"{a_:g}"); self.vl_H.set(f"{b_:g}")
            self.ve_f0.set(f"{lo:g}"); self.ve_f1.set(f"{hi:g}")

    def _ly_generate(self, silent=False):
        try:
            f0 = self._num(self.vg_f0.get(), "f слоя 1, %", 1, 99) / 100
            f1 = self._num(self.vg_f1.get(), "f последнего слоя, %", 1, 99) / 100
            n = int(self._num(self.vg_n.get(), "Число слоёв", 1, 40))
            T = self._num(self.vg_T.get(), "Полная толщина, мм", 0.2, 400)
            pw_ = self._num(self.vg_p.get(), "p", 0.1, 10)
            prof = {v: k for k, v in Y.PROFILES.items()}[self.vg_prof.get()]
            eps = self._num(self.ve_eps.get(), "ε′ смолы", 1, 100)
            rule = RULE_BY_LABEL[self.ve_rule.get()]
        except ValueError as e:
            if not silent:
                messagebox.showerror("Ошибка ввода", str(e))
            return
        fs = Y.gradient_fs(f0, f1, n, prof, pw_, eps, rule)
        shape = SHAPE_BY_LABEL[self.vg_shape.get()]
        self.layers = [dict(shape=shape, f=f, thickness=T / n, a=None) for f in fs]
        self._ly_refresh()

    # --- расчёт
    def _ly_params(self):
        W = self._num(self.vl_W.get(), "Ширина, мм", 0.5, 400)
        H = self._num(self.vl_H.get(), "Высота, мм", 0.5, 400)
        if not self.layers:
            raise ValueError("Таблица слоёв пуста: добавьте слои или сгенерируйте градиент")
        eps = self._num(self.ve_eps.get(), "ε′ смолы", 1, 100)
        tan = self._num(self.ve_tan.get(), "tg δ", 0, 5)
        return dict(
            layers=[dict(x) for x in self.layers], W=W, H=H,
            dmin=self._num(self.v_dmin.get(), "Мин. толщина стойки", 0.01, 10),
            gapmin=self._num(self.v_gap.get(), "Мин. просвет", 0.01, 20),
            seg=int(self.v_seg.get()), common=self.vl_common.get(), fit=self.vl_fit.get(),
            eps=complex(eps, -eps * tan), rule=RULE_BY_LABEL[self.ve_rule.get()],
            mode="twoport" if self.ve_mode.get().startswith("Образец") else "metal",
            wave="te10" if self.ve_wave.get().startswith("H10") else "plane",
            f0=self._num(self.ve_f0.get(), "f мин", 0.1, 1000), f1=self._num(self.ve_f1.get(), "f макс", 0.1, 1000),
            npts=int(self._num(self.ve_np.get(), "Точек", 5, 2000)))

    def on_ly_calc(self, build):
        if self.busy:
            return
        try:
            q = self._ly_params()
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        if q["f1"] <= q["f0"]:
            messagebox.showerror("Ошибка ввода", "f макс должна быть больше f мин")
            return
        self._set_busy(True, "Расчёт слоистой структуры…")

        def work():
            try:
                seg = q["seg"] if build else min(q["seg"], 32)
                plan, warns = Y.plan_layers(q["layers"], q["dmin"], q["gapmin"], q["common"], 32 if not build else seg)
                man = tm = info = None
                if build:
                    self.q.put(("dbstatus", "Сборка единой модели слоёв…"))
                    man, info = Y.build_stack(plan, q["W"], q["H"], q["fit"], seg)
                    tm = L.to_trimesh(man)
                    if len(tm.faces) > 40000:
                        try:
                            tm = tm.simplify_quadric_decimation(face_count=40000)
                        except Exception:                            # noqa: BLE001
                            pass
                fr = np.linspace(q["f0"], q["f1"], q["npts"])
                em = Y.tmm(plan, q["eps"], q["rule"], fr, q["mode"], q["wave"], q["W"])
                rep = Y.plan_text(plan, warns, q["W"], q["H"], info, q["eps"], q["rule"])
                self.q.put(("lydone", dict(plan=plan, warns=warns, man=man, tm=tm, info=info, em=em, q=q,
                                           report="\n".join(rep), built=build)))
            except ValueError as e:
                self.q.put(("error", e, ""))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def _ly_show(self, r):
        self._set_busy(False, "Готово" + (" (есть предупреждения)" if r["warns"] else ""))
        plan, q, em = r["plan"], r["q"], r["em"]
        if r["built"]:
            self.ly_res = r
            self.btn_lysave.configure(state="normal")
            self.btn_ly3mf.configure(state="normal")
        else:
            self.ly_res = None
            self.btn_lysave.configure(state="disabled")
            self.btn_ly3mf.configure(state="disabled")
        self._ly_refresh(plan=plan)
        # 3D
        if r["built"]:
            ax = self.ax_l3
            ax.clear()
            tm = r["tm"]
            tri = tm.vertices[tm.faces]
            shade = 0.55 + 0.45 * np.clip(tm.face_normals @ np.array([0.4, -0.5, 0.75]), 0, 1)
            ax.add_collection3d(Poly3DCollection(tri, facecolors=matplotlib.cm.Blues(shade * 0.8), edgecolor="none"))
            lo, hi = tm.bounds
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
            ax.set_box_aspect(hi - lo)
            ax.set_xlabel("x, мм"); ax.set_ylabel("y, мм"); ax.set_zlabel("z, мм (толщина)")
            ax.set_title(f"{len(plan)} слоёв, T = {plan[-1]['z1']:.2f} мм, f всего = {r['info']['f_total'] * 100:.1f} %",
                         fontsize=10)
            self.cv_l3.draw_idle()
        # профиль
        fig = self.fig_lp
        fig.clear()
        edges = [plan[0]["z0"]] + [x["z1"] for x in plan]
        a1 = fig.add_subplot(211)
        a1.stairs([x["f"] * 100 for x in plan], edges, color="C0", lw=2)
        a1.set_ylabel("f, %")
        a1.set_ylim(0, 100)
        a1.grid(alpha=0.3)
        a1.set_title("Профиль структуры по толщине (слой 1 - у падающей волны)", fontsize=10)
        a2 = fig.add_subplot(212, sharex=a1)
        a2.stairs([e.real for e in em["eps"]], edges, color="C1", lw=2)
        a2.set_ylabel("ε′ эфф. (оценка)", color="C1")
        a2.set_xlabel("z, мм")
        a2.grid(alpha=0.3)
        a3 = a2.twinx()
        a3.stairs([-e.imag for e in em["eps"]], edges, color="C3", lw=1.5, ls="--")
        a3.set_ylabel("ε″ эфф.", color="C3")
        self.cv_lp.draw_idle()
        # S-параметры
        fig = self.fig_ls
        fig.clear()
        ax = fig.add_subplot(111)
        with np.errstate(divide="ignore"):
            s11 = 20 * np.log10(np.abs(em["S11"]) + 1e-12)
        ax.plot(em["f"], s11, label="|S11|, дБ" if q["mode"] == "twoport" else "|Γ|, дБ (отражение)")
        if q["mode"] == "twoport":
            ax.plot(em["f"], 20 * np.log10(np.abs(em["S21"]) + 1e-12), label="|S21|, дБ")
        ax.set_xlabel("Частота, ГГц")
        ax.set_ylabel("дБ")
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(em["f"], em["A"], "k--", label="Поглощение 1−|S11|²" + ("−|S21|²" if q["mode"] == "twoport" else ""))
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("Доля поглощённой мощности")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
        ax.set_title("ТММ по эффективной ε слоёв (грубая оценка, " +
                     ("H10" if q["wave"] == "te10" else "плоская волна") + ")", fontsize=10)
        self.cv_ls.draw_idle()
        # отчёт
        self.ly_txt.configure(state="normal")
        self.ly_txt.delete("1.0", "end")
        for line in r["report"].split("\n"):
            self.ly_txt.insert("end", line + "\n", "warn" if line.startswith("ВНИМАНИЕ") else ())
        self.ly_txt.configure(state="disabled")
        self.ly_nb.select(0 if r["built"] else 1)

    def on_ly_save(self, kind):
        r = self.ly_res
        if not r:
            messagebox.showinfo("Экспорт", "Сначала постройте 3D-модель стека")
            return
        tag = f"stack_{len(r['plan'])}layers_{r['q']['W']:g}x{r['q']['H']:g}x{r['plan'][-1]['z1']:.1f}"
        path = filedialog.asksaveasfilename(defaultextension="." + kind, initialfile=f"{tag}.{kind}",
                                            filetypes=[(kind.upper(), "*." + kind)])
        if not path:
            return
        self._set_busy(True, "Запись файла стека…")

        def work():
            try:
                tmf = L.to_trimesh(r["man"])
                if kind == "stl":
                    tmf.export(path)
                else:
                    L.export_3mf(tmf, path, tag)
                self.q.put(("saved", path))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def _ly_save_json(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", initialfile="stack.json",
                                            filetypes=[("Стек слоёв", "*.json")])
        if not path:
            return
        data = dict(layers=self.layers, W=self.vl_W.get(), H=self.vl_H.get(), common=self.vl_common.get(),
                    fit=self.vl_fit.get(), eps=self.ve_eps.get(), tan=self.ve_tan.get(), rule=self.ve_rule.get(),
                    mode=self.ve_mode.get(), wave=self.ve_wave.get(), f0=self.ve_f0.get(), f1=self.ve_f1.get(),
                    npts=self.ve_np.get(), wg=self.vl_wg.get())
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        self.v_status.set(f"Стек сохранён: {path}")

    def _ly_load_json(self):
        path = filedialog.askopenfilename(filetypes=[("Стек слоёв", "*.json")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            self.layers = [dict(x) for x in d["layers"]]
            for var, key in ((self.vl_W, "W"), (self.vl_H, "H"), (self.vl_common, "common"), (self.vl_fit, "fit"),
                             (self.ve_eps, "eps"), (self.ve_tan, "tan"), (self.ve_rule, "rule"), (self.ve_mode, "mode"),
                             (self.ve_wave, "wave"), (self.ve_f0, "f0"), (self.ve_f1, "f1"), (self.ve_np, "npts"),
                             (self.vl_wg, "wg")):
                if key in d:
                    var.set(d[key])
            self._ly_refresh()
            self.v_status.set(f"Стек загружен: {path}")
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Ошибка", f"Не удалось открыть стек: {e}")

    # -------------------------------------------------------------- конструктор ячейки (воксели)
    VX_PX = 520
    VX_AXES = ["Z  (слои - сечения XY)", "X  (слои - сечения YZ)", "Y  (слои - сечения XZ)"]
    VX_AX_INFO = {2: ("z", "x", "y"), 0: ("x", "y", "z"), 1: ("y", "x", "z")}   # ось слоя, по горизонтали, по вертикали

    def _refresh_shapes(self):
        _rebuild_labels()
        for cb in self._shape_cbs:
            cb.configure(values=LABELS)

    def _build_voxel_page(self, page):
        pw = ttk.PanedWindow(page, orient="horizontal")
        pw.pack(fill="both", expand=True)
        lf = ttk.Frame(pw)
        inner = self._scrollable(lf, 400)
        pw.add(lf, weight=0)

        def box(title):
            b = ttk.LabelFrame(inner, text=title, padding=6)
            b.pack(fill="x", pady=(0, 6))
            b.columnconfigure(1, weight=1)
            return b

        # --- фигура
        b = box("Фигура и размер вокселя")
        self.vx_name = tk.StringVar(value="моя ячейка")
        self.vx_N = tk.StringVar(value=str(self.ed.N))
        self.vx_v = tk.StringVar(value="0.25")
        self.vx_info = tk.StringVar(value="")
        ttk.Label(b, text="Название").grid(row=0, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.vx_name).grid(row=0, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=1)
        ttk.Label(b, text="Вокселей по ребру N").grid(row=1, column=0, sticky="w")
        ttk.Spinbox(b, from_=V.MIN_N, to=V.MAX_N, textvariable=self.vx_N, width=6).grid(
            row=1, column=1, sticky="w", padx=(6, 0), pady=1)
        ttk.Button(b, text="Применить N", command=self._vx_apply_N).grid(row=1, column=2, sticky="e")
        ttk.Label(b, text="Размер вокселя v, мм").grid(row=2, column=0, sticky="w")
        e_ = ttk.Entry(b, textvariable=self.vx_v, width=8)
        e_.grid(row=2, column=1, sticky="w", padx=(6, 0), pady=1)
        self.vx_v.trace_add("write", lambda *_: self._vx_update_info())
        ttk.Label(b, text="Плоскость рисования").grid(row=3, column=0, sticky="w")
        self.vx_axis = tk.StringVar(value=self.VX_AXES[0])
        cb_ax = ttk.Combobox(b, textvariable=self.vx_axis, values=self.VX_AXES, state="readonly", width=22)
        cb_ax.grid(row=3, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=1)
        cb_ax.bind("<<ComboboxSelected>>", lambda e: self._vx_axis_changed())
        ttk.Label(b, textvariable=self.vx_info, foreground="#333", wraplength=360, justify="left").grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))

        # --- рисование
        b = box("Рисование")
        ttk.Label(b, text="ЛКМ - по выбранному инструменту, ПКМ - обратное действие, колесо мыши - смена слоя",
                  foreground="#777", wraplength=370).grid(row=6, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.vx_tool = tk.StringVar(value="add")
        ttk.Radiobutton(b, text="Добавлять воксели", variable=self.vx_tool, value="add").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(b, text="Стирать", variable=self.vx_tool, value="erase").grid(row=0, column=1, sticky="w")
        self.vx_mx, self.vx_my, self.vx_mz = tk.BooleanVar(value=False), tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.vx_cub = tk.BooleanVar(value=False)
        sf = ttk.Frame(b)
        sf.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Label(sf, text="Симметрия:").pack(side="left")
        for txt, var in (("X", self.vx_mx), ("Y", self.vx_my), ("Z", self.vx_mz)):
            ttk.Checkbutton(sf, text="зеркало " + txt, variable=var, command=self._vx_sym).pack(side="left", padx=2)
        ttk.Checkbutton(b, text="Полная кубическая симметрия (48 преобразований)", variable=self.vx_cub,
                        command=self._vx_sym).grid(row=2, column=0, columnspan=2, sticky="w")
        self.vx_ghost = tk.BooleanVar(value=True)
        ttk.Checkbutton(b, text="Подсвечивать слой ниже", variable=self.vx_ghost,
                        command=self._vx_recolor).grid(row=3, column=0, columnspan=2, sticky="w")
        lb = ttk.Frame(b)
        lb.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        for txt, cmd in (("▼ слой ниже", lambda: self._vx_layer(-1)), ("▲ слой выше", lambda: self._vx_layer(1))):
            ttk.Button(lb, text=txt, command=cmd).pack(side="left", expand=True, fill="x", padx=1)
        ob = ttk.Frame(b)
        ob.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        for i, (txt, cmd) in enumerate((("Отменить", self._vx_undo), ("Очистить слой", lambda: self._vx_op("clear_layer")),
                                        ("Залить слой", lambda: self._vx_op("fill_layer")),
                                        ("Копия слоя выше", lambda: self._vx_op("copy_up")),
                                        ("Копия слоя ниже", lambda: self._vx_op("copy_down")),
                                        ("Очистить всё", lambda: self._vx_op("clear_all")),
                                        ("Инвертировать", lambda: self._vx_op("invert")))):
            ttk.Button(ob, text=txt, command=cmd).grid(row=i // 2, column=i % 2, sticky="ew", padx=1, pady=1)
        ob.columnconfigure(0, weight=1)
        ob.columnconfigure(1, weight=1)

        # --- готовые формы ячеек
        b = box("Готовые формы элементарных ячеек")
        self.vx_gshape = tk.StringVar(value=L.SHAPE_RU["gyroid_sheet"])
        self.vx_gp = tk.StringVar(value="30")
        ttk.Label(b, text="Форма").grid(row=0, column=0, sticky="w")
        ttk.Combobox(b, textvariable=self.vx_gshape, values=[L.SHAPE_RU[k] for k in L.SHAPES], state="readonly",
                     width=26).grid(row=0, column=1, sticky="ew", padx=(6, 0))
        ttk.Label(b, text="Доля материала f, %").grid(row=1, column=0, sticky="w")
        ttk.Entry(b, textvariable=self.vx_gp, width=8).grid(row=1, column=1, sticky="w", padx=(6, 0), pady=1)
        ttk.Button(b, text="Загрузить в редактор (оцифровать в воксели)", command=self._vx_load_builtin).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Label(b, text="Заменяет текущую фигуру; чем больше N, тем точнее форма (лучше N ≥ 12).",
                  foreground="#777", wraplength=360).grid(row=3, column=0, columnspan=2, sticky="w")

        # --- библиотека
        b = box("Библиотека форм (используются во всех разделах)")
        lbf = ttk.Frame(b)
        lbf.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.vx_lib = tk.Listbox(lbf, height=5, exportselection=False)
        self.vx_lib.pack(side="left", fill="both", expand=True)
        for txt, cmd in (("Сохранить текущую", self._vx_save), ("Загрузить в редактор", self._vx_load),
                         ("Удалить", self._vx_delete), ("Использовать в расчётах →", self._vx_use)):
            ttk.Button(b, text=txt, command=cmd).grid(sticky="ew", columnspan=2, pady=1)
        ttk.Label(b, text="Файлы библиотеки: папка custom_shapes рядом с программой", foreground="#777").grid(
            columnspan=2, sticky="w")

        # --- анализ и экспорт
        b = box("Проверка и экспорт")
        ttk.Button(b, text="Проверить связность и поры", command=self._vx_analyze).grid(
            row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(b, text="Экспорт STL…", command=lambda: self._vx_export("stl")).grid(row=1, column=0, sticky="ew", padx=1, pady=1)
        ttk.Button(b, text="Экспорт 3MF…", command=lambda: self._vx_export("3mf")).grid(row=1, column=1, sticky="ew", padx=1, pady=1)

        # --- правая часть
        rv = ttk.PanedWindow(pw, orient="vertical")
        pw.add(rv, weight=1)
        top = ttk.PanedWindow(rv, orient="horizontal")
        rv.add(top, weight=4)
        cf = ttk.Frame(top, padding=6)
        top.add(cf, weight=0)
        self.vx_layer_lbl = tk.StringVar(value="")
        ttk.Label(cf, textvariable=self.vx_layer_lbl, font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        self.vx_cv = tk.Canvas(cf, width=self.VX_PX, height=self.VX_PX, bg="white", highlightthickness=1)
        self.vx_cv.pack()
        self.vx_hint = tk.StringVar(value="")
        ttk.Label(cf, textvariable=self.vx_hint, foreground="#777").pack(anchor="w")
        cv = self.vx_cv
        cv.bind("<Button-1>", lambda e: self._vx_mouse(e, True, start=True))
        cv.bind("<B1-Motion>", lambda e: self._vx_mouse(e, True))
        cv.bind("<ButtonRelease-1>", lambda e: self._vx_release())
        for b_ in ("<Button-3>", "<Button-2>"):
            cv.bind(b_, lambda e: self._vx_mouse(e, False, start=True))
        for b_ in ("<B3-Motion>", "<B2-Motion>"):
            cv.bind(b_, lambda e: self._vx_mouse(e, False))
        for b_ in ("<ButtonRelease-3>", "<ButtonRelease-2>"):
            cv.bind(b_, lambda e: self._vx_release())
        cv.bind("<MouseWheel>", lambda e: self._vx_layer(1 if e.delta > 0 else -1))
        cv.bind("<Button-4>", lambda e: self._vx_layer(1))
        cv.bind("<Button-5>", lambda e: self._vx_layer(-1))
        vf = ttk.Frame(top)
        top.add(vf, weight=1)
        self.fig_vx = Figure(figsize=(5, 5), dpi=100)
        self.ax_vx = self.fig_vx.add_subplot(111, projection="3d")
        self.cv_vx3 = FigureCanvasTkAgg(self.fig_vx, master=vf)
        self.cv_vx3.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cv_vx3, vf).update()
        bf = ttk.Frame(rv)
        rv.add(bf, weight=1)
        self.vx_txt = tk.Text(bf, wrap="word", height=8, state="disabled", font=("Courier", 10), padx=6, pady=4)
        self.vx_txt.pack(fill="both", expand=True)
        self.vx_txt.tag_configure("warn", foreground="#b00020")
        self._vx_build_canvas()
        self._vx_lib_refresh()
        self._vx_update3d()

    # --- холст
    def _vx_build_canvas(self):
        cv, N = self.vx_cv, self.ed.N
        cv.delete("all")
        s = self.VX_PX / N
        self.vx_items = [[None] * N for _ in range(N)]
        for i in range(N):
            for j in range(N):
                x0, y0 = i * s, (N - 1 - j) * s
                self.vx_items[i][j] = cv.create_rectangle(x0, y0, x0 + s, y0 + s, fill="#ffffff", outline="#bbbbbb")
        self.vx_layer = min(self.vx_layer, N - 1)
        self._vx_recolor()

    def _vx_ax(self):
        return {0: 2, 1: 0, 2: 1}[self.VX_AXES.index(self.vx_axis.get())] if self.vx_axis.get() in self.VX_AXES else 2

    def _vx_axis_changed(self):
        self.vx_layer = min(self.vx_layer, self.ed.N - 1)
        self._vx_recolor()

    def _vx_recolor(self):
        N, k, ax = self.ed.N, self.vx_layer, self._vx_ax()
        cur = self.ed.layer(k, ax)
        below = self.ed.layer(k - 1, ax) if (k > 0 and self.vx_ghost.get()) else None
        for h in range(N):
            row = self.vx_items[h]
            for v in range(N):
                if cur[h, v]:
                    col = "#3b78c4"
                elif below is not None and below[h, v]:
                    col = "#d3e3f6"
                else:
                    col = "#ffffff"
                self.vx_cv.itemconfigure(row[v], fill=col)
        an, hn, vn = self.VX_AX_INFO[ax]
        self.vx_layer_lbl.set(f"Слой {an} = {k + 1} из {N}")
        self.vx_hint.set(f"Сечение {hn}{vn}: {hn} - вправо, {vn} - вверх. Колесо мыши меняет слой {an}.")
        self._vx_update_info()

    def _vx_update_info(self):
        try:
            v = float(self.vx_v.get().replace(",", "."))
        except ValueError:
            v = float("nan")
        N = self.ed.N
        self.vx_info.set(f"N = {N}, воксель {v:g} мм → ячейка a = N·v = {N * v:.3f} мм\n"
                         f"Вокселей материала: {int(self.ed.arr.sum())} из {N ** 3}, f = {self.ed.fraction * 100:.2f} %")

    def _vx_sym(self):
        self.ed.mirror = {"x": self.vx_mx.get(), "y": self.vx_my.get(), "z": self.vx_mz.get()}
        self.ed.cubic = self.vx_cub.get()

    def _vx_mouse(self, ev, add_button, start=False):
        N = self.ed.N
        s = self.VX_PX / N
        i = int(ev.x // s)
        j = N - 1 - int(ev.y // s)
        if not (0 <= i < N and 0 <= j < N):
            return
        if start:
            self.ed.push()
        value = (self.vx_tool.get() == "add") if add_button else (self.vx_tool.get() != "add")
        ci, cj, ck = self.ed.ijk(i, j, self.vx_layer, self._vx_ax())
        self.ed.paint(ci, cj, ck, value)
        self._vx_recolor()

    def _vx_release(self):
        self._vx_schedule3d()

    def _vx_schedule3d(self):
        if self._vx_after is not None:
            try:
                self.after_cancel(self._vx_after)
            except Exception:                                        # noqa: BLE001
                pass
        self._vx_after = self.after(200, self._vx_update3d)

    def _vx_layer(self, d):
        self.vx_layer = min(max(self.vx_layer + d, 0), self.ed.N - 1)
        self._vx_recolor()

    def _vx_undo(self):
        if self.ed.undo():
            self.vx_N.set(str(self.ed.N))
            self._vx_build_canvas()
            self._vx_update3d()

    def _vx_op(self, name):
        k, ed, ax = self.vx_layer, self.ed, self._vx_ax()
        if name == "clear_layer":
            ed.clear_layer(k, ax)
        elif name == "fill_layer":
            ed.fill_layer(k, ax)
        elif name == "copy_up":
            ed.copy_layer(k, k + 1, ax); self.vx_layer = min(k + 1, ed.N - 1)
        elif name == "copy_down":
            ed.copy_layer(k, k - 1, ax); self.vx_layer = max(k - 1, 0)
        elif name == "clear_all":
            ed.clear_all()
        elif name == "invert":
            ed.invert()
        self._vx_recolor()
        self._vx_update3d()

    def _vx_apply_N(self):
        try:
            N = int(self._num(self.vx_N.get(), "N", V.MIN_N, V.MAX_N))
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        self.ed.resize(N)
        self.vx_N.set(str(self.ed.N))
        self._vx_build_canvas()
        self._vx_update3d()

    def _vx_update3d(self):
        self._vx_after = None
        ax = self.ax_vx
        ax.clear()
        arr = self.ed.arr
        if arr.any():
            ax.voxels(arr, facecolors=(0.23, 0.47, 0.77, 0.9), edgecolor=(0, 0, 0, 0.25))
        N = self.ed.N
        ax.set_xlim(0, N); ax.set_ylim(0, N); ax.set_zlim(0, N)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.set_title(f"{self.vx_name.get()}: f = {self.ed.fraction * 100:.1f} %", fontsize=10)
        self.cv_vx3.draw_idle()

    def _vx_load_builtin(self):
        try:
            f = self._num(self.vx_gp.get(), "f, %", 1, 99) / 100
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        shape = {L.SHAPE_RU[k]: k for k in L.SHAPES}[self.vx_gshape.get()]
        self.ed.set_array(V.gen_from_shape(self.ed.N, shape, f))
        self.vx_name.set(f"{L.SHAPE_RU[shape]} {f * 100:.0f}%")
        self._vx_build_canvas()
        self._vx_update3d()

    # --- анализ, библиотека, экспорт
    def _vx_say(self, lines):
        self.vx_txt.configure(state="normal")
        self.vx_txt.delete("1.0", "end")
        for line in lines:
            self.vx_txt.insert("end", line + "\n", "warn" if line.startswith("ВНИМАНИЕ") else ())
        self.vx_txt.configure(state="disabled")

    def _vx_analyze(self):
        if not self.ed.arr.any():
            self._vx_say(["ВНИМАНИЕ: фигура пуста"])
            return
        self._vx_say(V.analysis_text(V.analyze(self.ed.arr)))

    def _vx_lib_refresh(self):
        self.vx_lib.delete(0, "end")
        for n in sorted(L.VOXEL_SHAPES):
            self.vx_lib.insert("end", n)

    def _vx_voxel_mm(self):
        try:
            return float(self.vx_v.get().replace(",", "."))
        except ValueError:
            return None

    def _vx_save(self):
        name = self.vx_name.get().strip()
        if not name:
            messagebox.showwarning("Библиотека", "Введите название фигуры")
            return False
        if not self.ed.arr.any():
            messagebox.showwarning("Библиотека", "Фигура пуста")
            return False
        V.save_shape(self.lib_dir, name, self.ed.arr, self._vx_voxel_mm())
        L.register_voxel(name, self.ed.arr)
        self._refresh_shapes()
        self._vx_lib_refresh()
        info = V.analyze(self.ed.arr)
        extra = ""
        if info["solid_components"] > 1 or not any(info["solid_percolates"]):
            extra = "  Внимание: материал не образует цельный сквозной каркас."
        self.v_status.set(f"Фигура «{name}» сохранена; в списках форм: «{L.SHAPE_RU['vox:' + name]}».{extra}")
        return True

    def _vx_sel_name(self):
        s = self.vx_lib.curselection()
        return self.vx_lib.get(s[0]) if s else None

    def _vx_load(self):
        n = self._vx_sel_name()
        if not n:
            return
        self.ed.set_array(L.VOXEL_SHAPES[n])
        self.vx_name.set(n)
        self.vx_N.set(str(self.ed.N))
        self._vx_build_canvas()
        self._vx_update3d()

    def _vx_delete(self):
        n = self._vx_sel_name()
        if n and messagebox.askyesno("Библиотека", f"Удалить форму «{n}»?"):
            V.delete_shape(self.lib_dir, n)
            self._refresh_shapes()
            self._vx_lib_refresh()

    def _vx_use(self):
        if not self._vx_save():
            return
        self.v_shape.set(L.SHAPE_RU["vox:" + self.vx_name.get().strip()])
        self.v_f.set(f"{self.ed.fraction * 100:.2f}")
        self.top.select(self.pg_cell)
        self.v_status.set("Форма выбрана в разделе «Эффективная среда»: f задаётся фигурой; нажмите «Рассчитать».")

    def _vx_export(self, kind):
        v = self._vx_voxel_mm()
        if not v or v <= 0:
            messagebox.showerror("Экспорт", "Задайте размер вокселя v, мм")
            return
        if not self.ed.arr.any():
            messagebox.showwarning("Экспорт", "Фигура пуста")
            return
        a = self.ed.N * v
        path = filedialog.asksaveasfilename(defaultextension="." + kind,
                                            initialfile=f"{self.vx_name.get().strip() or 'cell'}_v{v:g}mm.{kind}",
                                            filetypes=[(kind.upper(), "*." + kind)])
        if not path:
            return
        arr = self.ed.arr.copy()
        self._set_busy(True, "Запись файла…")

        def work():
            try:
                man = L.voxel_manifold(arr).scale((a, a, a))
                tm = L.to_trimesh(man)
                if kind == "stl":
                    tm.export(path)
                else:
                    L.export_3mf(tm, path, "voxel_cell")
                self.q.put(("saved", path))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    # -------------------------------------------------------------- база данных
    def _db(self):
        return D.LatticeDB(self.db_root)

    def _db_choose_root(self):
        d = filedialog.askdirectory(initialdir=self.db_root, title="Папка базы данных (будет создана при необходимости)")
        if d:
            self.db_root = d
            self.v_dbroot.set(d)
            self._db_refresh()

    def _db_refresh(self):
        try:
            rows = self._db().list_records()
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("База данных", str(e))
            return
        self.tree.delete(*self.tree.get_children())
        for r in rows:
            smp = ""
            if r["W"]:
                smp = f"{r['waveguide'] or 'образец'}: {r['W']:g}×{r['H']:g}×{r['T']:.2f}"
            E = f"{min(r['Ex'], r['Ey'], r['Ez']):.0f}" if r["Ex"] is not None else ""
            sg = f"{min(r['sx'], r['sy'], r['sz']):.1f}" if r["sx"] is not None else ""
            self.tree.insert("", "end", iid=str(r["id"]), values=(
                r["id"], r["created"], r["name"], r["shape_ru"], f"{(r['f_target'] or 0) * 100:.0f}",
                f"{r['a_mm']:.2f}" if r["a_mm"] else "", smp, E, sg))

    def _db_sel_id(self):
        sel = self.tree.selection()
        return int(sel[0]) if sel else None

    def _db_select(self):
        rid = self._db_sel_id()
        if rid is None:
            return
        rec = self._db().get_record(rid)
        if not rec:
            return
        self.db_txt.configure(state="normal")
        self.db_txt.delete("1.0", "end")
        self.db_txt.insert("end", f"Запись {rec['id']}: {rec['name']}\n{rec['created']}\n")
        if rec["notes"]:
            self.db_txt.insert("end", f"Заметки: {rec['notes']}\n")
        self.db_txt.insert("end", "\n" + (rec["report"] or ""))
        self.db_txt.configure(state="disabled")
        kinds = {"preview": "3D-модель", "mc_voxels": "Монте-Карло: воксели", "mc_convergence": "Монте-Карло: сходимость",
                 "strength_vm_map": "Прочность: карта напряжений", "strength_polar_E": "Прочность: E по направлениям",
                 "strength_curves": "Прочность: E, σ от f"}
        self._db_img_paths = {}
        for f in rec["files"]:
            if f["kind"] in kinds and f["path"].endswith(".png"):
                lab = kinds[f["kind"]] + (" (образец)" if "sample" in f["path"] else
                                           " (ячейка)" if f["kind"] == "preview" else "")
                self._db_img_paths[lab] = self._db().abspath(f["path"])
        labs = list(self._db_img_paths)
        self.cb_dbimg.configure(values=labs)
        if labs:
            self.v_dbimg.set(labs[0])
            self._db_show_image()

    def _db_show_image(self):
        path = self._db_img_paths.get(self.v_dbimg.get())
        ax = self.axdb
        ax.clear()
        ax.set_axis_off()
        if path and os.path.exists(path):
            ax.imshow(matplotlib.image.imread(path))
        self.cvdb.draw_idle()

    def _db_open_folder(self):
        rid = self._db_sel_id()
        if rid is None:
            messagebox.showinfo("База данных", "Выберите запись в таблице")
            return
        folder = self._db().abspath(self._db().get_record(rid)["folder"])
        if sys.platform.startswith("win"):
            os.startfile(folder)                                     # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])

    def _db_load_params(self):
        rid = self._db_sel_id()
        if rid is None:
            messagebox.showinfo("База данных", "Выберите запись в таблице")
            return
        rec = self._db().get_record(rid)
        p = json.loads(rec["params_json"])
        if L.is_voxel(p["shape"]) and p["shape"][4:] not in L.VOXEL_SHAPES:
            for f_ in rec["files"]:
                if f_["kind"] == "voxel_shape":
                    nm, arr, _ = V.load_shape_file(self._db().abspath(f_["path"]))
                    L.register_voxel(nm, arr)
                    self._refresh_shapes()
        self.v_shape.set(L.SHAPE_RU[p["shape"]])
        self.v_f.set(f"{p['f'] * 100:g}")
        self.v_auto.set(bool(p["auto"]))
        if p.get("a"):
            self.v_a.set(f"{p['a']:g}")
        self.v_dmin.set(f"{p['dmin']:g}"); self.v_gap.set(f"{p['gapmin']:g}")
        self.v_seg.set(str(p["seg"])); self.v_tile.set(str(p["tile"])); self.v_mc.set(str(p["mc"]))
        self.v_mech.set(bool(p["mech"]))
        self.v_Es.set(f"{p['Es']:g}"); self.v_sig.set(f"{p['sigma']:g}"); self.v_nu.set(f"{p['nu']:g}")
        self.v_mn.set(str(p["mech_n"]))
        self.v_sample.set(bool(p["sample"]))
        if p.get("dims"):
            self.v_W.set(f"{p['dims'][0]:g}"); self.v_H.set(f"{p['dims'][1]:g}"); self.v_T.set(f"{p['dims'][2]:g}")
        self.v_fit.set(p.get("fit", "clip"))
        self.v_quarter.set(bool(p.get("quarter")))
        if p.get("wg_name"):
            for v in WG_VALUES:
                if v.startswith(p["wg_name"] + " "):
                    self.v_wg.set(v)
        if p.get("f0"):
            self.v_freq.set(f"{p['f0']:g}")
        if p.get("eps_r"):
            self.v_eps.set(f"{p['eps_r']:g}")
        if p.get("rule") in L.EPS_RULES:
            self.v_rule.set(L.EPS_RULES[p["rule"]])
        self._toggle_a(); self._toggle_sample(); self._toggle_freq()
        self.v_status.set(f"Параметры записи {rid} загружены в форму")

    def _db_export_xlsx(self):
        path = filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile="lattice_db.xlsx",
                                            filetypes=[("Excel", "*.xlsx")])
        if not path:
            return
        try:
            self._db().export_xlsx(path)
            self.v_status.set(f"xlsx сохранён: {path}")
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Экспорт xlsx", str(e))

    def _db_delete(self):
        rid = self._db_sel_id()
        if rid is None:
            return
        if messagebox.askyesno("Удалить запись", f"Удалить запись {rid} вместе с файлами?"):
            self._db().delete_record(rid)
            self._db_refresh()

    def on_save_db(self):
        if not self.last or self.busy:
            return
        p, res = self.last
        dlg = tk.Toplevel(self.master)
        dlg.title("Сохранить в базу данных")
        dlg.transient(self.master)
        dlg.geometry("460x330")
        fr = ttk.Frame(dlg, padding=10)
        fr.pack(fill="both", expand=True)
        ttk.Label(fr, text="Название записи").pack(anchor="w")
        v_name = tk.StringVar(value=f"{L.SHAPE_RU[p['shape']]} f{p['f'] * 100:.0f}% a{res['a']:.2f}"
                                    + (f" {res['wg']['name']}" if res.get("wg") and res["wg"].get("name") else ""))
        ttk.Entry(fr, textvariable=v_name).pack(fill="x", pady=(0, 6))
        ttk.Label(fr, text="Заметки (смола, номер партии печати и т.п.)").pack(anchor="w")
        txt = tk.Text(fr, height=5)
        txt.pack(fill="x", pady=(0, 6))
        v_curves = tk.BooleanVar(value=True)
        ttk.Checkbutton(fr, text="Считать кривые E(f), σ(f) для этой формы (9 точек, до нескольких минут)",
                        variable=v_curves).pack(anchor="w")
        ttk.Label(fr, text="В запись войдут: STL и 3MF (ячейка, образец), картинки (3D, Монте-Карло, карта напряжений, "
                           "полярная диаграмма E, кривые), отчёт, параметры; сводный xlsx обновится.",
                  wraplength=420, foreground="#555").pack(anchor="w", pady=6)

        def go():
            name, notes, wc = v_name.get().strip() or "без названия", txt.get("1.0", "end").strip(), v_curves.get()
            dlg.destroy()
            self._set_busy(True, "Сохранение в базу…")
            root = self.db_root

            def work():
                try:
                    rid = D.LatticeDB(root).add_record(
                        p, res, name, notes, with_curves=wc, curve_cache=self.curve_cache,
                        progress=lambda m: self.q.put(("dbstatus", m)))
                    self.q.put(("dbdone", rid))
                except Exception as e:                               # noqa: BLE001
                    self.q.put(("error", e, traceback.format_exc()))
            threading.Thread(target=work, daemon=True).start()

        ttk.Button(fr, text="Сохранить", command=go).pack(fill="x", ipady=3)

    def _put_report(self, text, switch=True, target="main"):
        w = self.str_txt if target == "strength" else self.txt
        w.configure(state="normal")
        w.delete("1.0", "end")
        for line in text.split("\n"):
            w.insert("end", line + "\n", "warn" if line.startswith("ВНИМАНИЕ") else ())
        w.configure(state="disabled")
        if switch:
            if target == "strength":
                self.top.select(self.pg_str)
                self.nb_str.select(3)
            else:
                self.nb.select(3)

    # -------------------------------------------------------------- сохранение
    def _default_name(self):
        p, res = self.last
        return f"{p['shape']}_f{int(round(p['f'] * 100)):02d}_a{res['a']:.2f}mm"

    def on_save(self):
        if not self.last:
            return
        path = filedialog.asksaveasfilename(defaultextension=".stl", initialfile=self._default_name() + ".stl",
                                            filetypes=[("STL", "*.stl")])
        if not path:
            return
        try:
            L.to_trimesh(self.last[1]["cell"]).export(path)
            self.v_status.set(f"Сохранено: {path}")
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Ошибка сохранения", str(e))

    def on_save_tile(self):
        if not self.last:
            return
        p, res = self.last
        n = p["tile"] if p["tile"] >= 1 else 3
        path = filedialog.asksaveasfilename(defaultextension=".stl",
                                            initialfile=f"{self._default_name()}_tile{n}.stl",
                                            filetypes=[("STL", "*.stl")], title=f"Массив {n}x{n}x{n}")
        if not path:
            return
        self._set_busy(True, "Сборка массива…")

        def work():
            try:
                L.to_trimesh(L.tile_cells(res["cell"], n, res["a"])).export(path)
                self.q.put(("saved", path))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def _run_text_job(self, status, job):
        if self.busy:
            return
        self._set_busy(True, status)

        def work():
            try:
                self.q.put(("text", job(), "strength"))
            except ValueError as e:
                self.q.put(("error", e, ""))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def on_compare(self):
        try:
            p = self._params()
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return

        def job():
            rows = L.compare_shapes(p["f"], p["Es"], p["sigma"], p["mech_n"], p["dmin"], p["gapmin"], p["nu"])
            return "\n".join(L.compare_text(rows, p["f"], p["Es"], p["sigma"]))
        self._run_text_job("Сравнение форм по прочности (до минуты)…", job)

    def on_strength_maps(self):
        if self.busy:
            return
        try:
            p = self._params()
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        self._set_busy(True, "Расчёт карты напряжений (КЭ)…")

        def work():
            try:
                s = L.solve_s(p["shape"], p["f"], p["seg"], refine=False, npts=2 ** 16)
                hom = L.homogenize(p["shape"], s, n=p["mech_n"], nu=p["nu"], fields=True)
                self.q.put(("smaps", hom, p))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def _show_smaps(self, hom, p):
        sub = f"{L.SHAPE_RU[p['shape']]}, f = {p['f'] * 100:.0f} %, сетка КЭ {p['mech_n']}³"
        D.draw_vm_map(self.fig_vm, hom, sub)
        self.cv_vm.draw_idle()
        D.draw_polar_E(self.fig_pe, hom, p["Es"], sub + f", E материала {p['Es']:g} МПа")
        self.cv_pe.draw_idle()
        self._set_busy(False, "Готово")
        self.top.select(self.pg_str)
        self.nb_str.select(1)

    def on_needE(self):
        try:
            p = self._params()
            tgt = self._num(self.v_needE.get(), "Требуемая жёсткость, МПа", 0.1, 1e6)
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return

        def job():
            if L.is_voxel(p["shape"]):
                raise ValueError("Для воксельной формы f задаётся самой фигурой - подбор f недоступен.")
            fr = L.f_for_stiffness(p["shape"], tgt, p["Es"], p["mech_n"], p["nu"])
            name = L.SHAPE_RU[p["shape"]]
            if fr is None:
                raise ValueError(f"Жёсткость {tgt:g} МПа недостижима для формы «{name}» "
                                 f"(даже при f = 95 %, E материала {p['Es']:g} МПа).")
            self.q.put(("setf", math.ceil(fr * 100)))
            return (f"{name}: для E_эфф ≥ {tgt:g} МПа (E материала {p['Es']:g} МПа) нужна f ≥ {fr * 100:.1f} %.\n"
                    f"В поле f выставлено {math.ceil(fr * 100)} % - нажмите «Рассчитать».\n"
                    "Оценка приближённая (КЭ на сетке, линейный расчёт).")
        self._run_text_job("Подбор f под жёсткость…", job)

    def on_save_sample(self):
        if not self.last or self.last[1]["sample"] is None:
            return
        p, res = self.last
        W, H, T = p["dims"]
        path = filedialog.asksaveasfilename(
            defaultextension=".stl", title="STL образца",
            initialfile=f"{self._default_name()}_sample_{W:g}x{H:g}x{T:g}_{p['fit']}.stl",
            filetypes=[("STL", "*.stl")])
        if not path:
            return
        self._set_busy(True, "Запись STL образца (может занять время)…")

        def work():
            try:
                L.to_trimesh(res["sample"]).export(path)
                self.q.put(("saved", path))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    # -------------------------------------------------------------- пакет
    def on_batch(self):
        try:
            p = self._params()
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        BatchDialog(self.master, p)


class BatchDialog(tk.Toplevel):
    def __init__(self, master, p):
        super().__init__(master)
        self.p = p
        self.title("Пакетная генерация")
        self.geometry("720x560")
        self.q = queue.Queue()
        self.running = False
        frm = ttk.Frame(self, padding=10)
        frm.pack(fill="both", expand=True)

        ttk.Label(frm, text="Формы:").grid(row=0, column=0, sticky="nw")
        sh = ttk.Frame(frm)
        sh.grid(row=0, column=1, sticky="w")
        self.sv = {}
        for k in L.SHAPES:
            v = tk.BooleanVar(value=(k == p["shape"]))
            self.sv[k] = v
            ttk.Checkbutton(sh, text=L.SHAPE_RU[k], variable=v).pack(anchor="w")

        ttk.Label(frm, text="Доли f, % (через запятую):").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.v_fs = tk.StringVar(value="20,30,40,50,60")
        ttk.Entry(frm, textvariable=self.v_fs, width=36).grid(row=1, column=1, sticky="w", pady=(8, 0))

        self.v_common = tk.BooleanVar(value=p["auto"])
        cb = ttk.Checkbutton(frm, text="Общий размер ячейки серии (максимум из рекомендуемых)",
                             variable=self.v_common)
        cb.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))
        info = ("Размер ячейки: " + ("авто (минимальный для каждого образца, либо общий)" if p["auto"]
                                     else f"{p['a']} мм для всех образцов")
                + f"\nОграничения: стойка ≥ {p['dmin']} мм, просвет ≥ {p['gapmin']} мм; "
                  f"сегментов: {p['seg']}; массив: {p['tile']}")
        ttk.Label(frm, text=info, foreground="#555").grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))

        self.v_out = tk.StringVar(value=os.path.join(os.getcwd(), "series"))
        ttk.Label(frm, text="Папка вывода:").grid(row=4, column=0, sticky="w", pady=(8, 0))
        of = ttk.Frame(frm)
        of.grid(row=4, column=1, sticky="ew", pady=(8, 0))
        ttk.Entry(of, textvariable=self.v_out, width=44).pack(side="left", fill="x", expand=True)
        ttk.Button(of, text="Обзор…", command=self._browse).pack(side="left", padx=(6, 0))

        self.v_prev = tk.BooleanVar(value=False)
        ttk.Checkbutton(frm, text="Сохранять PNG-превью", variable=self.v_prev).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))

        self.btn = ttk.Button(frm, text="Запустить", command=self._run)
        self.btn.grid(row=6, column=0, columnspan=2, sticky="ew", pady=10, ipady=3)

        self.log = tk.Text(frm, height=14, state="disabled", font=("Courier", 10))
        self.log.grid(row=7, column=0, columnspan=2, sticky="nsew")
        frm.rowconfigure(7, weight=1)
        frm.columnconfigure(1, weight=1)
        self.after(150, self._poll)

    def _browse(self):
        d = filedialog.askdirectory(initialdir=os.getcwd())
        if d:
            self.v_out.set(d)

    def _append(self, s):
        self.log.configure(state="normal")
        self.log.insert("end", s)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _run(self):
        if self.running:
            return
        shapes = [k for k, v in self.sv.items() if v.get()]
        if not shapes:
            messagebox.showwarning("Пакет", "Выберите хотя бы одну форму", parent=self)
            return
        p = self.p
        args = Namespace(shapes=",".join(shapes), fs=self.v_fs.get().replace(" ", ""),
                         a=None if p["auto"] else p["a"],
                         common_a=bool(self.v_common.get()) and p["auto"],
                         dmin=p["dmin"], gapmin=p["gapmin"], seg=p["seg"], out=self.v_out.get(),
                         tile=p["tile"], previews=self.v_prev.get(),
                         freq=p["freq"] if p["use_freq"] else None, eps=p["eps"] or 3.0)
        self.running = True
        self.btn.configure(state="disabled")
        self._append("Запуск…\n")

        class W:
            def __init__(s, q): s.q = q
            def write(s, t): s.q.put(("log", t))
            def flush(s): pass

        def work():
            try:
                with contextlib.redirect_stdout(W(self.q)):
                    L.run_batch(args)
                self.q.put(("end", "Готово."))
            except SystemExit as e:
                self.q.put(("end", f"Остановлено: {e}"))
            except Exception:                                        # noqa: BLE001
                self.q.put(("end", "Ошибка:\n" + traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                k, t = self.q.get_nowait()
                if k == "log":
                    self._append(t)
                else:
                    self._append("\n" + t + "\n")
                    self.running = False
                    self.btn.configure(state="normal")
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(150, self._poll)


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista" if sys.platform.startswith("win") else "clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
