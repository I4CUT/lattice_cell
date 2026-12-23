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
import time
import traceback
from argparse import Namespace
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
import matplotlib.image
import matplotlib.patches
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lattice_cell as L
import lattice_db as D
import lattice_layers as Y
import lattice_voxels as V
import lattice_em as EM
import lattice_materials as MAT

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
MAT_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "materials")
MAT_TABLE = "Таблица вкладки «Материал»"
# карты: (ключ поля, заголовок, палитра, ключ векторного поля для стрелок)
EM_MAPS = (("Emag", "|E|, В/м", "viridis", None), ("Hmag", "|H|, А/м", "viridis", None),
           ("Jmag", "|J|, А/м² (стрелки: Re J)", "inferno", "Jre"), ("loss", "Джоулевы потери p, Вт/м³", "magma", None),
           ("fmag", "Сила Лоренца |f|, Н/м³ (стрелки)", "cividis", "force"),
           ("struct", "Печатаемая структура (материал - синий)", "Blues", None))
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
        self.em_res = None
        self.em_stop = threading.Event()
        self.mat_lib = MAT.MaterialLibrary(MAT_DEFAULT)
        self.mat_rows = []
        self.mat_label = "таблица"
        self.mat_hint = (None, None)
        self.mat_notes = []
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
        self.pg_mat = ttk.Frame(self.top)
        self.pg_ly = ttk.Frame(self.top)
        self.pg_db = ttk.Frame(self.top)
        for pg, title in ((self.pg_cell, "Эффективная среда"), (self.pg_mat, "Материал"),
                          (self.pg_ly, "Многослойная структура"), (self.pg_str, "Прочность"),
                          (self.pg_vx, "Конструктор ячейки"), (self.pg_db, "База данных")):
            self.top.add(pg, text=title)
        self._build_left(self.pg_cell)
        self._build_right(self.pg_cell)
        self._build_voxel_page(self.pg_vx)
        self._build_strength_page(self.pg_str)
        self._build_material_page(self.pg_mat)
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
        self.mat_active_var = tk.StringVar(value="Материал не задан: заполните таблицу в разделе «Материал (УНТ)»")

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
        ttk.Label(b, text="ε′ берётся из таблицы материала на этой частоте", foreground="#777").grid(
            row=2, column=0, columnspan=2, sticky="w")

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
                p["eps_r"] = float(self._mat_at(p["f0"])[1][0])
        if L.is_voxel(p["shape"]):
            if p["shape"][4:] not in L.VOXEL_SHAPES:
                raise ValueError("Воксельная форма не найдена в библиотеке: " + p["shape"][4:])
            p["f"] = float(L.voxel_array(p["shape"]).mean())            # f задаётся самой фигурой
            self.v_f.set(f"{p['f'] * 100:.2f}")
        if not p["auto"]:
            p["a"] = self._num(self.v_a.get(), "Размер ячейки a", 0.1, 100)
        if p["use_freq"]:
            p["freq"] = self._num(self.v_freq.get(), "Частота", 0.1, 1000)
            p["eps"] = float(self._mat_at(p["freq"])[1][0])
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
                elif msg[0] == "emcheck":
                    self._set_busy(False, "Проверка решателя завершена")
                    self._ly_say(msg[1])
                    self.top.select(self.pg_ly)
                    self.ly_nb.select(5)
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
                "seg": self.v_seg, "tile": self.v_tile, "mc": self.v_mc,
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
        cb_ = ttk.Combobox(b, textvariable=self.vl_shape, state="readonly", width=24,
                           postcommand=lambda: cb_.configure(values=[L.SHAPE_RU[Y.SOLID]] + LABELS))
        cb_.grid(row=1, column=1, columnspan=3, sticky="ew", pady=(6, 0), padx=(6, 0))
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
        b = box("ЭМ-оценка")
        self.ve_rule = self.v_rule
        self.ve_mode = tk.StringVar(value="Образец в линии: S11, S21")
        self.ve_wave = tk.StringVar(value="Плоская волна (нормально)")
        self.ve_f0, self.ve_f1, self.ve_np = tk.StringVar(value="8.2"), tk.StringVar(value="12.4"), tk.StringVar(value="11")
        rows = (("f мин, ГГц", ttk.Entry, self.ve_f0, {}), ("f макс, ГГц", ttk.Entry, self.ve_f1, {}),
                ("Точек", ttk.Entry, self.ve_np, {}))
        r_ = 0
        for lab, cls, var, kw in rows:
            ttk.Label(b, text=lab).grid(row=r_, column=0, sticky="w")
            cls(b, textvariable=var, width=8, **kw).grid(row=r_, column=1, sticky="w", padx=(6, 0), pady=1)
            r_ += 1
        for lab, var, vals in (("Режим", self.ve_mode, ["Образец в линии: S11, S21", "Металлическая стенка за образцом"]),
                               ("Волна", self.ve_wave, ["H10 в волноводе", "Плоская волна (нормально)"])):
            ttk.Label(b, text=lab).grid(row=r_, column=0, sticky="w")
            ttk.Combobox(b, textvariable=var, values=vals, state="readonly", width=32).grid(
                row=r_, column=1, sticky="ew", padx=(6, 0), pady=1)
            r_ += 1

        ttk.Label(b, text="Материал").grid(row=r_, column=0, sticky="w")
        self.vl_mat = tk.StringVar(value=MAT_TABLE)
        cbm = ttk.Combobox(b, textvariable=self.vl_mat, state="readonly", width=32,
                           postcommand=lambda: cbm.configure(
                               values=[MAT_TABLE] + [it["name"] for it in self.mat_lib.sorted_items()]))
        cbm.grid(row=r_, column=1, sticky="ew", padx=(6, 0), pady=1)
        cbm.bind("<<ComboboxSelected>>", lambda e: self._ly_pick_material())
        self.v_auto_f = tk.BooleanVar(value=False)
        self.v_tol, self.v_maxp = tk.StringVar(value="0.02"), tk.StringVar(value="15")
        ttk.Checkbutton(b, text="Автовыбор частот (поле «Точек» не используется)", variable=self.v_auto_f).grid(
            row=r_ + 3, column=0, columnspan=2, sticky="w", pady=(4, 0))
        for k_, (lab, var) in enumerate((("Допуск по |S|", self.v_tol), ("Макс. число точек", self.v_maxp)), start=4):
            ttk.Label(b, text=lab).grid(row=r_ + k_, column=0, sticky="w")
            ttk.Entry(b, textvariable=var, width=8).grid(row=r_ + k_, column=1, sticky="w", padx=(6, 0), pady=1)
        self.v_em_db = tk.BooleanVar(value=True)
        ttk.Checkbutton(b, text="Сохранять расчёт в базу данных", variable=self.v_em_db).grid(
            row=r_ + 6, column=0, columnspan=2, sticky="w")
        ttk.Label(b, textvariable=self.mat_active_var, foreground="#555", wraplength=380).grid(
            row=r_ + 1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Button(b, text="Открыть таблицу для правки", command=lambda: self.top.select(self.pg_mat)).grid(
            row=r_ + 2, column=0, columnspan=2, sticky="ew")

        def row(b, r, label, var, width=8):
            ttk.Label(b, text=label).grid(row=r, column=0, sticky="w")
            ttk.Entry(b, textvariable=var, width=width).grid(row=r, column=1, sticky="w", padx=(6, 0), pady=1)

        b = box("Сетка и время расчёта")
        self.em_nc, self.em_T = tk.StringVar(value="8"), tk.StringVar(value="8")
        ttk.Label(b, text="Ячеек FDTD на период").grid(row=0, column=0, sticky="w")
        ttk.Combobox(b, textvariable=self.em_nc, values=["8", "12", "16", "20", "24"], state="readonly",
                     width=6).grid(row=0, column=1, sticky="w", padx=(6, 0), pady=1)
        row(b, 1, "Макс. время, нс", self.em_T)
        ttk.Label(b, text="Каждая частота - отдельный расчёт. Плоская волна: от минут; H10 (всё сечение): может идти "
                          "часами - начните с 8 ячеек и нескольких точек.", foreground="#777", wraplength=360).grid(
            row=2, column=0, columnspan=2, sticky="w")

        b = box("Карты полей и токов")
        self.em_ff = tk.StringVar(value="10.3")
        row(b, 0, "Частота карт, ГГц", self.em_ff)
        self.em_plane = tk.StringVar(value="XZ (вдоль толщины)")
        ttk.Label(b, text="Плоскость среза").grid(row=1, column=0, sticky="w")
        cbp = ttk.Combobox(b, textvariable=self.em_plane,
                           values=["XZ (вдоль толщины)", "YZ (вдоль толщины)", "XY (поперёк)"],
                           state="readonly", width=20)
        cbp.grid(row=1, column=1, sticky="ew", padx=(6, 0))
        cbp.bind("<<ComboboxSelected>>", lambda e: self._em_draw_fields())
        self.em_idx = tk.StringVar(value="0")
        ttk.Label(b, text="Номер среза").grid(row=2, column=0, sticky="w")
        sp = ttk.Spinbox(b, from_=0, to=200, textvariable=self.em_idx, width=6, command=self._em_draw_fields)
        sp.grid(row=2, column=1, sticky="w", padx=(6, 0))
        sp.bind("<Return>", lambda e: self._em_draw_fields())
        self.em_do_fields = tk.BooleanVar(value=True)
        ttk.Checkbutton(b, text="Считать поля, токи, потери и силу Лоренца", variable=self.em_do_fields).grid(
            row=3, column=0, columnspan=2, sticky="w")

        # --- кнопки
        self.btn_ly = ttk.Button(inner, text="Рассчитать план слоёв и ЭМ (быстро)",
                                 command=lambda: self.on_ly_calc(False))
        self.btn_ly.pack(fill="x", pady=2, ipady=2)
        self.btn_ly3d = ttk.Button(inner, text="Построить 3D-модель стека", command=lambda: self.on_ly_calc(True))
        self.btn_ly3d.pack(fill="x", pady=2, ipady=2)
        ttk.Button(inner, text="Остановить расчёт", command=lambda: self.em_stop.set()).pack(fill="x", pady=1)
        ttk.Button(inner, text="Проверка решателя (однородный слой)", command=self.on_em_check).pack(fill="x", pady=1)
        ttk.Button(inner, text="Экспорт данных ЭМ (XLSX/CSV)…", command=self.on_em_export).pack(fill="x", pady=1)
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
        for attr, title in (("p", "ε и μ эффективные"), ("f", "Поля, токи, силы")):
            t = ttk.Frame(sub); sub.add(t, text=title)
            fig = Figure(figsize=(7, 5), dpi=100)
            cvx = FigureCanvasTkAgg(fig, master=t)
            cvx.get_tk_widget().pack(fill="both", expand=True)
            NavigationToolbar2Tk(cvx, t).update()
            setattr(self, "fig_em" + attr, fig)
            setattr(self, "cv_em" + attr, cvx)
        # переключатель карт (пакуется перед холстом, чтобы не пропадал в небольшом окне)
        canvas = self.cv_emf.get_tk_widget()
        bar = ttk.Frame(canvas.master, padding=(4, 2))
        bar.pack(side="bottom", fill="x", before=canvas)
        self.em_map = 0
        self.v_map_name = tk.StringVar(value=EM_MAPS[0][1])
        self.v_map_full = tk.BooleanVar(value=False)
        ttk.Button(bar, text="◀", width=4, command=lambda: self._em_step(-1)).pack(side="left")
        ttk.Label(bar, textvariable=self.v_map_name, width=44, anchor="center").pack(side="left", padx=6)
        ttk.Button(bar, text="▶", width=4, command=lambda: self._em_step(1)).pack(side="left")
        ttk.Checkbutton(bar, text="Весь образец поперёк (иначе 2 ячейки)", variable=self.v_map_full,
                        command=self._em_draw_fields).pack(side="left", padx=12)
        t = ttk.Frame(sub); sub.add(t, text="Отчёт")
        self.ly_txt = tk.Text(t, wrap="word", font=("Courier", 10), padx=8, pady=8, state="disabled")
        sb = ttk.Scrollbar(t, command=self.ly_txt.yview)
        self.ly_txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.ly_txt.pack(side="left", fill="both", expand=True)
        self.ly_txt.tag_configure("warn", foreground="#b00020")
        self._ly_refresh()

    # --- таблица слоёв
    def _ly_read_form(self):
        solid = self.vl_shape.get() == L.SHAPE_RU[Y.SOLID]
        f = 1.0 if solid else self._num(self.vl_f.get(), "f слоя, %", 1, 99) / 100
        T = self._num(self.vl_T.get(), "Толщина слоя, мм", 0.1, 200)
        a = self.vl_a.get().strip()
        a = self._num(a, "a, мм", 0.1, 100) if a else None
        return dict(shape=Y.SOLID if solid else SHAPE_BY_LABEL[self.vl_shape.get()], f=f, thickness=T, a=a)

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
        if ly["shape"] != Y.SOLID:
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

    # --- расчёт
    def _ly_params(self, em=True):
        W = self._num(self.vl_W.get(), "Ширина, мм", 0.5, 400)
        H = self._num(self.vl_H.get(), "Высота, мм", 0.5, 400)
        if not self.layers:
            raise ValueError("Таблица слоёв пуста: добавьте слои")
        fa = self._num(self.ve_f0.get(), "f мин", 0.1, 500)
        fb = self._num(self.ve_f1.get(), "f макс", 0.1, 500)
        if fb <= fa:
            raise ValueError("f макс должна быть больше f мин")
        eps, ffield, table = 3.0 + 0j, None, None
        if em:
            self._mat_at([fa, fb])                                    # проверка диапазона
            if self.em_do_fields.get():
                ffield = self._num(self.em_ff.get(), "Частота карт", 0.1, 500)
                self._mat_at(ffield)
        try:
            fc = 0.5 * (fa + fb)
            table, er, sg = self._mat_at(fc)
            eps = complex(er[0], -sg[0] / (2 * np.pi * fc * 1e9 * EM.EPS0))
        except ValueError:
            if em:
                raise
        return dict(
            auto=bool(self.v_auto_f.get()), tol=self._num(self.v_tol.get(), "Допуск по |S|", 0.001, 0.5),
            max_points=int(self._num(self.v_maxp.get(), "Макс. число точек", 3, 200)),
            save_db=bool(self.v_em_db.get()), db_root=self.db_root,
            table=table, mat_label=self.mat_label, ffield=ffield,
            n_c=int(self.em_nc.get()), T=self._num(self.em_T.get(), "Время, нс", 0.3, 200),
            layers=[dict(x) for x in self.layers], W=W, H=H,
            dmin=self._num(self.v_dmin.get(), "Мин. толщина стойки", 0.01, 10),
            gapmin=self._num(self.v_gap.get(), "Мин. просвет", 0.01, 20),
            seg=int(self.v_seg.get()), common=self.vl_common.get(), fit=self.vl_fit.get(),
            eps=eps, rule=RULE_BY_LABEL[self.ve_rule.get()],
            mode="twoport" if self.ve_mode.get().startswith("Образец") else "metal",
            wave="te10" if self.ve_wave.get().startswith("H10") else "plane",
            f0=fa, f1=fb, npts=int(self._num(self.ve_np.get(), "Точек", 2, 400)))

    def on_ly_calc(self, build):
        """build=True - только 3D-модель; False - план слоёв и ЭМ-расчёт FDTD."""
        if self.busy:
            return
        try:
            q = self._ly_params(em=not build)
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e))
            return
        self.em_stop.clear()
        self._set_busy(True, "Построение 3D-модели…" if build else "ЭМ-анализ: подготовка…")

        def work():
            try:
                seg = q["seg"] if build else min(q["seg"], 32)
                plan, warns = Y.plan_layers(q["layers"], q["dmin"], q["gapmin"], q["common"], seg)
                out = dict(plan=plan, warns=warns, q=q, built=build, man=None, tm=None, info=None, res=None)
                if build:
                    out["man"], out["info"] = Y.build_stack(plan, q["W"], q["H"], q["fit"], seg)
                    tm = L.to_trimesh(out["man"])
                    if len(tm.faces) > 40000:
                        try:
                            tm = tm.simplify_quadric_decimation(face_count=40000)
                        except Exception:                            # noqa: BLE001
                            pass
                    out["tm"] = tm
                else:
                    t0 = time.time()

                    def progress(i, total, shape):
                        eta = f", осталось {'не более ' if q['auto'] else 'около '} {(time.time() - t0) / i * (total - i) / 60:.0f} мин" if i else ""
                        self.q.put(("dbstatus", f"FDTD: расчёт {i + 1} из {total}, сетка "
                                                f"{shape[0]}×{shape[1]}×{shape[2]}{eta}"))
                    fr = np.linspace(q["f0"], q["f1"], 2 if q["auto"] else q["npts"])
                    auto = dict(tol=q["tol"], max_points=q["max_points"]) if q["auto"] else None
                    res = EM.simulate_stack(plan, q["table"], fr, n_c=q["n_c"], wave=q["wave"], W=q["W"], H=q["H"],
                                            fit=q["fit"], metal=q["mode"] == "metal", T_ns=q["T"],
                                            field_f=q["ffield"], progress=progress, stop_check=self.em_stop.is_set,
                                            auto=auto)
                    fr = res["f"]
                    kc = np.pi / res["W"] if q["wave"] == "te10" else 0.0
                    uniform = len({(x["shape"], round(x["f"], 4), round(x["a"], 4)) for x in plan}) == 1
                    if res["metal"]:
                        res["ret"] = None
                    elif uniform:                              # одинаковые слои: ε и μ (Николсон-Росс-Вейр)
                        res["ret"] = EM.retrieve(fr, res["S11"], res["S21"], res["d"], kc)
                    else:                                      # разные слои: только ε при μ = 1
                        axis = 1 if q["wave"] == "te10" else 0
                        T = sum(x["T_used"] for x in plan)
                        guess = sum(e * x["T_used"] for e, x in zip(Y.layer_eps(plan, q["eps"], axis), plan)) / T
                        res["ret"] = EM.fit_eps(fr, res["S11"], res["S21"], res["d"], guess, kc)
                    out["res"] = res
                axis = 1 if q["wave"] == "te10" else 0
                out["eps_l"] = None if q["table"] is None else Y.layer_eps(plan, q["eps"], axis)
                rep = Y.plan_text(plan, warns, q["W"], q["H"], out["info"],
                                  None if q["table"] is None else q["eps"], axis)
                out["report"] = "\n".join(rep)
                if not build and q["save_db"]:
                    try:
                        name = f"ЭМ {q['mat_label']}, слоёв {len(plan)}, {'H10' if q['wave'] == 'te10' else 'плоская'}"
                        out["rid"] = D.LatticeDB(q["db_root"]).add_em_record(q, plan, res, out["report"], name)
                    except Exception as e:                           # noqa: BLE001
                        out["db_error"] = str(e)
                self.q.put(("lydone", out))
            except ValueError as e:
                self.q.put(("error", e, ""))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def _ly_say(self, lines):
        self.ly_txt.configure(state="normal")
        self.ly_txt.delete("1.0", "end")
        for line in lines:
            self.ly_txt.insert("end", line + "\n", "warn" if line.startswith("ВНИМАНИЕ") else ())
        self.ly_txt.configure(state="disabled")

    def _ly_show(self, r):
        self._set_busy(False, "Готово" + (" (есть предупреждения)" if r["warns"] else ""))
        plan, q = r["plan"], r["q"]
        self._ly_refresh(plan=plan)
        key = json.dumps([q[k] for k in ("layers", "W", "H", "fit", "common", "dmin", "gapmin")])
        if r["built"]:
            r["key"] = key
            self.ly_res = r
        elif self.ly_res and self.ly_res["key"] != key:
            self.ly_res = None                                        # модель устарела
        for btn in (self.btn_lysave, self.btn_ly3mf):
            btn.configure(state="normal" if self.ly_res else "disabled")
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
        eps_l = r["eps_l"]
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
        a2.set_xlabel("z, мм")
        if eps_l is None:
            a2.text(0.5, 0.5, "Задайте материал, чтобы увидеть ε", transform=a2.transAxes, ha="center", color="#777")
        else:
            fc = 0.5 * (q["f0"] + q["f1"])
            a2.stairs([e.real for e in eps_l], edges, color="C1", lw=2)
            a2.set_ylabel("ε′ (накопление энергии)", color="C1")
            a2.grid(alpha=0.3)
            a2.set_title(f"Эффективные ε слоёв с учётом геометрии ячейки, {fc:g} ГГц", fontsize=10)
            a3 = a2.twinx()
            a3.stairs([-e.imag for e in eps_l], edges, color="C3", lw=1.5, ls="--")
            a3.set_ylabel("ε″ (потери, пунктир)", color="C3")
            a3.set_ylim(bottom=0)
            fig.tight_layout()
        self.cv_lp.draw_idle()
        if r["built"]:
            self._ly_say(r["report"].split("\n"))
            self.ly_nb.select(0)
        else:
            self._em_show(r)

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
                    fit=self.vl_fit.get(), rule=self.ve_rule.get(),
                    mode=self.ve_mode.get(), wave=self.ve_wave.get(), f0=self.ve_f0.get(), f1=self.ve_f1.get(),
                    npts=self.ve_np.get(), wg=self.vl_wg.get(), nc=self.em_nc.get(), T=self.em_T.get(),
                    ff=self.em_ff.get())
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
                             (self.ve_rule, "rule"), (self.ve_mode, "mode"),
                             (self.ve_wave, "wave"), (self.ve_f0, "f0"), (self.ve_f1, "f1"), (self.ve_np, "npts"),
                             (self.vl_wg, "wg"), (self.em_nc, "nc"), (self.em_T, "T"), (self.em_ff, "ff")):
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

    # -------------------------------------------------------------- раздел «Материал (УНТ)»
    def _build_material_page(self, page):
        pw = ttk.PanedWindow(page, orient="horizontal")
        pw.pack(fill="both", expand=True)
        lf = ttk.Frame(pw)
        inner = self._scrollable(lf, 430)
        pw.add(lf, weight=0)

        def box(title):
            b = ttk.LabelFrame(inner, text=title, padding=6)
            b.pack(fill="x", pady=(0, 6))
            b.columnconfigure(0, weight=1)
            return b

        # --- 1. таблица
        b = box("1. Данные материала (сплошной образец)")
        uf = ttk.Frame(b)
        uf.grid(row=0, column=0, sticky="ew")
        ttk.Label(uf, text="Единицы частоты:").pack(side="left")
        self.mat_unit = tk.StringVar(value="ГГц")
        cbu = ttk.Combobox(uf, textvariable=self.mat_unit, values=list(MAT.UNITS), state="readonly", width=6)
        cbu.pack(side="left", padx=(6, 0))
        cbu.bind("<<ComboboxSelected>>", lambda e: self._mat_unit_changed())
        tf = ttk.Frame(b)
        tf.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.mat_tree = ttk.Treeview(tf, columns=("f", "e1", "e2"), show="headings", height=11, selectmode="extended")
        for c_, w_ in (("f", 150), ("e1", 100), ("e2", 100)):
            self.mat_tree.column(c_, width=w_, anchor="e")
        self.mat_tree.heading("e1", text="ε′")
        self.mat_tree.heading("e2", text="ε″")
        ts = ttk.Scrollbar(tf, orient="vertical", command=self.mat_tree.yview)
        self.mat_tree.configure(yscrollcommand=ts.set)
        self.mat_tree.pack(side="left", fill="both", expand=True)
        ts.pack(side="left", fill="y")
        self.mat_tree.bind("<Double-1>", self._mat_dbl)
        self.mat_tree.bind("<Control-v>", lambda e: self._mat_paste())
        bf = ttk.Frame(b)
        bf.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        for i, (txt, cmd) in enumerate((("Импорт xlsx/CSV…", self._mat_import), ("Вставить из буфера", self._mat_paste),
                                        ("Добавить строку", self._mat_add_row), ("Удалить строки", self._mat_del_rows),
                                        ("Очистить таблицу", self._mat_clear))):
            ttk.Button(bf, text=txt, command=cmd).grid(row=i // 2, column=i % 2, sticky="ew", padx=1, pady=1)
        bf.columnconfigure(0, weight=1)
        bf.columnconfigure(1, weight=1)
        ttk.Label(b, text="Двойной щелчок по ячейке - правка; Ctrl+V - вставка столбцов из Excel. Единицы частоты при "
                          "импорте и вставке определяются автоматически (можно изменить в списке).",
                  foreground="#777", wraplength=400).grid(row=3, column=0, sticky="w", pady=(4, 0))

        # --- 2. использование
        b = box("2. Использование")
        ttk.Label(b, textvariable=self.mat_active_var, foreground="#333", wraplength=400).grid(row=0, column=0, sticky="w")
        ttk.Button(b, text="Сохранить в библиотеку…", command=self._mat_save).grid(row=2, column=0, sticky="ew")
        ttk.Label(b, text="Все расчёты берут ε′ и ε″ прямо из таблицы; между точками - линейная интерполяция.",
                  foreground="#777", wraplength=400).grid(row=3, column=0, sticky="w")

        # --- 3. библиотека
        b = box("3. Библиотека материалов")
        lbf = ttk.Frame(b)
        lbf.grid(row=0, column=0, sticky="ew")
        self.mat_lb = tk.Listbox(lbf, height=6, exportselection=False, selectmode="extended")
        self.mat_lb.pack(side="left", fill="both", expand=True)
        bf = ttk.Frame(b)
        bf.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(bf, text="Применить для ЭМ-анализа", command=self._mat_load).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(bf, text="Удалить", command=self._mat_delete).pack(side="left", expand=True, fill="x", padx=1)

        # --- правая часть
        rf = ttk.Frame(pw, padding=(6, 6, 6, 6))
        pw.add(rf, weight=1)
        nb = ttk.Notebook(rf)
        nb.pack(fill="both", expand=True)
        self.nb_mat = nb
        t = ttk.Frame(nb)
        nb.add(t, text="Свойства")
        self.fig_mat = Figure(figsize=(7, 5), dpi=100)
        self.cv_mat = FigureCanvasTkAgg(self.fig_mat, master=t)
        self.cv_mat.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.cv_mat, t).update()
        t = ttk.Frame(nb)
        nb.add(t, text="Отчёт")
        self.mat_txt = tk.Text(t, wrap="word", font=("Consolas" if sys.platform.startswith("win") else "Courier", 10),
                               padx=8, pady=8, state="disabled")
        sb = ttk.Scrollbar(t, command=self.mat_txt.yview)
        self.mat_txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.mat_txt.pack(side="left", fill="both", expand=True)
        self.mat_txt.tag_configure("warn", foreground="#b00020")
        self._mat_render()
        self._mat_refresh()
        self._mat_update()

    # --- таблица (модель: self.mat_rows - список [f, ε′, ε″] в выбранных единицах частоты)
    def _mat_say(self, lines):
        self.mat_txt.configure(state="normal")
        self.mat_txt.delete("1.0", "end")
        for line in lines:
            self.mat_txt.insert("end", line + "\n", "warn" if line.startswith("ВНИМАНИЕ") else ())
        self.mat_txt.configure(state="disabled")

    def _mat_render(self, select=None):
        self.mat_tree.heading("f", text=f"Частота, {self.mat_unit.get()}")
        self.mat_tree.delete(*self.mat_tree.get_children())
        for i, row in enumerate(self.mat_rows):
            self.mat_tree.insert("", "end", iid=str(i), values=tuple("" if v is None else f"{v:g}" for v in row))
        if select is not None and 0 <= select < len(self.mat_rows):
            self.mat_tree.selection_set(str(select))

    def _mat_set_rows(self, f_raw, e1, e2, unit=None):
        if unit:
            self.mat_unit.set(unit)
        self.mat_rows = [[float(a), float(b), float(c)] for a, b, c in zip(f_raw, e1, e2)]
        self._mat_render()

    def _mat_arrays(self):
        rows = [r for r in self.mat_rows if all(v is not None for v in r) and r[0] > 0]
        if not rows:
            raise ValueError("Таблица пуста: импортируйте файл, вставьте данные (Ctrl+V) или добавьте строки.")
        a = np.array(rows, float)
        a = a[np.argsort(a[:, 0])]
        return a[:, 0] * MAT.UNITS[self.mat_unit.get()], a[:, 1], np.abs(a[:, 2])

    def _mat_unit_changed(self):
        self._mat_render()
        self._mat_update()

    def _mat_dbl(self, ev):
        tree = self.mat_tree
        try:
            item = tree.identify_row(ev.y)
            col = tree.identify_column(ev.x)
            if not item or not col:
                return
            ci, ri = int(col[1:]) - 1, int(item)
            x, y, w, h = tree.bbox(item, col)
        except Exception:                                            # noqa: BLE001
            return
        cur = self.mat_rows[ri][ci]
        var = tk.StringVar(value="" if cur is None else f"{cur:g}")
        e = ttk.Entry(tree, textvariable=var)
        e.place(x=x, y=y, width=w, height=h)
        e.focus_set()
        done = {"v": False}

        def commit(_=None):
            if done["v"]:
                return
            done["v"] = True
            try:
                val = float(var.get().replace(",", "."))
            except ValueError:
                val = None
            self.mat_rows[ri][ci] = val
            e.destroy()
            self._mat_render(select=ri)
            self._mat_update()
        e.bind("<Return>", commit)
        e.bind("<FocusOut>", commit)
        e.bind("<Escape>", lambda _e: (done.update(v=True), e.destroy()))

    def _mat_add_row(self):
        self.mat_rows.append([None, None, None])
        self._mat_render(select=len(self.mat_rows) - 1)

    def _mat_del_rows(self):
        sel = sorted((int(i) for i in self.mat_tree.selection()), reverse=True)
        for i in sel:
            if 0 <= i < len(self.mat_rows):
                del self.mat_rows[i]
        self._mat_render()
        self._mat_update()

    def _mat_clear(self):
        self.mat_rows = []
        self.mat_hint = (None, None)
        self.mat_notes = []
        self._mat_render()
        self._mat_update()

    def _mat_import(self):
        path = filedialog.askopenfilename(filetypes=[("Excel и текст", "*.xlsx *.xlsm *.csv *.txt *.dat"),
                                                     ("Все файлы", "*.*")])
        if not path:
            return
        try:
            d = MAT.read_file(path)
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Импорт", f"Не удалось прочитать файл: {e}")
            return
        self._mat_set_rows(d["f_raw"], d["e1"], d["e2"], d["unit"])
        self.mat_hint = (d["name_hint"], d["wt_hint"])
        self.mat_label = d["name_hint"]
        self.mat_notes = list(d["notes"])
        self.v_status.set(f"Импортировано точек: {len(d['f_raw'])}; единицы частоты определены как {d['unit']}")
        self._mat_update()

    def _mat_paste(self):
        try:
            txt = self.clipboard_get()
            f, e1, e2 = MAT.parse_rows(txt)
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Вставка", f"В буфере не найдено данных (частота, ε′, ε″): {e}")
            return
        self._mat_set_rows(f, e1, e2, MAT.detect_unit(f))
        self.mat_label = "таблица из буфера"
        self.mat_notes = []
        self.v_status.set(f"Вставлено строк: {len(f)}; единицы частоты определены как {self.mat_unit.get()}")
        self._mat_update()

    # --- расчёт и отображение
    def _ly_pick_material(self):
        it = self.mat_lib.get(self.vl_mat.get())
        if it:
            self._mat_apply(it)

    def _mat_apply(self, it):
        """Материал из библиотеки -> таблица (правки в таблице библиотеку не меняют)."""
        self._mat_set_rows(it["f"], it["e1"], it["e2"], "ГГц")
        self.mat_label = it["name"]
        self.mat_hint = (it["name"], None)
        self.mat_notes = []
        self.vl_mat.set(it["name"]) if hasattr(self, "vl_mat") else None
        self._mat_update()

    def _mat_at(self, freqs):
        """(таблица, ε′, σ) на частотах freqs, ГГц, по таблице материала."""
        table = self._mat_arrays()
        return (table, *EM.material_at(table, freqs))

    def _mat_update(self):
        fig = self.fig_mat
        fig.clear()
        fig.set_layout_engine("constrained")
        try:
            f, e1, e2 = self._mat_arrays()
        except ValueError as e:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, str(e), ha="center", va="center", color="#777", wrap=True)
            ax.set_axis_off()
            self.cv_mat.draw_idle()
            self._mat_say([str(e)])
            self.mat_active_var.set("Материал не задан: заполните таблицу в разделе «Материал (УНТ)»")
            return
        sigma = EM.material_at((f, e1, e2), f)[1]
        it = self.mat_lib.get(self.mat_label)
        if hasattr(self, "vl_mat"):
            same = it is not None and len(it["f"]) == len(f) and all(np.allclose(x, y) for x, y in
                                                                     ((it["f"], f), (it["e1"], e1), (it["e2"], e2)))
            self.vl_mat.set(self.mat_label if same else MAT_TABLE)
        a1, a2 = fig.subplots(1, 2)
        a1.plot(f, e1, "o-", ms=3, label="ε′")
        a1.plot(f, e2, "s-", ms=3, label="ε″")
        a1.set_title("Данные таблицы", fontsize=9)
        a1.legend(fontsize=7)
        a2.plot(f, sigma, "o-", ms=3)
        a2.set_title("σ = 2πf·ε0·ε″, См/м", fontsize=9)
        for ax in (a1, a2):
            ax.set_xlabel("Частота, ГГц")
            ax.grid(alpha=0.3)
        fig.suptitle(self.mat_label, fontsize=10)
        self.cv_mat.draw_idle()
        info = f"Материал: {self.mat_label}; {len(f)} точек, {f[0]:g}-{f[-1]:g} ГГц"
        self.mat_active_var.set(info)
        lines = [info, "", "f, ГГц      ε′        ε″      tg δ    σ, См/м"]
        lines += [f"{a:7.3f}{b:9.3f}{c:10.3f}{c / b if b else 0:10.3f}{d:10.3f}" for a, b, c, d in zip(f, e1, e2, sigma)]
        if self.mat_notes:
            lines += [""] + ["ВНИМАНИЕ: " + n for n in self.mat_notes]
        self._mat_say(lines)

    def _mat_refresh(self):
        self.mat_lb.delete(0, "end")
        for it in self.mat_lib.sorted_items():
            self.mat_lb.insert("end", f"{it['name']} ({len(it['f'])} точек)")

    def _mat_selected(self):
        items = self.mat_lib.sorted_items()
        return [items[i] for i in self.mat_lb.curselection() if 0 <= i < len(items)]

    def _mat_save(self):
        try:
            f, e1, e2 = self._mat_arrays()
        except ValueError as e:
            messagebox.showerror("Материал", str(e))
            return
        dlg = tk.Toplevel(self.master)
        dlg.title("Сохранить материал в библиотеку")
        dlg.transient(self.master)
        dlg.geometry("430x250")
        fr = ttk.Frame(dlg, padding=10)
        fr.pack(fill="both", expand=True)
        v_name = tk.StringVar(value=self.mat_hint[0] or "")
        v_notes = tk.StringVar(value="")
        ttk.Label(fr, text="Название материала").pack(anchor="w")
        ttk.Entry(fr, textvariable=v_name).pack(fill="x", pady=(0, 6))
        ttk.Label(fr, text="Заметка (смола, партия, условия измерения)").pack(anchor="w")
        ttk.Entry(fr, textvariable=v_notes).pack(fill="x", pady=(0, 8))

        def go():
            try:
                self.mat_lib.add(v_name.get(), None, f, e1, e2, v_notes.get())
            except ValueError as e:
                messagebox.showerror("Материал", str(e), parent=dlg)
                return
            self.mat_label = v_name.get().strip()
            self.mat_hint = (self.mat_label, None)
            dlg.destroy()
            self._mat_refresh()
            self._mat_update()
            self.v_status.set(f"Материал «{self.mat_label}» сохранён в библиотеку")
        ttk.Button(fr, text="Сохранить", command=go).pack(fill="x", ipady=3)

    def _mat_load(self):
        sel = self._mat_selected()
        if not sel:
            messagebox.showinfo("Материал", "Выберите материал в библиотеке")
            return
        self._mat_apply(sel[0])

    def _mat_delete(self):
        sel = self._mat_selected()
        if sel and messagebox.askyesno("Материал", "Удалить выбранные материалы из библиотеки?"):
            for it in sel:
                self.mat_lib.delete(it["name"])
            self._mat_refresh()

    # -------------------------------------------------------------- ЭМ-расчёт многослойной структуры
    def on_em_check(self):
        if self.busy:
            return
        self.em_stop.clear()
        self._set_busy(True, "Проверка решателя…")

        def work():
            try:
                fr = np.linspace(8.2, 12.4, 9)
                plan = [dict(shape="cross_box", s=1.0, a=3.0, T_used=6.0)]        # s = a: сплошной материал
                r = EM.simulate_stack(plan, ([8.0, 12.5], [4.0, 4.0], [0.0, 0.0]), fr, n_c=12, T_ns=3.0,
                                      stop_check=self.em_stop.is_set)
                S11a, S21a = EM.analytic_slab(fr, 4.0, r["d"])
                e11 = float(np.nanmax(np.abs(np.abs(r["S11"]) - np.abs(S11a))))
                e21 = float(np.nanmax(np.abs(np.abs(r["S21"]) - np.abs(S21a))))
                ph = float(np.nanmax(np.abs(np.degrees(np.angle(r["S21"] / S21a)))))
                en = float(np.nanmax(np.abs(np.abs(r["S11"]) ** 2 + np.abs(r["S21"]) ** 2 - 1)))
                ret = EM.retrieve(fr, r["S11"], r["S21"], r["d"])
                lines = ["ПРОВЕРКА РЕШАТЕЛЯ: однородный диэлектрический слой ε = 4, толщина 6 мм, 8,2-12,4 ГГц",
                         f"Макс. отклонение |S11| от аналитики: {e11:.4f}",
                         f"Макс. отклонение |S21| от аналитики: {e21:.4f}",
                         f"Макс. отклонение фазы S21: {ph:.2f}°",
                         f"Закон сохранения энергии (|S11|²+|S21|²−1): {en:.4f}",
                         f"Извлечённые ε′ = {ret['eps'].real.mean():.3f} (должно быть 4), "
                         f"μ′ = {ret['mu'].real.mean():.3f} (должно быть 1)"]
                self.q.put(("emcheck", lines))
            except Exception as e:                                   # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def _em_show(self, r):
        self.em_res = r
        res, q, plan = r["res"], r["q"], r["plan"]
        f, S11, S21, A, ret = res["f"], res["S11"], res["S21"], res["A"], res["ret"]
        metal = res["metal"]
        wave = "H10 в волноводе" if res["wave"] == "te10" else "плоская волна"
        fig = self.fig_ls
        fig.clear()
        ax = fig.add_subplot(111)
        db = lambda x: 20 * np.log10(np.abs(x) + 1e-12)
        ax.plot(f, db(S11), "o-", ms=3, label="|Γ|, дБ (отражение)" if metal else "|S11|, дБ")
        if not metal:
            ax.plot(f, db(S21), "o-", ms=3, label="|S21|, дБ")
        ax.set_xlabel("Частота, ГГц")
        ax.set_ylabel("дБ")
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(f, A, "k--", label="Поглощение")
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("Доля поглощённой мощности")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
        ax.set_title(f"FDTD по геометрии стека, {wave}" + (", за образцом металл" if metal else ""), fontsize=10)
        self.cv_ls.draw_idle()

        fig = self.fig_emp
        fig.clear()
        good = None
        if ret is None:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "С металлической стенкой S21 нет:\nэффективные ε и μ не определяются", ha="center",
                    va="center", color="#777")
            ax.set_axis_off()
        elif "mu" not in ret:
            axs = fig.subplots(3, 1, sharex=True)
            good = ret["ok"] & (ret["eps"].imag <= 1e-3)
            for ax_, val, ttl in ((axs[0], ret["eps"].real, "ε′ эквивалентная (μ = 1)"),
                                  (axs[1], -ret["eps"].imag, "ε″ эквивалентная (μ = 1)")):
                ax_.plot(f, val, "-", color="0.8", lw=0.8)
                ax_.plot(f[good], val[good], "o", ms=3)
                ax_.plot(f[~good], val[~good], "x", color="0.5", ms=4)
                ax_.set_title(ttl, fontsize=10)
            axs[2].plot(f, np.abs(S11), "o-", ms=3, label="|S11| структуры (FDTD)")
            axs[2].plot(f, np.abs(ret["S11_model"]), "s--", ms=3, label="|S11| однородного слоя с этой ε")
            axs[2].set_title("Заменяет ли структуру один слой", fontsize=10)
            axs[2].set_xlabel("Частота, ГГц")
            axs[2].legend(fontsize=7)
            for ax_ in axs:
                ax_.grid(alpha=0.3)
            fig.suptitle("Слои различаются: ε подобрана по S21 при μ = 1 (крестики - ненадёжно)", fontsize=9)
        else:
            axs = fig.subplots(2, 2, sharex=True)
            good = (np.abs(S21) > 0.02) & ~ret["branch_warn"]
            for ax_, val, ttl in ((axs[0, 0], ret["eps"].real, "ε′ эфф."), (axs[0, 1], -ret["eps"].imag, "ε″ эфф."),
                                  (axs[1, 0], ret["mu"].real, "μ′ эфф."), (axs[1, 1], -ret["mu"].imag, "μ″ эфф.")):
                ax_.plot(f, val, "-", color="0.8", lw=0.8)
                ax_.plot(f[good], val[good], "o", ms=3)
                ax_.plot(f[~good], val[~good], "x", color="0.5", ms=4)
                ax_.set_title(ttl, fontsize=10)
                ax_.grid(alpha=0.3)
            axs[1, 0].set_xlabel("Частота, ГГц")
            axs[1, 1].set_xlabel("Частота, ГГц")
            fig.suptitle("Весь стек как один эквивалентный слой (крестики - ненадёжно)", fontsize=9)
        self.cv_emp.draw_idle()

        lines = r["report"].split("\n") + ["", "ЭМ-РАСЧЁТ (FDTD по реальной геометрии)",
                 f"Материал: {q['mat_label']}; ε′(f), ε″(f) из таблицы",
                 f"Режим: {wave}" + (", металлическая стенка за образцом" if metal else ", образец в линии"),
                 f"Сетка {res['nx']}×{res['ny']}×{res['nz']}, шаг {res['dx']:.3f}×{res['dy']:.3f}×{res['dz']:.3f} мм, "
                 f"до {res['steps']} шагов", ""]
        if res["auto"]:
            a_ = res["auto"]
            lines.append(f"Автовыбор частот: {a_['points']} точек, допуск {a_['tol']:g}")
            if not a_["converged"]:
                lines.append("ВНИМАНИЕ: допуск не достигнут - увеличьте макс. число точек")
        if "rid" in r:
            lines.append(f"Расчёт сохранён в базу данных: запись {r['rid']}")
            self._db_refresh()
        if "db_error" in r:
            lines.append("ВНИМАНИЕ: расчёт не сохранён в базу: " + r["db_error"])
        off = max(abs(round(x["T_used"] / res["dz"]) * res["dz"] / x["T_used"] - 1) for x in plan)
        if off > 0.02:
            lines.append(f"ВНИМАНИЕ: толщина слоя на сетке отличается до {off * 100:.0f} % (шаг {res['dz']:.3f} мм) - "
                         "увеличьте число ячеек")
        lines.append("f, ГГц    |S11|   |S21|   поглощение")
        lines += [f"{a:7.3f}{abs(b):8.3f}{abs(c):8.3f}{d:9.3f}" for a, b, c, d in zip(f, S11, S21, A)]
        cells = min((x["feat_mm"] for x in plan if x["shape"] != Y.SOLID), default=1e9) / max(res["dx"], res["dy"], res["dz"])
        if cells < 3:
            lines.append(f"ВНИМАНИЕ: на самую тонкую стойку приходится {cells:.1f} ячейки сетки - увеличьте число "
                         "ячеек и сравните результаты")
        if res["not_decayed"]:
            lines.append("ВНИМАНИЕ: поле не успело затухнуть на частотах "
                         + ", ".join(f"{x:g}" for x in res["not_decayed"]) + " ГГц - увеличьте макс. время")
        if good is not None and (~good).any():
            lines.append("ВНИМАНИЕ: на части частот извлечение эффективных параметров ненадёжно (крестики); "
                         "S-параметры от этого не зависят")
        if ret is not None and "mu" not in ret:
            worst = float(ret["err"].max())
            lines.append(f"Эквивалентная ε всего стека при μ = 1 (по S21); расхождение S11 с однородным слоем "
                         f"до {worst:.3f}")
            if worst > 0.05:
                lines.append("ВНИМАНИЕ: стек нельзя заменить одним однородным слоем - эквивалентную ε не используйте "
                             "как свойство материала")
        if res["wave"] == "te10" and f.max() > EM.C / res["W"]:
            lines.append("ВНИМАНИЕ: выше отсечки H20 часть мощности может уходить в высшие типы волн; она входит "
                         "в «поглощение»")
        if "fields" in res:
            fl = res["fields"]
            lines += ["", f"ПОЛЯ на {fl['f']:g} ГГц (амплитуда падающей волны 1 В/м):",
                      f"  Джоулевы потери в расчётной области: {fl['P_total']:.3e} Вт",
                      "  Средняя сила Лоренца (Fx, Fy, Fz): " + ", ".join(f"{x:.2e}" for x in fl["F_total"]) + " Н",
                      f"  Максимумы: |E| = {fl['Emag'].max():.2f} В/м, |J| = {fl['Jmag'].max():.2f} А/м², "
                      f"|H| = {fl['Hmag'].max():.2e} А/м"]
            self.em_idx.set("0")
        self._ly_say(lines)
        self._em_draw_fields()
        self.ly_nb.select(2)

    def _em_step(self, step):
        self.em_map = (self.em_map + step) % len(EM_MAPS)
        self.v_map_name.set(f"{EM_MAPS[self.em_map][1]}   ({self.em_map + 1} из {len(EM_MAPS)})")
        self._em_draw_fields()

    def _em_draw_fields(self):
        fig = self.fig_emf
        fig.clear()
        fig.set_layout_engine("constrained")
        if not self.em_res or "fields" not in self.em_res["res"]:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Включите «Считать поля…» и нажмите «Рассчитать план слоёв и ЭМ»", ha="center", va="center", color="#777")
            ax.set_axis_off()
            self.cv_emf.draw_idle()
            return
        res = self.em_res["res"]
        fl = res["fields"]
        occ = res["occ"]
        nx, ny, nz = fl["Emag"].shape
        dx, dy, dz = fl["dx"], fl["dy"], fl["dz"]
        plane = (self.em_plane.get() or "XZ")[:2]
        try:
            k = int(float(self.em_idx.get()))
        except (ValueError, TypeError):
            k = 0
        plan = self.em_res["plan"]
        q = self.em_res["q"]
        W, H = q["W"], q["H"]
        # поперечное сечение образца W x H: в режиме плоской волны период повторяется, в H10 это вся область
        ix = np.arange(max(1, int(round(W / dx)))) % nx
        iy = np.arange(max(1, int(round(H / dy)))) % ny
        period = max((x["a"] for x in plan if x["shape"] != Y.SOLID), default=None)
        full = self.v_map_full.get() or period is None
        x0 = y0 = 0.0
        if not full:                                       # 2 ячейки; в H10 - из середины сечения
            cx, cy = min(len(ix), int(round(2 * period / dx))), min(len(iy), int(round(2 * period / dy)))
            sx, sy = ((len(ix) - cx) // 2, (len(iy) - cy) // 2) if res["wave"] == "te10" else (0, 0)
            ix, iy = ix[sx:sx + cx], iy[sy:sy + cy]
            x0, y0 = sx * dx, sy * dy
        Wd, Hd, T = len(ix) * dx, len(iy) * dy, nz * dz
        total = sum(x["T_used"] for x in plan)
        bounds = np.cumsum([0.0] + [x["T_used"] for x in plan]) * T / total
        along_z = plane != "XY"
        if plane == "XZ":
            k = min(max(k, 0), ny - 1)
            sl = lambda A: A[:, k, :][ix, :]                # [поперёк, z]
            hlab, vlab, iv, ih, extent = "z (толщина), мм", "x, мм", 0, 2, (0, T, x0, x0 + Wd)
        elif plane == "YZ":
            k = min(max(k, 0), nx - 1)
            sl = lambda A: A[k, :, :][iy, :]
            hlab, vlab, iv, ih, extent = "z (толщина), мм", "y, мм", 1, 2, (0, T, y0, y0 + Hd)
        else:
            k = min(max(k, 0), nz - 1)
            sl = lambda A: A[:, :, k][np.ix_(ix, iy)].T      # [y, x]
            hlab, vlab, iv, ih, extent = "x, мм", "y, мм", 1, 0, (x0, x0 + Wd, y0, y0 + Hd)
        self.em_idx.set(str(k))
        ax = fig.add_subplot(111)
        occ2 = sl(occ).astype(float)
        rows, cols = occ2.shape
        xs = extent[0] + (np.arange(cols) + 0.5) * (extent[1] - extent[0]) / cols
        ys = extent[2] + (np.arange(rows) + 0.5) * (extent[3] - extent[2]) / rows

        def decorate(ax):
            if not along_z:
                return
            for z in bounds[1:-1]:
                ax.axvline(z, color="red", lw=0.9, ls="--")
            for i, (a_, b_) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
                ax.text(0.5 * (a_ + b_), extent[3] - 0.02 * (extent[3] - extent[2]), str(i), color="red", ha="center", va="top", fontsize=8)
            right = T
            if res["metal"]:
                mw = 0.06 * T
                ax.add_patch(matplotlib.patches.Rectangle((T, extent[2]), mw, extent[3] - extent[2], facecolor="0.6", edgecolor="k",
                                                          hatch="///"))
                ax.text(T + mw / 2, 0.5 * (extent[2] + extent[3]), "металл", rotation=90, ha="center", va="center", fontsize=7)
                right = T + mw
            ax.set_xlim(0, right)

        key, title, cmap, vkey = EM_MAPS[self.em_map]
        data = occ2 if key == "struct" else sl(fl[key])
        kw = dict(vmin=0, vmax=1) if key == "struct" else {}
        im = ax.imshow(data, origin="lower", extent=extent, cmap=cmap, aspect="equal", **kw)
        if key != "struct" and occ2.min() < 0.5 < occ2.max():
            ax.contour(xs, ys, occ2, levels=[0.5], colors="w", linewidths=0.8)
        if vkey:
            u, v = sl(fl[vkey][ih]), sl(fl[vkey][iv])
            m = np.hypot(u, v)
            if m.max() > 0:
                st = (slice(None, None, max(1, rows // 25)), slice(None, None, max(1, cols // 35)))
                X, Y_ = np.meshgrid(xs, ys)
                ok = m[st] > 0.05 * m.max()
                ax.quiver(X[st][ok], Y_[st][ok], u[st][ok], v[st][ok], color="w", angles="xy",
                          scale=m.max() * 30, width=0.002)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(hlab)
        ax.set_ylabel(vlab)
        decorate(ax)
        if key != "struct":
            fig.colorbar(im, ax=ax, shrink=0.8)
        where = f"номер {k}" if along_z else f"z = {(k + 0.5) * dz:.2f} мм, слой {int(np.searchsorted(bounds, (k + 0.5) * dz))}"
        note = ("; поперёк показаны 2 ячейки" if not full else
                "" if res["wave"] == "te10" else "; поперёк образца период повторён")
        head = "Падающая волна слева → слой 1 … последний справа. " if along_z else ""
        pol = "Ey (H10)" if res["wave"] == "te10" else "Ex"
        fig.suptitle(f"{head}\nСрез {plane}, {where}, {fl['f']:g} ГГц, 1 В/м, поляризация {pol}{note}", fontsize=9)
        self.cv_emf.draw_idle()

    def on_em_export(self):
        if not self.em_res:
            messagebox.showinfo("Данные", "Сначала выполните расчёт")
            return
        path = filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile="em_stack.xlsx",
                                            filetypes=[("Excel (с картами полей)", "*.xlsx"),
                                                       ("CSV (только спектры)", "*.csv")])
        if not path:
            return
        try:
            self._em_write(path)
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Экспорт", str(e))
            return
        self.v_status.set(f"Данные сохранены: {path}")

    def _em_write(self, path):
        res, plan = self.em_res["res"], self.em_res["plan"]
        ret = res["ret"]
        rows = [["f_GHz", "S11_abs", "S11_deg", "S21_abs", "S21_deg", "absorption", "eps_re", "eps_im",
                 "mu_re", "mu_im", "material_eps_re", "material_sigma_S_m"]]
        for i, fq in enumerate(res["f"]):
            a, b = res["S11"][i], res["S21"][i]
            em = ["", "", "", ""] if ret is None else [float(x) for x in (
                ret["eps"][i].real, ret["eps"][i].imag,
                *((ret["mu"][i].real, ret["mu"][i].imag) if "mu" in ret else (1.0, 0.0)))]
            rows.append([float(fq), float(abs(a)), float(np.degrees(np.angle(a))), float(abs(b)),
                         float(np.degrees(np.angle(b))), float(res["A"][i]), *em,
                         float(res["eps_f"][i]), float(res["sigma_f"][i])])
        if path.lower().endswith(".csv"):
            with open(path, "w", newline="", encoding="utf-8-sig") as fh:
                csv.writer(fh, delimiter=";").writerows(rows)
            return
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Спектры"
        for r in rows:
            ws.append(r)
        ws.append(["eps/mu: " + ("not defined (metal backing)" if ret is None else
                                 "Nicolson-Ross-Weir" if "mu" in ret else "eps fitted to S21 with mu = 1")])
        ws = wb.create_sheet("Слои")
        ws.append(["layer", "shape", "f", "a_mm", "thickness_mm"])
        for ly in plan:
            ws.append([ly["i"], L.SHAPE_RU[ly["shape"]], float(ly["f"]), float(ly["a"]), float(ly["T_used"])])
        if "fields" in res:
            fl = res["fields"]
            plane = (self.em_plane.get() or "XZ")[:2]
            ax = {"XZ": 1, "YZ": 0, "XY": 2}[plane]
            k = min(max(int(float(self.em_idx.get() or 0)), 0), fl["Emag"].shape[ax] - 1)
            h, v = [i for i in range(3) if i != ax]
            step = (fl["dx"], fl["dy"], fl["dz"])
            for key, title in (("Emag", "E_V_m"), ("Hmag", "H_A_m"), ("Jmag", "J_A_m2"), ("loss", "loss_W_m3"),
                               ("fmag", "force_N_m3")):
                data = np.take(fl[key], k, axis=ax)                   # [h, v]
                ws = wb.create_sheet(title)
                ws.append([f"{fl['f']:g} GHz, {plane} #{k}; columns {'xyz'[h]}_mm, rows {'xyz'[v]}_mm"])
                ws.append([""] + [float((i + 0.5) * step[h]) for i in range(data.shape[0])])
                for j in range(data.shape[1]):
                    ws.append([float((j + 0.5) * step[v])] + [float(x) for x in data[:, j]])
        wb.save(path)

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
                 "strength_curves": "Прочность: E, σ от f", "em_spectrum": "ЭМ: спектры"}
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

    def _db_load_stack(self, p):
        """Параметры ЭМ-расчёта из базы -> вкладка «Многослойная структура» и таблица материала."""
        if any(L.is_voxel(x["shape"]) and x["shape"][4:] not in L.VOXEL_SHAPES for x in p["layers"]):
            messagebox.showerror("База данных", "Воксельной формы из этой записи нет в библиотеке форм "
                                                "(она сохранена в data.json записи)")
            return
        self.layers = [dict(x) for x in p["layers"]]
        self._mat_set_rows(*p["table"], "ГГц")
        self.mat_label, self.mat_notes = p["mat_label"], []
        self._mat_update()
        for var, key in ((self.vl_W, "W"), (self.vl_H, "H"), (self.ve_f0, "f0"), (self.ve_f1, "f1"),
                         (self.ve_np, "npts"), (self.em_nc, "n_c"), (self.em_T, "T"), (self.v_tol, "tol"),
                         (self.v_maxp, "max_points")):
            var.set(f"{p[key]:g}")
        self.vl_common.set(p["common"]); self.vl_fit.set(p["fit"]); self.v_auto_f.set(p["auto"])
        self.v_dmin.set(f"{p['dmin']:g}"); self.v_gap.set(f"{p['gapmin']:g}")
        self.ve_mode.set("Образец в линии: S11, S21" if p["mode"] == "twoport" else "Металлическая стенка за образцом")
        self.ve_wave.set("H10 в волноводе" if p["wave"] == "te10" else "Плоская волна (нормально)")
        self._ly_refresh()
        self.top.select(self.pg_ly)

    def _db_load_params(self):
        rid = self._db_sel_id()
        if rid is None:
            messagebox.showinfo("База данных", "Выберите запись в таблице")
            return
        rec = self._db().get_record(rid)
        p = json.loads(rec["params_json"])
        if "em_stack" in p:
            self._db_load_stack(p["em_stack"])
            return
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
