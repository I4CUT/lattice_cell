#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lattice_db.py - локальная база данных расчётов решётчатых структур.

Хранилище = папка:
    <root>/lattice.sqlite          - таблицы (структура, образец, Монте-Карло, прочность, кривые, файлы)
    <root>/lattice_db.xlsx         - сводная таблица по всей базе (листы по типам информации)
    <root>/records/0001_.../       - файлы записи: STL/3MF, картинки (PNG), отчёт, параметры

Одна запись = один расчёт. Хранится: параметры, размеры, f (меш/Монте-Карло), образец и
волновод, жёсткость/прочность, график сходимости Монте-Карло, воксельная картинка,
карта напряжений, полярная диаграмма модуля Юнга, кривые E(f), sigma(f) для формы.
"""
import contextlib
import datetime
import json
import os
import re
import shutil
import sqlite3

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib

import lattice_cell as L

SCHEMA = """
CREATE TABLE IF NOT EXISTS records(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, name TEXT, notes TEXT,
  shape TEXT, shape_ru TEXT, f_target REAL, f_mesh REAL, f_mc REAL, a_mm REAL,
  feature_mm REAL, feature_kind TEXT, gap_mm REAL, seg INTEGER, limited_by TEXT, dmin REAL, gapmin REAL,
  folder TEXT, params_json TEXT, report TEXT);
CREATE TABLE IF NOT EXISTS sample(
  record_id INTEGER, waveguide TEXT, W REAL, H REAL, T REAL, fit TEXT, nx INTEGER, ny INTEGER, nz INTEGER,
  n_cells INTEGER, f_sample REAL, stretch_pct REAL, f0_ghz REAL, eps_resin REAL, eps_eff REAL, eps_rule TEXT,
  t_quarter_mm REAL);
CREATE TABLE IF NOT EXISTS mech(
  record_id INTEGER, E_s REAL, sigma_s REAL, nu REAL, grid INTEGER,
  Ex REAL, Ey REAL, Ez REAL, Gyz REAL, Gxz REAL, Gxy REAL, sx REAL, sy REAL, sz REAL, eff REAL, aniso REAL);
CREATE TABLE IF NOT EXISTS mc(record_id INTEGER, n_points INTEGER, f_mc REAL);
CREATE TABLE IF NOT EXISTS curves(
  record_id INTEGER, shape TEXT, f REAL, E_rel REAL, G_rel REAL, strength_rel REAL, eff REAL,
  E_MPa REAL, sigma_MPa REAL);
CREATE TABLE IF NOT EXISTS em(
  record_id INTEGER, wave TEXT, mode TEXT, n_layers INTEGER, T_mm REAL, n_c INTEGER, f_ghz REAL,
  eps_mat REAL, sigma_mat REAL, s11_re REAL, s11_im REAL, s21_re REAL, s21_im REAL, absorption REAL);
CREATE TABLE IF NOT EXISTS files(record_id INTEGER, kind TEXT, path TEXT);
"""


def _slug(s):
    return re.sub(r"[^\w\-]+", "_", s, flags=re.UNICODE).strip("_")[:40]


def _save_fig(fig, path, dpi=140):
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")


# ----------------------------------------------------------------------------
# Графика (Figure без pyplot - безопасно в фоновом потоке)
# ----------------------------------------------------------------------------
def plot_mesh(tm, path, title=""):
    fig = Figure(figsize=(5.2, 5.2))
    ax = fig.add_subplot(111, projection="3d")
    tri = tm.vertices[tm.faces]
    shade = 0.55 + 0.45 * np.clip(tm.face_normals @ np.array([0.4, -0.5, 0.75]), 0, 1)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=matplotlib.cm.Blues(shade * 0.8), edgecolor="none"))
    lo, hi = tm.bounds
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()
    _save_fig(fig, path, 150)


def plot_voxels(shape, s, path, n=22):
    g = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    vox = L.occupancy(shape, s, np.c_[X.ravel(), Y.ravel(), Z.ravel()]).reshape(n, n, n)
    fig = Figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.voxels(vox, facecolors=(0.2, 0.45, 0.8, 0.85), edgecolor=(0, 0, 0, 0.15))
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    ax.set_title("Монте-Карло: воксели материала (одна ячейка)", fontsize=9)
    _save_fig(fig, path, 150)


def draw_mc_convergence(fig, ns, fs, f_target, f_mesh):
    fig.clear()
    ax = fig.add_subplot(111)
    ax.semilogx(ns, np.asarray(fs) * 100, "o-", label="Монте-Карло (Соболь)")
    ax.axhline(f_mesh * 100, color="k", ls="--", lw=1, label=f"меш STL: {f_mesh * 100:.2f} %")
    ax.axhline(f_target * 100, color="r", ls=":", lw=1, label=f"задано: {f_target * 100:.2f} %")
    ax.set_xlabel("Число точек N")
    ax.set_ylabel("Объёмная доля f, %")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Сходимость оценки f по методу Монте-Карло", fontsize=10)


def plot_mc_convergence(ns, fs, f_target, f_mesh, path):
    fig = Figure(figsize=(6, 4))
    draw_mc_convergence(fig, ns, fs, f_target, f_mesh)
    _save_fig(fig, path)


def draw_vm_map(fig, hom, subtitle=""):
    fig.clear()
    fig.set_layout_engine("constrained")
    vm = hom["vm_x"]
    n = vm.shape[2]
    ks = [n // 4, n // 2, (3 * n) // 4]
    cmap = matplotlib.colormaps["inferno"].copy()
    cmap.set_bad("white")
    axs = fig.subplots(1, 3)
    im = None
    for i, k in enumerate(ks):
        ax = axs[i]
        im = ax.imshow(np.ma.masked_invalid(vm[:, :, k]).T, origin="lower", extent=(0, 1, 0, 1),
                       cmap=cmap, vmin=0, vmax=1)
        ax.set_title(f"сечение z = {(k + 0.5) / n:.2f} a", fontsize=9)
        ax.set_xlabel("x / a")
        ax.set_ylabel("y / a")
    fig.colorbar(im, ax=list(axs), shrink=0.85, label="σ_Мизес / σ_текуч.")
    fig.suptitle("Карта напряжений при одноосной нагрузке вдоль x (оценка, КЭ-сетка)"
                 + (f"\n{subtitle}" if subtitle else ""), fontsize=10)


def plot_vm_map(hom, path):
    fig = Figure(figsize=(11, 3.8), layout="constrained")
    draw_vm_map(fig, hom)
    _save_fig(fig, path)


def draw_polar_E(fig, hom, E_s, subtitle=""):
    fig.clear()
    fig.set_layout_engine("constrained")
    th = np.arange(0, 361, 3)
    for i, (pl, ttl) in enumerate((("100", "плоскость (001): от x к y"),
                                   ("110", "плоскость (1-10): от [110] к [001]"))):
        ax = fig.add_subplot(1, 2, i + 1, projection="polar")
        e = L.directional_E(hom["C"], th, pl) * E_s
        ax.plot(np.radians(th), e)
        ax.set_title(ttl, fontsize=9)
        ax.set_rmin(0)
    fig.suptitle("Модуль Юнга структуры по направлениям, МПа" + (f"\n{subtitle}" if subtitle else ""), fontsize=10)


def plot_polar_E(hom, E_s, path):
    fig = Figure(figsize=(9.5, 4.5), layout="constrained")
    draw_polar_E(fig, hom, E_s)
    _save_fig(fig, path)


def plot_curves(shape, pts, cur, E_s, sigma_s, path):
    fig = Figure(figsize=(10, 4))
    a1, a2 = fig.add_subplot(121), fig.add_subplot(122)
    pts = sorted(pts, key=lambda d: d["f"])
    a1.plot([d["f"] * 100 for d in pts], [d["E"] * E_s for d in pts], "o-")
    a2.plot([d["f"] * 100 for d in pts], [d["strength"] * sigma_s for d in pts], "o-", color="C1")
    if cur:
        a1.plot([cur["f"] * 100], [cur["E"] * E_s], "r*", ms=14, label="эта запись")
        a2.plot([cur["f"] * 100], [cur["strength"] * sigma_s], "r*", ms=14, label="эта запись")
        a1.legend(fontsize=8)
    a1.set_ylabel("E_эфф, МПа")
    a2.set_ylabel("σ_эфф (1-я текучесть), МПа")
    for a in (a1, a2):
        a.set_xlabel("f, %")
        a.grid(alpha=0.3)
    fig.suptitle(f"{L.SHAPE_RU[shape]}: жёсткость и прочность от f (E_s={E_s:g}, σ_s={sigma_s:g} МПа)", fontsize=10)
    _save_fig(fig, path)


# ----------------------------------------------------------------------------
# База данных
# ----------------------------------------------------------------------------
class LatticeDB:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        os.makedirs(os.path.join(self.root, "records"), exist_ok=True)
        with self._con() as c:
            c.executescript(SCHEMA)

    @contextlib.contextmanager
    def _con(self):
        c = sqlite3.connect(os.path.join(self.root, "lattice.sqlite"))
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # ---- чтение
    def list_records(self):
        q = """SELECT r.id, r.created, r.name, r.shape_ru, r.f_target, r.a_mm, r.feature_mm, r.gap_mm,
                      s.waveguide, s.W, s.H, s.T, m.Ex, m.Ey, m.Ez, m.sx, m.sy, m.sz
               FROM records r LEFT JOIN sample s ON s.record_id=r.id LEFT JOIN mech m ON m.record_id=r.id
               ORDER BY r.id DESC"""
        with self._con() as c:
            return [dict(r) for r in c.execute(q)]

    def get_record(self, rid):
        with self._con() as c:
            r = c.execute("SELECT * FROM records WHERE id=?", (rid,)).fetchone()
            if r is None:
                return None
            d = dict(r)
            d["files"] = [dict(x) for x in c.execute("SELECT kind,path FROM files WHERE record_id=?", (rid,))]
            s = c.execute("SELECT * FROM sample WHERE record_id=?", (rid,)).fetchone()
            d["sample"] = dict(s) if s else None
            m = c.execute("SELECT * FROM mech WHERE record_id=?", (rid,)).fetchone()
            d["mech"] = dict(m) if m else None
            return d

    def abspath(self, rel):
        return os.path.join(self.root, rel)

    def delete_record(self, rid):
        with self._con() as c:
            row = c.execute("SELECT folder FROM records WHERE id=?", (rid,)).fetchone()
            for t in ("sample", "mech", "mc", "curves", "em", "files"):
                c.execute(f"DELETE FROM {t} WHERE record_id=?", (rid,))
            c.execute("DELETE FROM records WHERE id=?", (rid,))
        if row and row["folder"]:
            shutil.rmtree(self.abspath(row["folder"]), ignore_errors=True)
        self.export_xlsx()

    # ---- ЭМ-расчёт стека
    def add_em_record(self, q, plan, res, report, name, notes=""):
        """Сохраняет расчёт FDTD: строки таблицы em (по частоте), data.json (всё для повторения) и график."""
        T = float(sum(ly["T_used"] for ly in plan))
        f_avg = float(sum(ly["f"] * ly["T_used"] for ly in plan) / T)
        layers = []
        for ly in plan:
            d = {k: ly[k] for k in ("shape", "f", "s", "a", "nz", "T_used")}
            if L.is_voxel(ly["shape"]):
                arr = L.voxel_array(ly["shape"])
                d["voxels"] = dict(shape=list(arr.shape), bits="".join("1" if v else "0" for v in arr.ravel()))
            layers.append(d)
        keys = ("layers", "W", "H", "common", "fit", "mode", "wave", "f0", "f1", "npts", "n_c", "T", "dmin",
                "gapmin", "seg", "rule", "mat_label", "ffield", "auto", "tol", "max_points")
        params = dict(em_stack={k: q.get(k) for k in keys})
        params["em_stack"]["table"] = [[float(x) for x in col] for col in q["table"]]
        cplx = lambda v: [[float(x.real), float(x.imag)] for x in v]
        data = dict(params, plan=layers, f=[float(x) for x in res["f"]], S11=cplx(res["S11"]), S21=cplx(res["S21"]),
                    grid=dict(nx=res["nx"], ny=res["ny"], nz=res["nz"], dx=res["dx"], dy=res["dy"], dz=res["dz"]),
                    not_decayed=res["not_decayed"], auto_info=res["auto"])
        with self._con() as c:
            rid = c.execute("""INSERT INTO records(created,name,notes,shape,shape_ru,f_target,params_json,report)
                VALUES(?,?,?,?,?,?,?,?)""", (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name, notes,
                "stack", f"ЭМ: стек, слоёв {len(plan)}", f_avg, json.dumps(params, ensure_ascii=False), report)
                ).lastrowid
            rel = os.path.join("records", f"{rid:05d}_em")
            os.makedirs(self.abspath(rel), exist_ok=True)
            c.execute("UPDATE records SET folder=? WHERE id=?", (rel, rid))
            for i, f in enumerate(res["f"]):
                a, b = res["S11"][i], res["S21"][i]
                c.execute("INSERT INTO em VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    rid, q["wave"], q["mode"], len(plan), T, q["n_c"], float(f), float(res["eps_f"][i]),
                    float(res["sigma_f"][i]), float(a.real), float(a.imag), float(b.real), float(b.imag),
                    float(res["A"][i])))
            jp = os.path.join(rel, "data.json")
            with open(self.abspath(jp), "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False)
            fig = Figure(figsize=(6, 4))
            ax = fig.add_subplot(111)
            ax.plot(res["f"], np.abs(res["S11"]), "o-", label="|S11|")
            ax.plot(res["f"], np.abs(res["S21"]), "o-", label="|S21|")
            ax.plot(res["f"], res["A"], "k--", label="поглощение")
            ax.set_xlabel("Частота, ГГц")
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            png = os.path.join(rel, "spectrum.png")
            _save_fig(fig, self.abspath(png))
            c.executemany("INSERT INTO files VALUES(?,?,?)", [(rid, "em_data", jp), (rid, "em_spectrum", png)])
        self.export_xlsx()
        return rid

    # ---- создание записи
    def add_record(self, p, res, name, notes="", with_curves=True, curve_fs=None, curve_cache=None,
                   progress=lambda m: None):
        """p, res - параметры и результат compute() из GUI. Возвращает id записи."""
        shape, s, a, r = p["shape"], res["s"], res["a"], res["r"]
        cell = res["cell"]
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._con() as c:
            cur = c.execute("INSERT INTO records(created,name,notes) VALUES(?,?,?)", (now, name, notes))
            rid = cur.lastrowid
        folder_rel = os.path.join("records", f"{rid:04d}_{shape}_f{int(round(p['f'] * 100)):02d}_{_slug(name)}")
        folder = self.abspath(folder_rel)
        os.makedirs(folder, exist_ok=True)
        files = []

        def reg(kind, fname):
            files.append((kind, os.path.join(folder_rel, fname)))

        try:
            f_mesh = cell.volume() / a ** 3
            # --- модели
            progress("Запись STL/3MF ячейки…")
            tm_cell = L.to_trimesh(cell)
            tm_cell.export(os.path.join(folder, "cell.stl")); reg("stl_cell", "cell.stl")
            L.export_3mf(tm_cell, os.path.join(folder, "cell.3mf"), "cell"); reg("3mf_cell", "cell.3mf")
            plot_mesh(tm_cell, os.path.join(folder, "preview_cell.png"),
                      f"{L.SHAPE_RU[shape]}, f = {p['f'] * 100:.0f} %, a = {a:.2f} мм")
            reg("preview", "preview_cell.png")
            if res.get("sample") is not None:
                progress("Запись STL/3MF образца…")
                tm_s = L.to_trimesh(res["sample"])
                tm_s.export(os.path.join(folder, "sample.stl")); reg("stl_sample", "sample.stl")
                L.export_3mf(tm_s, os.path.join(folder, "sample.3mf"), "sample"); reg("3mf_sample", "sample.3mf")
                plot_mesh(res["tm"], os.path.join(folder, "preview_sample.png"), "Образец (прорежено для просмотра)")
                reg("preview", "preview_sample.png")
            # --- Монте-Карло
            progress("Монте-Карло: сходимость и воксели…")
            ns, fs = L.mc_convergence(shape, s, 18)
            plot_mc_convergence(ns, fs, p["f"], f_mesh, os.path.join(folder, "mc_convergence.png"))
            reg("mc_convergence", "mc_convergence.png")
            plot_voxels(shape, s, os.path.join(folder, "mc_voxels.png")); reg("mc_voxels", "mc_voxels.png")
            f_mc = float(fs[-1])
            # --- прочность
            progress("Механика: КЭ-гомогенизация…")
            E_s, sig_s, nu, n = p["Es"], p["sigma"], p["nu"], max(12, p["mech_n"])
            hom = L.homogenize(shape, s, n=n, nu=nu, fields=True)
            plot_vm_map(hom, os.path.join(folder, "strength_vm_map.png")); reg("strength_vm_map", "strength_vm_map.png")
            plot_polar_E(hom, E_s, os.path.join(folder, "strength_polar_E.png")); reg("strength_polar_E", "strength_polar_E.png")
            Emin = min(hom["E"])
            cur_pt = dict(f=p["f"], E=Emin, strength=min(hom["strength"].values()))
            curve_rows = []
            if with_curves:
                fl = curve_fs or [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
                pts = []
                for i, f in enumerate(fl, 1):
                    progress(f"Кривые E(f), σ(f): {i}/{len(fl)}…")
                    key = (shape, round(f, 4))
                    d = (curve_cache or {}).get(key)
                    if d is None or "E" not in d:
                        d = L.curve_point(shape, f, n_mech=12, nu=nu)
                        if curve_cache is not None:
                            curve_cache[key] = d
                    pts.append(d)
                    curve_rows.append((rid, shape, f, d["E"], d["G"], d["strength"], d["eff"],
                                       d["E"] * E_s, d["strength"] * sig_s))
                plot_curves(shape, pts, cur_pt, E_s, sig_s, os.path.join(folder, "strength_curves.png"))
                reg("strength_curves", "strength_curves.png")
            # --- текст
            if L.is_voxel(shape):
                import lattice_voxels as V
                V.save_shape(folder, shape[4:], L.voxel_array(shape), None, "копия фигуры для этой записи")
                os.replace(os.path.join(folder, V._safe(shape[4:]) + ".json"), os.path.join(folder, "voxel_shape.json"))
                reg("voxel_shape", "voxel_shape.json")
            with open(os.path.join(folder, "report.txt"), "w", encoding="utf-8") as fh:
                fh.write(res["report"])
            reg("report", "report.txt")
            pj = {k: v for k, v in p.items()}
            with open(os.path.join(folder, "params.json"), "w", encoding="utf-8") as fh:
                json.dump(pj, fh, ensure_ascii=False, indent=2, default=str)
            reg("params", "params.json")
            # --- SQL
            progress("Запись в базу…")
            wg = res.get("wg") or {}
            info = res.get("info")
            with self._con() as c:
                c.execute("""UPDATE records SET shape=?,shape_ru=?,f_target=?,f_mesh=?,f_mc=?,a_mm=?,feature_mm=?,
                             feature_kind=?,gap_mm=?,seg=?,limited_by=?,dmin=?,gapmin=?,folder=?,params_json=?,report=?
                             WHERE id=?""",
                          (shape, L.SHAPE_RU[shape], p["f"], f_mesh, f_mc, a, r["strut"], L.feature_label(shape),
                           r["gap"], p["seg"], r["limited_by"], p["dmin"], p["gapmin"], folder_rel,
                           json.dumps(pj, ensure_ascii=False, default=str), res["report"], rid))
                if info:
                    W, H, T = p["dims"]
                    c.execute("INSERT INTO sample VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                              (rid, wg.get("name", ""), W, H, T, p["fit"], *info["n"], info["n_cells"],
                               info["f_sample"], info["dev"], wg.get("f0"), wg.get("eps"), wg.get("eps_eff"),
                               wg.get("rule", ""), wg.get("t_quarter")))
                G = hom["G"]
                c.execute("INSERT INTO mech VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          (rid, E_s, sig_s, nu, n, *(e * E_s for e in hom["E"]), *(g * E_s for g in G),
                           *(hom["strength"][k] * sig_s for k in "xyz"), Emin / p["f"], max(hom["E"]) / Emin))
                c.executemany("INSERT INTO mc VALUES(?,?,?)", [(rid, int(nn), float(ff)) for nn, ff in zip(ns, fs)])
                if curve_rows:
                    c.executemany("INSERT INTO curves VALUES(?,?,?,?,?,?,?,?,?)", curve_rows)
                c.executemany("INSERT INTO files VALUES(?,?,?)", [(rid, k, pth) for k, pth in files])
            progress("Обновление xlsx…")
            self.export_xlsx()
            return rid
        except Exception:
            with self._con() as c:
                for t in ("sample", "mech", "mc", "curves", "em", "files"):
                    c.execute(f"DELETE FROM {t} WHERE record_id=?", (rid,))
                c.execute("DELETE FROM records WHERE id=?", (rid,))
            shutil.rmtree(folder, ignore_errors=True)
            raise

    # ---- xlsx
    def export_xlsx(self, path=None):
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter
        path = path or os.path.join(self.root, "lattice_db.xlsx")
        sheets = [
            ("Структуры", """SELECT id AS "ID", created AS "Дата", name AS "Название", shape_ru AS "Форма",
                 ROUND(f_target*100,2) AS "f задано, %", ROUND(f_mesh*100,3) AS "f по STL, %",
                 ROUND(f_mc*100,3) AS "f Монте-Карло, %", ROUND(a_mm,3) AS "Размер ячейки a, мм",
                 feature_kind AS "Тип размера", ROUND(feature_mm,3) AS "Стойка/стенка, мм",
                 ROUND(gap_mm,3) AS "Просвет, мм", limited_by AS "Лимитирует", dmin AS "d_min, мм",
                 gapmin AS "Просвет_min, мм", seg AS "Сегментов", folder AS "Папка", notes AS "Заметки"
                 FROM records ORDER BY id"""),
            ("Образцы", """SELECT record_id AS "ID", waveguide AS "Волновод", W AS "Ширина, мм", H AS "Высота, мм",
                 ROUND(T,3) AS "Толщина, мм", fit AS "Подгонка", nx AS "Ячеек X", ny AS "Ячеек Y", nz AS "Ячеек Z",
                 n_cells AS "Всего ячеек", ROUND(f_sample*100,3) AS "f образца, %", ROUND(stretch_pct,2) AS "Растяжение, %",
                 f0_ghz AS "f0, ГГц", eps_resin AS "ε смолы", ROUND(eps_eff,3) AS "ε эфф. (оценка)",
                 eps_rule AS "Формула смешения", ROUND(t_quarter_mm,3) AS "λ/4 в материале, мм" FROM sample ORDER BY record_id"""),
            ("Монте-Карло", """SELECT record_id AS "ID", n_points AS "Число точек N", ROUND(f_mc*100,4) AS "f, %"
                 FROM mc ORDER BY record_id, n_points"""),
            ("Прочность", """SELECT record_id AS "ID", E_s AS "E материала, МПа", sigma_s AS "σ материала, МПа", nu AS "ν",
                 grid AS "Сетка КЭ", ROUND(Ex,1) AS "E_x, МПа", ROUND(Ey,1) AS "E_y, МПа", ROUND(Ez,1) AS "E_z, МПа",
                 ROUND(Gyz,1) AS "G_yz, МПа", ROUND(Gxz,1) AS "G_xz, МПа", ROUND(Gxy,1) AS "G_xy, МПа",
                 ROUND(sx,2) AS "σ_x (1-я текучесть), МПа", ROUND(sy,2) AS "σ_y, МПа", ROUND(sz,2) AS "σ_z, МПа",
                 ROUND(eff,3) AS "E/f", ROUND(aniso,3) AS "Анизотропия" FROM mech ORDER BY record_id"""),
            ("Кривые E,σ(f)", """SELECT record_id AS "ID", shape AS "Форма", ROUND(f*100,1) AS "f, %",
                 ROUND(E_rel,4) AS "E/E_s", ROUND(G_rel,4) AS "G/E_s", ROUND(strength_rel,4) AS "σ/σ_s",
                 ROUND(eff,4) AS "E/f", ROUND(E_MPa,1) AS "E, МПа", ROUND(sigma_MPa,2) AS "σ, МПа"
                 FROM curves ORDER BY record_id, f"""),
            ("ЭМ-расчёты", """SELECT record_id AS "ID", wave AS "Волна", mode AS "Режим", n_layers AS "Слоёв",
                 ROUND(T_mm,3) AS "Толщина, мм", n_c AS "Ячеек сетки", f_ghz AS "f, ГГц", eps_mat AS "ε′ материала",
                 sigma_mat AS "σ материала, См/м", s11_re AS "S11 Re", s11_im AS "S11 Im", s21_re AS "S21 Re",
                 s21_im AS "S21 Im", absorption AS "Поглощение" FROM em ORDER BY record_id, f_ghz"""),
            ("Файлы", """SELECT record_id AS "ID", kind AS "Тип", path AS "Путь" FROM files ORDER BY record_id"""),
        ]
        wb = Workbook()
        wb.remove(wb.active)
        with self._con() as c:
            for title, q in sheets:
                ws = wb.create_sheet(title)
                cur = c.execute(q)
                heads = [d[0] for d in cur.description]
                ws.append(heads)
                for row in cur:
                    ws.append(list(row))
                for cell in ws[1]:
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill("solid", fgColor="305496")
                    cell.alignment = Alignment(wrap_text=True, vertical="center")
                ws.freeze_panes = "B2"
                for i, h in enumerate(heads, 1):
                    width = max([len(str(h)) * 0.9] + [len(str(x.value)) for x in ws[get_column_letter(i)][1:60]
                                                          if x.value is not None])
                    ws.column_dimensions[get_column_letter(i)].width = min(48, max(9, width + 2))
        wb.save(path)
        return path
