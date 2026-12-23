#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lattice_materials.py - таблицы измерений материала (частота, ε′, ε″): разбор файлов и библиотека.

Значения используются в расчётах как есть, без подгоночных моделей. Время exp(+j w t): ε = ε′ − j ε″.
"""
import json
import os
import re

import numpy as np

UNITS = {"ГГц": 1.0, "МГц": 1e-3, "Гц": 1e-9}


# ----------------------------------------------------------------------------
# Разбор таблицы и файлов
# ----------------------------------------------------------------------------
def parse_rows(text):
    """Строки «частота ε′ ε″» (пробел, табуляция, ';' или ','; точка или запятая как десятичный знак).
    Заголовки и комментарии '#' пропускаются. Возвращает (f_сырая, ε′, ε″) по возрастанию f."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ";" in line:
            toks = [t.strip().replace(",", ".") for t in line.split(";")]
        elif "\t" in line:
            toks = [t.strip().replace(",", ".") for t in line.split("\t")]
        elif line.count(",") >= 2 and " " not in line:
            toks = [t.strip() for t in line.split(",")]
        else:
            toks = [t.replace(",", ".") for t in line.split()]
        try:
            vals = [float(t) for t in toks if t != ""]
        except ValueError:
            continue
        if len(vals) >= 3:
            rows.append(vals[:3])
    if not rows:
        raise ValueError("Не найдено ни одной строки вида «частота  ε′  ε″»")
    a = np.array(rows, float)
    a = a[np.argsort(a[:, 0])]
    return a[:, 0], a[:, 1], np.abs(a[:, 2])


def detect_unit(f_raw):
    """Единицы частоты по порядку величины: >=1e6 - Гц, >=1e3 - МГц, иначе ГГц."""
    med = float(np.median(np.abs(f_raw)))
    return "Гц" if med >= 1e6 else ("МГц" if med >= 1e3 else "ГГц")


def parse_table(text, unit="ГГц"):
    """Как parse_rows, но частота переводится в ГГц по выбранным единицам."""
    f, e1, e2 = parse_rows(text)
    f = f * UNITS[unit]
    if np.any(f <= 0):
        raise ValueError("Частоты должны быть положительными")
    return f, e1, e2


def _classify(h):
    h = str(h).strip().lower().replace(" ", "")
    if re.match(r"^(f|freq|frequency|част)", h):
        return "f"
    if re.match(r"^(mr|mu_r|mur|mu'|μ'|μ′|mu1)", h):
        return "mr"
    if re.match(r"^(mim|mu_i|mu_im|mu''|μ''|μ″|mu2)", h):
        return "mim"
    if re.match(r"^(ei|eim|e_i|e_im|epsi|eps_i|eps_im|eps2|e2|e''|eps''|ε''|ε″|epsilon_i|epsilon''|im|imag)", h):
        return "e2"
    if re.match(r"^(er|e_r|epsr|eps_r|eps_re|eps1|e1|e'|eps'|ε'|ε′|epsilon_r|epsilon'|re|real)", h):
        return "e1"
    return None


def read_xlsx(path):
    """Чтение xlsx: ищет столбцы частоты, ε′, ε″ по заголовкам (f, er, eim, ... ), иначе берёт первые три
    числовых столбца. Столбцы mr, mim (магнитная проницаемость) проверяются: μ ≠ 1 даёт предупреждение.
    Возвращает dict(f_raw, e1, e2, unit, notes, name_hint, wt_hint)."""
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb.worksheets[0]
    rows = [r for r in ws.iter_rows(values_only=True)]
    wb.close()
    if not rows:
        raise ValueError("Файл пуст")
    cols, start = {}, 0
    head = rows[0]
    for j, h in enumerate(head):
        if isinstance(h, str):
            k = _classify(h)
            if k and k not in cols:
                cols[k] = j
    if all(k in cols for k in ("f", "e1", "e2")):
        start = 1
    else:
        cols = {"f": 0, "e1": 1, "e2": 2}
        start = 1 if isinstance(head[0], str) else 0
    data = []
    for r in rows[start:]:
        try:
            vals = [float(r[cols[k]]) for k in ("f", "e1", "e2")]
        except (TypeError, ValueError, IndexError):
            continue
        mu = [float(r[cols[k]]) if k in cols and r[cols[k]] is not None else None for k in ("mr", "mim")]
        data.append(vals + mu)
    if not data:
        raise ValueError("В файле не найдены числовые строки (частота, ε′, ε″)")
    arr = np.array([[np.nan if v is None else v for v in d] for d in data], float)
    arr = arr[np.argsort(arr[:, 0])]
    notes = []
    if "mr" in cols or "mim" in cols:
        mr, mim = arr[:, 3], arr[:, 4]
        if (np.nanmax(np.abs(mr - 1)) > 1e-6 if np.isfinite(mr).any() else False) or \
                (np.nanmax(np.abs(mim)) > 1e-6 if np.isfinite(mim).any() else False):
            notes.append("В файле μ ≠ 1: магнитная проницаемость в расчётах не учитывается (принято μ = 1)")
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*[_\- ]?\s*(?:wt|вес)", stem, flags=re.IGNORECASE)
    wt_hint = float(m.group(1).replace(",", ".")) if m else None
    return dict(f_raw=arr[:, 0], e1=arr[:, 1], e2=np.abs(arr[:, 2]), unit=detect_unit(arr[:, 0]),
                notes=notes, name_hint=stem, wt_hint=wt_hint)


def read_file(path):
    """xlsx/xlsm или текстовый файл (csv, txt, dat)."""
    if path.lower().endswith((".xlsx", ".xlsm")):
        return read_xlsx(path)
    txt = None
    for enc in ("utf-8-sig", "cp1251"):
        try:
            with open(path, encoding=enc) as fh:
                txt = fh.read()
            break
        except UnicodeDecodeError:
            continue
    f, e1, e2 = parse_rows(txt)
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*[_\- ]?\s*(?:wt|вес)", stem, flags=re.IGNORECASE)
    return dict(f_raw=f, e1=e1, e2=e2, unit=detect_unit(f), notes=[], name_hint=stem,
                wt_hint=float(m.group(1).replace(",", ".")) if m else None)


# ----------------------------------------------------------------------------
# Библиотека
# ----------------------------------------------------------------------------
def _safe(s):
    return re.sub(r"[^\w\-]+", "_", s, flags=re.UNICODE).strip("_") or "material"


class MaterialLibrary:
    """Папка JSON-файлов: по одному на материал (название, необязательная концентрация УНТ, таблица в ГГц)."""

    def __init__(self, folder):
        self.folder = folder
        self.items = []
        self.load()

    def load(self):
        self.items = []
        if not os.path.isdir(self.folder):
            return
        for fn in sorted(os.listdir(self.folder)):
            if fn.lower().endswith(".json"):
                try:
                    with open(os.path.join(self.folder, fn), encoding="utf-8") as fh:
                        d = json.load(fh)
                    name = d.get("name") or f"{d['base']} {float(d['wt']):g} вес. %"      # старый формат
                    wt = d.get("wt")
                    self.items.append(dict(name=name, wt=None if wt is None else float(wt),
                                           f=np.array(d["f"], float), e1=np.array(d["e1"], float),
                                           e2=np.array(d["e2"], float), notes=d.get("notes", "")))
                except Exception:                                    # noqa: BLE001
                    continue

    def add(self, name, wt, f, e1, e2, notes=""):
        name = (name or "").strip()
        if not name:
            raise ValueError("Укажите название материала")
        if wt is not None and not 0 <= wt <= 100:
            raise ValueError("Концентрация УНТ должна быть в диапазоне 0-100 вес. %")
        os.makedirs(self.folder, exist_ok=True)
        d = dict(name=name, wt=None if wt is None else float(wt), f=[float(x) for x in f],
                 e1=[float(x) for x in e1], e2=[float(x) for x in e2], notes=notes)
        path = os.path.join(self.folder, f"{_safe(name)}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=1)
        self.load()
        return path

    def delete(self, name):
        p = os.path.join(self.folder, f"{_safe(name)}.json")
        if os.path.exists(p):
            os.remove(p)
        self.load()

    def sorted_items(self):
        return sorted(self.items, key=lambda it: (it["wt"] is None, it["wt"] or 0, it["name"]))

    def get(self, name):
        for it in self.items:
            if it["name"] == name:
                return it
        return None
