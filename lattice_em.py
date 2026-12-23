"""
lattice_em.py - электромагнитный анализ многослойных решётчатых структур (3D FDTD, сетка Йи).

Моделируется реальная геометрия каждого слоя. Два режима:
  plane - плоская волна нормально, поляризация Ex, периодичность по x и y (общий период слоёв);
  te10  - волна H10 в прямоугольном волноводе W x H: металлические стенки, всё сечение, поляризация Ey.
За структурой - либо свободное пространство (S11, S21), либо металлическая стенка (только отражение).
По z - поглощающие слои CPML. Материал задан таблицей (f, ε′, ε″): на каждую частоту отдельный прогон,
потери задаются через σ(f) = 2 pi f eps0 ε″.

Единицы: мм, нс, ГГц. Поля нормированы на амплитуду падающей волны 1 В/м. Время exp(+j w t).
"""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

import lattice_cell as L

C = 299.792458                       # мм/нс
EPS0 = 8.8541878128e-12              # Ф/м
MU0 = 4e-7 * math.pi
ETA0 = 376.730313668


# ----------------------------------------------------------------------------
# Материалы и геометрия слоя
# ----------------------------------------------------------------------------
def sigma_equiv(sigma_dc, eps_r, tan_d, f_ghz):
    """Эквивалентная проводимость (См/м): проводимость постоянного тока + диэлектрические потери
    на частоте f: sigma_d = 2 pi f eps0 eps' tg(delta)."""
    return sigma_dc + 2 * math.pi * f_ghz * 1e9 * EPS0 * eps_r * tan_d


def skin_depth_mm(sigma, f_ghz):
    """Глубина скин-слоя (мм) в проводящем материале (mu_r = 1)."""
    if sigma <= 0:
        return float("inf")
    return 1e3 * math.sqrt(2 / (2 * math.pi * f_ghz * 1e9 * MU0 * sigma))


def material_at(table, freqs):
    """ε′ и σ = 2 pi f eps0 ε″ на частотах freqs (ГГц) по таблице (f, ε′, ε″). Без экстраполяции."""
    ft, e1, e2 = (np.asarray(x, float) for x in table)
    order = np.argsort(ft)
    ft, e1, e2 = ft[order], e1[order], np.abs(e2[order])
    f = np.atleast_1d(np.asarray(freqs, float))
    if f.min() < ft[0] - 1e-6 or f.max() > ft[-1] + 1e-6:
        raise ValueError(f"Частоты {f.min():g}-{f.max():g} ГГц выходят за таблицу материала "
                         f"({ft[0]:g}-{ft[-1]:g} ГГц)")
    eps_re = np.interp(f, ft, e1)
    sigma = 2 * math.pi * f * 1e9 * EPS0 * np.interp(f, ft, e2)
    return eps_re, sigma


# ----------------------------------------------------------------------------
# Сетка и геометрия стека
# ----------------------------------------------------------------------------
def common_period(plan):
    """Общий период в плоскости (мм): наибольший a, кратный всем остальным; иначе ValueError."""
    plan = [ly for ly in plan if ly["shape"] != "solid"]
    P = max((ly["a"] for ly in plan), default=1.0)
    for ly in plan:
        k = P / ly["a"]
        if abs(k - round(k)) > 1e-3:
            raise ValueError(f"Размеры ячеек слоёв не кратны ({ly['a']:g} и {P:g} мм): для плоской волны задайте "
                             "единый или кратный a, либо выберите режим H10")
    return P


def build_grid(plan, n_c, wave="plane", W=None, H=None, fit="stretch"):
    """plan: список dict(shape, s, a, T_used). n_c - ячеек сетки на наименьшую элементарную ячейку.
    Возвращает dict(slab (nx, ny, nz) bool, dx, dy, dz, wave, W)."""
    h = min((ly["a"] / fit_grid(ly["shape"], n_c) for ly in plan if ly["shape"] != "solid"),
            default=min([0.25] + [ly["T_used"] / n_c for ly in plan]))
    if wave == "te10":
        size = (float(W), float(H))
    else:
        P = common_period(plan)
        size = (P, P)
    nx, ny = (max(2, int(round(v / h))) for v in size)
    dx, dy = size[0] / nx, size[1] / ny
    bounds = np.concatenate([[0.0], np.cumsum([ly["T_used"] for ly in plan])])
    kb = np.round(bounds / h).astype(int)
    nz = int(kb[-1])
    dz = bounds[-1] / nz
    slab = np.zeros((nx, ny, nz), bool)
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    for ly, z0, z1 in zip(plan, bounds[:-1], bounds[1:]):
        ks = np.nonzero(((np.arange(nz) + 0.5) * dz >= z0) & ((np.arange(nz) + 0.5) * dz < z1))[0]
        if ly["shape"] == "solid":
            slab[:, :, ks] = True
            continue
        a = ly["a"]
        ax_, ay_ = a, a
        if wave == "te10" and fit == "stretch":                   # как в build_sample
            ax_ = size[0] / max(1, round(size[0] / a))
            ay_ = size[1] / max(1, round(size[1] / a))
        ux, uy = (x / ax_) % 1.0, (y / ay_) % 1.0
        X, Y = np.meshgrid(ux, uy, indexing="ij")
        for k in ks:
            uz = (((k + 0.5) * dz - z0) / a) % 1.0
            pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, uz)]
            slab[:, :, k] = L.occupancy(ly["shape"], ly["s"], pts).reshape(nx, ny)
    return dict(slab=slab, dx=dx, dy=dy, dz=dz, wave=wave, W=size[0], H=size[1])


def layout(grid, npml=12):
    n = grid["slab"].shape[2]
    per = max(12, int(round(max(grid["dx"], grid["dy"]) / grid["dz"] * 12)))
    k_src = npml + 4
    k_m1 = k_src + per // 2 + 4
    z0 = k_m1 + per + 2
    z1 = z0 + n
    k_m2 = z1 + per + 2
    return dict(npml=npml, k_src=k_src, k_m1=k_m1, z0=z0, z1=z1, k_m2=k_m2, nz=k_m2 + 6 + npml)


def fit_grid(shape, n_c):
    """Число ячеек FDTD на период: для воксельных форм кратно воксельной сетке."""
    if L.is_voxel(shape):
        n0 = L.voxel_array(shape).shape[0]
        return n0 * max(1, int(round(n_c / n0)))
    return int(n_c)


def _edge_avg(Cc):
    """Усреднение ячеечного массива в позиции компонент E (Ex, Ey, Ez)."""
    r = np.roll
    cx = (Cc + r(Cc, 1, 1) + r(Cc, 1, 2) + r(r(Cc, 1, 1), 1, 2)) / 4
    cy = (Cc + r(Cc, 1, 0) + r(Cc, 1, 2) + r(r(Cc, 1, 0), 1, 2)) / 4
    cz = (Cc + r(Cc, 1, 0) + r(Cc, 1, 1) + r(r(Cc, 1, 0), 1, 1)) / 4
    return cx, cy, cz


def _pml_coeffs(nz, npml, dx, dt, e_pos):
    """Коэффициенты CPML (kappa=1) вдоль z. e_pos=True - для узлов E, False - для узлов H (сдвиг +1/2)."""
    m = 3
    rate_max = 0.8 * (m + 1) * C / dx
    k = np.arange(nz) + (0.0 if e_pos else 0.5)
    d = np.zeros(nz)
    left = npml - k
    right = k - (nz - 1 - npml)
    d = np.clip(np.maximum(left, right) / npml, 0, 1)
    rate = rate_max * d ** m
    alpha = 5.6 * (1 - d)
    b = np.exp(-(rate + alpha) * dt)
    c = np.where(rate + alpha > 0, rate / (rate + alpha + 1e-30) * (b - 1), 0.0)
    return b.reshape(1, 1, nz), c.reshape(1, 1, nz)


def _run(eps_c, sig_c, lay, grid, f0, tau, nmax, pec_k=None, dft_f=None, stop_check=None):
    """Один прогон FDTD. eps_c, sig_c - ячеечные массивы (nx, ny, nz). pec_k - узел металлической стенки."""
    nx, ny, nz = eps_c.shape
    dx, dy, dz = grid["dx"], grid["dy"], grid["dz"]
    te10 = grid["wave"] == "te10"
    f32 = np.float32
    dt = 0.5 * min(dx, dy, dz) / C
    Sx, Sy, Sz = (f32(C * dt / d) for d in (dx, dy, dz))
    Ca, Cb = [], []
    for e, s_ in zip(_edge_avg(eps_c), _edge_avg(sig_c)):
        a = 112.94 * s_ / e                             # sigma/(eps0 eps_r), 1/нс
        Ca.append(((1 - a * dt / 2) / (1 + a * dt / 2)).astype(f32))
        Cb.append(((1 / e) / (1 + a * dt / 2)).astype(f32))
    shp = (nx, ny, nz)
    zeros = lambda: np.zeros(shp, f32)
    Ex, Ey, Ez, Hx, Hy, Hz = (zeros() for _ in range(6))
    psi_Hx, psi_Hy, psi_Ex, psi_Ey = (zeros() for _ in range(4))
    bE, cE = (v.astype(f32) for v in _pml_coeffs(nz, lay["npml"], dz, dt, True))
    bH, cH = (v.astype(f32) for v in _pml_coeffs(nz, lay["npml"], dz, dt, False))
    r = np.roll
    ks, k1, k2 = lay["k_src"], lay["k_m1"], lay["k_m2"]
    mode = np.sin(math.pi * np.arange(nx) * dx / grid["W"]).astype(f32)[:, None] if te10 else None

    def monitor(k):
        return 2 * float((Ey[:, :, k] * mode).mean()) if te10 else float(Ex[:, :, k].mean())

    t0 = 4 * tau
    m1, m2 = np.zeros(nmax), np.zeros(nmax)
    acc = None
    if dft_f:
        acc = dict(E=[np.zeros(shp, np.complex64) for _ in range(3)],
                   H=[np.zeros(shp, np.complex64) for _ in range(3)])
        w = 2 * math.pi * dft_f
    n_end, decayed, chk = nmax, False, 200
    t_src_end = int((t0 + 4 * tau) / dt)
    for n in range(nmax):
        # --- H (n+1/2)
        dEy = r(Ey, -1, 2) - Ey
        dEx = r(Ex, -1, 2) - Ex
        psi_Hx = bH * psi_Hx + cH * dEy
        psi_Hy = bH * psi_Hy + cH * dEx
        Hx -= Sy * (r(Ez, -1, 1) - Ez) - Sz * (dEy + psi_Hx)
        Hy -= Sz * (dEx + psi_Hy) - Sx * (r(Ez, -1, 0) - Ez)
        Hz -= Sx * (r(Ey, -1, 0) - Ey) - Sy * (r(Ex, -1, 1) - Ex)
        if acc is not None:
            ph = np.complex64(np.exp(-1j * w * (n + 0.5) * dt))
            for a_, v in zip(acc["H"], (Hx, Hy, Hz)):
                a_ += v * ph
        # --- E (n+1)
        dHy = Hy - r(Hy, 1, 2)
        dHx = Hx - r(Hx, 1, 2)
        psi_Ex = bE * psi_Ex + cE * dHy
        psi_Ey = bE * psi_Ey + cE * dHx
        Ex = Ca[0] * Ex + Cb[0] * (Sy * (Hz - r(Hz, 1, 1)) - Sz * (dHy + psi_Ex))
        Ey = Ca[1] * Ey + Cb[1] * (Sz * (dHx + psi_Ey) - Sx * (Hz - r(Hz, 1, 0)))
        Ez = Ca[2] * Ez + Cb[2] * (Sx * (Hy - r(Hy, 1, 0)) - Sy * (Hx - r(Hx, 1, 1)))
        tt = (n + 1) * dt
        g = f32(math.exp(-((tt - t0) / tau) ** 2) * math.cos(2 * math.pi * f0 * (tt - t0)))
        if te10:
            Ey[:, :, ks] += g * mode
            Ey[0] = 0; Ez[0] = 0; Ex[:, 0] = 0; Ez[:, 0] = 0        # металлические стенки волновода
        else:
            Ex[:, :, ks] += g
        if pec_k is not None:
            Ex[:, :, pec_k] = 0; Ey[:, :, pec_k] = 0
        m1[n], m2[n] = monitor(k1), monitor(k2)
        if acc is not None:
            ph = np.complex64(np.exp(-1j * w * tt))
            for a_, v in zip(acc["E"], (Ex, Ey, Ez)):
                a_ += v * ph
        if (n + 1) % chk == 0:
            if stop_check and stop_check():
                raise ValueError("Расчёт остановлен пользователем.")
            if n > t_src_end + 2 * nz:
                pk = max(np.abs(m1[:n]).max(), np.abs(m2[:n]).max(), 1e-30)
                if max(np.abs(m1[n - chk:n]).max(), np.abs(m2[n - chk:n]).max()) < 1e-4 * pk:
                    n_end, decayed = n + 1, True
                    break
    return dict(m1=m1[:n_end], m2=m2[:n_end], dt=dt, acc=acc, nsteps=n_end, decayed=decayed)


def _dft(x, dt, freqs_ghz):
    n = np.arange(len(x)) + 1
    ph = np.exp(-2j * math.pi * np.outer(freqs_ghz, n * dt))     # f [ГГц] * t [нс]
    return ph @ x


# ----------------------------------------------------------------------------
# Основной расчёт
# ----------------------------------------------------------------------------
def _one(grid, lay, f, eps_r, sigma, T_ns, metal, field, stop_check):
    """S11, S21 (и поля) на одной частоте f."""
    nx, ny, _ = grid["slab"].shape
    nz = lay["nz"]
    kc = math.pi / grid["W"] if grid["wave"] == "te10" else 0.0
    k0 = 2 * math.pi * f / C
    if k0 <= kc * 1.05:
        raise ValueError(f"Частота {f:g} ГГц ниже или у отсечки H10 ({C * kc / (2 * math.pi):.2f} ГГц)")
    kz = math.sqrt(k0 ** 2 - kc ** 2)
    tau = max(1.4 / f, 0.7 / (f - C * kc / (2 * math.pi)) if kc else 0)
    nmax = int(T_ns / (0.5 * min(grid["dx"], grid["dy"], grid["dz"]) / C))
    eps = np.ones((nx, ny, nz)); sg = np.zeros((nx, ny, nz))
    ref = _run(eps, sg, lay, grid, f, tau, nmax, stop_check=stop_check)
    z0, z1 = lay["z0"], lay["z1"]
    eps[:, :, z0:z1] = np.where(grid["slab"], eps_r, 1.0)
    sg[:, :, z0:z1] = np.where(grid["slab"], sigma, 0.0)
    smp = _run(eps, sg, lay, grid, f, tau, nmax, pec_k=z1 if metal else None,
               dft_f=f if field else None, stop_check=stop_check)
    dt, fr = smp["dt"], np.array([f])
    r1 = np.zeros(smp["nsteps"]); r2 = np.zeros(smp["nsteps"])
    k = min(len(ref["m1"]), smp["nsteps"])
    r1[:k], r2[:k] = ref["m1"][:k], ref["m2"][:k]
    Ei = _dft(r1, dt, fr)[0]
    d1 = (z0 - lay["k_m1"]) * grid["dz"]
    d = (z1 - z0) * grid["dz"]
    S11 = (_dft(smp["m1"], dt, fr)[0] - Ei) / Ei * np.exp(2j * kz * d1)
    S21 = 0j if metal else _dft(smp["m2"], dt, fr)[0] / _dft(r2, dt, fr)[0] * np.exp(-1j * kz * d)
    out = dict(S11=S11, S21=S21, steps=smp["nsteps"], decayed=smp["decayed"])
    if field:
        acc = smp["acc"]
        E = [x / Ei for x in acc["E"]]                        # В/м на 1 В/м падающей волны
        H = [x / Ei / ETA0 for x in acc["H"]]                 # А/м
        sc = np.zeros((nx, ny, nz)); sc[:, :, z0:z1] = sg[:, :, z0:z1]
        out["fields"] = _derive_fields(E, H, sc, sc, lay, grid, f)
    return out


def adaptive_frequencies(solve, f0, f1, tol=0.02, max_points=15):
    """Автовыбор частот. solve(f) -> (S11, S21). Начало: края и центр; затем делится интервал с наибольшей
    ошибкой предсказания |S11|, |S21| по уже посчитанным точкам, пока ошибка не станет меньше tol или не
    кончатся точки. Возвращает (частоты, {f: (S11, S21)}, оставшаяся ошибка, сошлось ли).
    Узкий резонанс между точками может быть пропущен."""
    max_points = max(3, int(max_points))
    done = {float(f): solve(float(f)) for f in (f0, 0.5 * (f0 + f1), f1)}
    fs = sorted(done)
    todo = [(math.inf, b - a, a, b) for a, b in zip(fs[:-1], fs[1:])]      # (ошибка, ширина, a, b)
    min_width = (f1 - f0) / 200
    while todo and len(done) < max_points:
        todo.sort()
        err, width, a, b = todo[-1]
        if err < tol:
            break
        todo.pop()
        m = 0.5 * (a + b)
        known = np.array(sorted(done))
        pred = [float(PchipInterpolator(known, [abs(done[x][i]) for x in known])(m)) for i in (0, 1)]
        done[m] = solve(m)
        new = max(abs(abs(done[m][i]) - pred[i]) for i in (0, 1))
        if width / 2 > min_width:
            todo += [(new, width / 2, a, m), (new, width / 2, m, b)]
    left = max((t[0] for t in todo), default=0.0)
    return np.array(sorted(done)), done, left, left < tol


def simulate_stack(plan, table, freqs, n_c=8, wave="plane", W=None, H=None, fit="stretch", metal=False,
                   T_ns=8.0, field_f=None, progress=None, stop_check=None, auto=None):
    """FDTD стека слоёв plan с материалом из таблицы (f, ε′, ε″).
    Возвращает dict: f, S11, S21, d, A, occ, dx, dy, dz, nx, ny, nz, steps, not_decayed, fields."""
    freqs = np.asarray(freqs, float)
    eps_re, sigma = material_at(table, freqs)                       # проверка диапазона до расчёта
    _ = material_at(table, field_f) if field_f else None
    grid = build_grid(plan, n_c, wave, W, H, fit)
    lay = layout(grid)
    nx, ny, _ = grid["slab"].shape
    total = (max(3, int(auto["max_points"])) if auto else len(freqs)) + (1 if field_f else 0)
    cache = {}

    def run(f, want=False):
        if progress:
            progress(len(cache), total, (nx, ny, lay["nz"]))
        e, s = material_at(table, f)
        cache[(f, want)] = _one(grid, lay, f, float(e[0]), float(s[0]), T_ns, metal, want, stop_check)
        return cache[(f, want)]

    info = None
    if auto:
        def solve(f):
            r = run(f)
            return r["S11"], r["S21"]
        freqs, _, left, ok = adaptive_frequencies(solve, float(freqs.min()), float(freqs.max()),
                                                  auto["tol"], auto["max_points"])
        eps_re, sigma = material_at(table, freqs)
        info = dict(tol=auto["tol"], error=float(left), converged=bool(ok), points=len(freqs))
        main = [cache[(float(f), False)] for f in freqs]
    else:
        main = [run(float(f)) for f in freqs]
    res = list(main)
    tested = [float(f) for f in freqs]
    if field_f:
        res.append(run(float(field_f), True))
        tested.append(float(field_f))
    S11 = np.array([r["S11"] for r in main]); S21 = np.array([r["S21"] for r in main])
    out = dict(f=freqs, S11=S11, S21=S21, A=1 - np.abs(S11) ** 2 - np.abs(S21) ** 2,
               d=(lay["z1"] - lay["z0"]) * grid["dz"], occ=grid["slab"], dx=grid["dx"], dy=grid["dy"],
               dz=grid["dz"], nx=nx, ny=ny, nz=lay["nz"], wave=wave, W=grid["W"], metal=metal,
               steps=max(r["steps"] for r in res), eps_f=eps_re, sigma_f=sigma,
               not_decayed=[f for f, r in zip(tested, res) if not r["decayed"]], auto=info)
    if field_f:
        out["fields"] = res[-1]["fields"]
    return out


def _derive_fields(E, H, sig_dc, sig_tot, lay, grid, f_ghz):
    """Поля в центрах ячеек: J = sigma_dc E, потери 0.5 sigma_tot |E|^2, сила Лоренца 0.5 Re(J x B*), B = mu0 H.
    sig_dc, sig_tot - ячеечные массивы (См/м)."""
    r = np.roll
    Ex, Ey, Ez = E
    Hx, Hy, Hz = H
    Ec = [(Ex + r(Ex, -1, 1) + r(Ex, -1, 2) + r(r(Ex, -1, 1), -1, 2)) / 4,
          (Ey + r(Ey, -1, 0) + r(Ey, -1, 2) + r(r(Ey, -1, 0), -1, 2)) / 4,
          (Ez + r(Ez, -1, 0) + r(Ez, -1, 1) + r(r(Ez, -1, 0), -1, 1)) / 4]
    Hc = [(Hx + r(Hx, -1, 0)) / 2, (Hy + r(Hy, -1, 1)) / 2, (Hz + r(Hz, -1, 2)) / 2]
    Jc = [sig_dc * c for c in Ec]
    B = [MU0 * c for c in Hc]
    z0, z1 = lay["z0"], lay["z1"]
    sl = (slice(None), slice(None), slice(z0, z1))
    Emag = np.sqrt(sum(np.abs(c) ** 2 for c in Ec))
    Jmag = np.sqrt(sum(np.abs(c) ** 2 for c in Jc))
    Hmag = np.sqrt(sum(np.abs(c) ** 2 for c in Hc))
    loss = 0.5 * sig_tot * Emag ** 2                                      # Вт/м^3 на (В/м)^2
    cross = [Jc[1] * np.conj(B[2]) - Jc[2] * np.conj(B[1]),
             Jc[2] * np.conj(B[0]) - Jc[0] * np.conj(B[2]),
             Jc[0] * np.conj(B[1]) - Jc[1] * np.conj(B[0])]
    force = [0.5 * c.real for c in cross]                                 # Н/м^3 на (В/м)^2
    fmag = np.sqrt(sum(c ** 2 for c in force))
    vol = grid["dx"] * grid["dy"] * grid["dz"] * 1e-9
    return dict(Emag=Emag[sl], Jmag=Jmag[sl], Hmag=Hmag[sl], loss=loss[sl], fmag=fmag[sl],
                Jre=[c.real[sl] for c in Jc], force=[c[sl] for c in force],
                P_total=float(loss[sl].sum() * vol), F_total=[float(c[sl].sum() * vol) for c in force],
                f=f_ghz, dx=grid["dx"], dy=grid["dy"], dz=grid["dz"])


# ----------------------------------------------------------------------------
# Извлечение эффективных параметров (Николсон - Росс - Вейр)
# ----------------------------------------------------------------------------
def retrieve(f_ghz, S11, S21, d_mm, kc=0.0):
    """Эффективные eps, mu слоя толщиной d (S-параметры в плоскостях граней, exp(+jwt)).
    kc = pi/W (1/мм) для волны H10, 0 для плоской волны. Возвращает dict(n, z, eps, mu, branch_warn)."""
    f = np.asarray(f_ghz, float)
    k0 = 2 * np.pi * f / C
    kz0 = np.sqrt(k0 ** 2 - kc ** 2)
    V1 = S21 + S11
    V2 = S21 - S11
    X = (1 - V1 * V2) / (V1 - V2)
    G = X + np.sqrt(X * X - 1 + 0j)
    G = np.where(np.abs(G) > 1, X - np.sqrt(X * X - 1 + 0j), G)
    T = (V1 - G) / (1 - V1 * G)
    lnT = np.log(T + 0j)
    phi = lnT.imag
    m = np.where(phi > 0, 1, 0)
    kz = 1j * lnT.real / d_mm + (-phi + 2 * np.pi * m) / d_mm
    z = (1 + G) / (1 - G)
    mu = z * kz / kz0
    eps = (kz ** 2 + kc ** 2) / (k0 ** 2 * mu)
    warn = (np.abs(kz.real) * d_mm) > 2.5
    return dict(n=kz / k0, z=z, eps=eps, mu=mu, branch_warn=warn)


def fit_eps(f_ghz, S11, S21, d_mm, eps0, kc=0.0):
    """Эквивалентная ε однородного немагнитного (μ = 1) слоя толщиной d, дающего то же S21.
    eps0 - начальное приближение (задаёт ветвь фазы). Возвращает dict(eps, S11_model, err, ok):
    err = |S11 модели - S11|: насколько один слой заменяет структуру."""
    f = np.asarray(f_ghz, float)
    eps, S11_m, ok = np.zeros(len(f), complex), np.zeros(len(f), complex), np.zeros(len(f), bool)
    for i, fq in enumerate(f):
        k0 = 2 * math.pi * fq / C
        kz0 = math.sqrt(k0 ** 2 - kc ** 2)

        def slab(e):
            kz = np.sqrt(e * k0 ** 2 - kc ** 2 + 0j)
            G, P = (kz0 - kz) / (kz0 + kz), np.exp(-1j * kz * d_mm)
            den = 1 - (G * P) ** 2
            return G * (1 - P ** 2) / den, (1 - G ** 2) * P / den

        e = complex(eps0)
        for _ in range(60):
            r = slab(e)[1] - S21[i]
            if abs(r) < 1e-9:
                ok[i] = True
                break
            slope = (slab(e + 1e-6)[1] - S21[i] - r) / 1e-6
            if not np.isfinite(slope) or slope == 0:
                break
            step = -r / slope
            e += step * min(1.0, 0.5 / max(abs(step), 1e-30))      # короткий шаг, чтобы не сменить ветвь
        eps[i], S11_m[i] = e, slab(e)[0]
    return dict(eps=eps, S11_model=S11_m, err=np.abs(S11_m - S11), ok=ok)


def analytic_slab(f_ghz, eps_r, d_mm):
    """Точное решение для однородного слоя без потерь/с потерями (eps комплексная), exp(+jwt)."""
    k0 = 2 * np.pi * np.asarray(f_ghz) / C
    n = np.sqrt(eps_r + 0j)
    G0 = (1 - n) / (1 + n)
    ph = np.exp(-2j * k0 * n * d_mm)
    S11 = G0 * (1 - ph) / (1 - G0 ** 2 * ph)
    S21 = (1 - G0 ** 2) * np.exp(-1j * k0 * n * d_mm) / (1 - G0 ** 2 * ph)
    return S11, S21
