#!/usr/bin/env python3
"""EP11 "Fall Through a Hole in the Earth: Is It Really 42 Minutes?": falling through tunnels in a uniform and a PREM Earth.

usage: python run.py [stage ...] [--force]
  prem      the PREM model: density, enclosed mass, gravity, pressure profiles; mass vs GM; core share  -> results/stages/prem.json
  validate  V1 PREM polynomials vs Shearer's table, V2 uniform Earth vs the exact cosine solution, V3 independent integrator
            (scipy DOP853, exact g(r)) vs our RK4 (tabulated g), V4 step halving, V5 energy, V6 constant gravity vs the formula,
            V7 centre pressure vs the table, V8 Coriolis drift vs (1/3) Omega g t^3 for small t       -> results/stages/validate.json
  diameter  E1: surface to antipode through the centre (uniform, PREM, constant g): times, speeds; film tracks -> diameter.json
  implode   E2: dropped from rest at any depth (600 fallers on a sunflower disc + a 200-point sweep): time to the centre
                                                                                                        -> implode.json
  rotation  E3: the spinning Earth (3D, inertial frame): sideways drift from the tunnel axis, time and depth of wall contact
            for tunnel widths 1 m ... 10 km and latitudes 0 ... 89 deg; where you would come up without walls; frictionless
            walls (1D rotating frame)                                                                    -> rotation.json
  air       E4: air in the tunnel (quadratic drag, terminal speed 55 m/s at sea-level density, density factor f = 1e-10 ... 1):
            time to the centre, how far up the far side you get                                         -> air.json
  chords    E5: straight chord tunnels (central angle 1 ... 180 deg; London-Paris, New York-Los Angeles; a 240-chord fan)
                                                                                                        -> chords.json
  passes    E6: the trip back and forth: vacuum vs thin air (f = 1e-3 ... 1e-7), turning points per pass, where you end up
                                                                                                        -> passes.json
  results   RESULTS.json, RESULTS.md, run_meta.json
  all       everything above, in order (finished stages are skipped; --force recomputes)
Integrator: classical RK4, fixed step, float64, vectorised over fallers; g(r) tabulated every 100 m from the exact PREM
polynomials (validated against the exact g with an adaptive DOP853 run). Film tracks: positions every 1 s (km, float32).
Set GIT_COMMIT=<sha> outside a git checkout."""
import json, math, os, sys, time, platform, hashlib, subprocess, pathlib
import numpy as np
import earth as E

HERE = pathlib.Path(__file__).resolve().parent
RES = pathlib.Path(os.environ.get("E11_RESULTS", HERE / "results"))
ST, FILM = RES / "stages", RES / "film"
for d in (ST, FILM):
    d.mkdir(parents=True, exist_ok=True)
FORCE = "--force" in sys.argv
A, OM = E.A, E.OMEGA
V_TERM = 55.0
K_AIR = E.G_SURF / V_TERM ** 2
DT = 0.05
DT_LONG = 0.5
WIDTHS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
ROUTES = {"LON-PAR": ((51.5074, -0.1278), (48.8566, 2.3522)), "NYC-LA": ((40.7128, -74.0060), (34.0522, -118.2437))}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def dump(path, obj):
    path = pathlib.Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float)); os.replace(tmp, path)


def load(name):
    return json.loads((ST / f"{name}.json").read_text())


def done(name):
    return (ST / f"{name}.json").exists() and not FORCE


def film_write(name, arr):
    """float32 little-endian, C order; returns the record stored in the stage json"""
    a = np.ascontiguousarray(arr, dtype="<f4"); p = FILM / f"{name}.f32"; a.tofile(p)
    return dict(file=f"film/{name}.f32", shape=list(a.shape), sha256=hashlib.sha256(a.tobytes()).hexdigest())


# ------------------------------------------------------------------ gravity tables (100 m) and potentials
RT = np.linspace(0.0, A, 63711)
GT = {k: f(RT) for k, f in E.MODELS.items()}


def gtab(model):
    tab = GT[model]
    def g(r):
        r = np.abs(r); return np.where(r <= A, np.interp(r, RT, tab), E.GM / np.maximum(r, 1.0) ** 2)
    return g


def potential(model):
    """Phi(r) with Phi(A) = -GM/A, from the gravity table (for the energy check)"""
    tab = GT[model]; cum = np.concatenate([[0.0], np.cumsum(0.5 * (tab[1:] + tab[:-1]) * np.diff(RT))])
    phiA = -E.GM / A
    return lambda r: phiA - (cum[-1] - np.interp(np.abs(r), RT, cum))


def rk4(f, y, t1, dt, every=None, cb=None):
    """y: array (2, N) or (6, N); f(y) -> dy. Returns samples [y at multiples of every*dt] (if every) and calls cb(t, y_old, y_new)"""
    n = int(round(t1 / dt)); out = [y.copy()] if every else None; t = 0.0
    for i in range(n):
        k1 = f(y); k2 = f(y + 0.5 * dt * k1); k3 = f(y + 0.5 * dt * k2); k4 = f(y + dt * k3)
        yn = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if cb is not None and cb(t, y, yn) is False:
            y = yn; break
        y = yn; t += dt
        if every and (i + 1) % every == 0:
            out.append(y.copy())
    return (np.array(out) if every else None), y


def radial_rhs(model, f_air=None):
    """1D motion along a diameter: x signed (m), v; optional quadratic drag with density factor array f_air"""
    g = gtab(model)
    def f(y):
        x, v = y; a = -g(x) * np.sign(x)
        if f_air is not None:
            a = a - K_AIR * f_air * np.abs(v) * v
        return np.array([v, a])
    return f


class Events:
    """first centre crossing, first far turning point (v from <0 to >=0 after crossing), per faller"""
    def __init__(self, n):
        self.tc = np.full(n, np.nan); self.tf = np.full(n, np.nan); self.xf = np.full(n, np.nan); self.vmax = np.zeros(n)
    def __call__(self, t, y0, y1, dt):
        x0, v0 = y0; x1, v1 = y1; self.vmax = np.maximum(self.vmax, np.abs(v1))
        c = np.isnan(self.tc) & (x0 > 0) & (x1 <= 0)
        if c.any():   # cubic Hermite root of x on [t, t+dt]
            for i in np.where(c)[0]:
                self.tc[i] = t + hermite_root(x0[i], v0[i], x1[i], v1[i], dt)
        c = ~np.isnan(self.tc) & np.isnan(self.tf) & (v0 < 0) & (v1 >= 0)
        if c.any():
            s = v0[c] / (v0[c] - v1[c]); self.tf[c] = t + s * dt; self.xf[c] = x0[c] + (x1[c] - x0[c]) * s
        return True


def hermite_root(x0, v0, x1, v1, dt):
    """time s in [0, dt] where the cubic Hermite interpolant of x crosses 0 (bisection)"""
    def h(s):
        u = s / dt; h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u; h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
        return h00 * x0 + h10 * dt * v0 + h01 * x1 + h11 * dt * v1
    lo, hi = 0.0, dt
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if (h(lo) > 0) == (h(m) > 0): lo = m
        else: hi = m
    return 0.5 * (lo + hi)


def drop(model, x0, t1, dt=DT, f_air=None, every=None):
    x0 = np.atleast_1d(np.asarray(x0, float)); y = np.array([x0, np.zeros_like(x0)])
    ev = Events(len(x0)); fs = radial_rhs(model, f_air)
    samples, y = rk4(fs, y, t1, dt, every=every, cb=lambda t, a, b: ev(t, a, b, dt))
    return ev, samples, y


def mmss(s):
    s = int(round(s)); return f"{s // 60}:{s % 60:02d}"


# ------------------------------------------------------------------ stages
def st_prem():
    r = np.linspace(0.0, A, 6372); rho, g, m = E.rho(r), E.g_prem(r), E.mass(r)
    rr, P = E.pressure_profile(); i = int(np.argmax(g))
    out = dict(model="PREM (Dziewonski & Anderson 1981), isotropic density polynomials, A = 6371 km",
               M=E.M_PREM, GM=E.GM, GM_iers=E.GM_IERS, GM_rel_diff=E.GM / E.GM_IERS - 1, g_surf=E.G_SURF,
               g_max=float(g[i]), g_max_r_km=float(r[i] / 1e3), core_mass_frac=float(E.mass(3480e3) / E.M_PREM),
               core_vol_frac=(3480.0 / 6371.0) ** 3, inner_core_mass_frac=float(E.mass(1221.5e3) / E.M_PREM),
               P_centre_GPa=float(P[0] / 1e9), rho_centre=float(E.rho(np.array([0.0]))[0]), rho_mean=E.M_PREM / (4 / 3 * np.pi * A ** 3),
               shells=[dict(r0_km=s[0], r1_km=s[1], name=s[2]) for s in E.SHELLS],
               prof=dict(r_km=(r[::6] / 1e3).round(3).tolist(), rho=(rho[::6] / 1000).round(4).tolist(), g=g[::6].round(4).tolist(),
                         g_uniform=E.g_uniform(r[::6]).round(4).tolist(), M_frac=(m[::6] / E.M_PREM).round(5).tolist()))
    # depth where PREM gravity first exceeds the surface value again, and the radius where it falls back below it
    above = r[(g >= E.G_SURF) & (r < A - 1e3)]
    out["g_above_surface_r_km"] = [float(above.min() / 1e3), float(above.max() / 1e3)] if len(above) else None
    dump(ST / "prem.json", out); log("prem: M", E.M_PREM, "g_max", out["g_max"], "at", out["g_max_r_km"], "km; P_c", out["P_centre_GPa"])


def st_diameter():
    out = {}
    for model in ("uniform", "prem", "const"):
        ev, samp, _ = drop(model, [A], 2 * 2700.0, every=int(round(1.0 / DT)))
        t_one = float(ev.tf[0]); x = samp[:, 0, 0]; v = samp[:, 1, 0]
        phi = potential(model); e = 0.5 * v ** 2 + phi(x); e_err = float(np.max(np.abs(e - e[0])) / abs(e[0]))
        n_keep = int(math.ceil(2 * t_one)) + 2
        out[model] = dict(t_centre=float(ev.tc[0]), t_one=t_one, t_one_mmss=mmss(t_one), x_far=float(ev.xf[0]), v_max=float(ev.vmax[0]),
                          energy_rel_err=e_err, period=2 * t_one, track=film_write(f"diam_{model}", np.array([x[:n_keep], v[:n_keep]]).T / 1e3))
        log("diameter", model, mmss(t_one), f"{t_one:.2f} s", "v_max", round(float(ev.vmax[0]), 1), "far", float(ev.xf[0]))
    # half-time split: how far the PREM faller is ahead when the uniform one reaches the centre etc. (film captions)
    dump(ST / "diameter.json", out)


def st_implode():
    N = 600; i = np.arange(N); r0 = A * np.sqrt((i + 0.5) / N); ang = (i * 137.50776405003785) % 360.0
    out = dict(N=N, r0_km=(r0 / 1e3).round(4).tolist(), ang_deg=ang.round(5).tolist())
    sw = np.linspace(A / 200, A, 200)
    for model in ("uniform", "prem"):
        ev, samp, _ = drop(model, r0, 2700.0, every=int(round(1.0 / DT)))
        out[model] = dict(t_centre=ev.tc.round(4).tolist(), track=film_write(f"implode_{model}", samp[:, 0, :] / 1e3))
        evs, _, _ = drop(model, sw, 1600.0)
        out[model]["sweep"] = dict(r0_km=(sw / 1e3).round(3).tolist(), t_centre=evs.tc.round(4).tolist())
        log("implode", model, "t_centre min/max", np.nanmin(ev.tc), np.nanmax(ev.tc))
    tc = np.array(out["prem"]["sweep"]["t_centre"]); out["prem_spread"] = dict(t_min=float(np.nanmin(tc)), t_max=float(np.nanmax(tc)),
                                                                           r0_at_min_km=float(sw[np.nanargmin(tc)] / 1e3))
    tu = np.array(out["uniform"]["sweep"]["t_centre"]); out["uniform_spread"] = dict(t_min=float(tu.min()), t_max=float(tu.max()))
    dump(ST / "implode.json", out)


def rot_rhs(model):
    g = gtab(model)
    def f(y):
        p, v = y[:3], y[3:]; r = np.sqrt((p ** 2).sum(0)); a = -g(r) * p / np.maximum(r, 1e-9)
        return np.concatenate([v, a])
    return f


def rot_run(model, lats_deg, t1, dt=DT, keep_track=False):
    """3D inertial-frame fall from rest relative to the ground at latitude lat (longitude 0) into a tunnel through the centre"""
    la = np.radians(np.asarray(lats_deg, float)); n = len(la)
    p0 = np.array([A * np.cos(la), np.zeros(n), A * np.sin(la)]); v0 = np.array([np.zeros(n), OM * A * np.cos(la), np.zeros(n)])
    e = p0 / A; y = np.concatenate([p0, v0])
    hit = {w: np.full(n, np.nan) for w in WIDTHS}; hit_depth = {w: np.full(n, np.nan) for w in WIDTHS}
    dmax = np.zeros(n); t_dmax = np.zeros(n); trk = []; east0 = None
    state = dict(t_exit=np.full(n, np.nan), p_exit=np.zeros((3, n)))
    def rot_frame(t, p):
        c, s = math.cos(-OM * t), math.sin(-OM * t)
        return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])
    def cb(t, y0, y1):
        tn = t + dt; q = rot_frame(tn, y1[:3]); along = (q * e).sum(0); perp = q - along * e; d = np.sqrt((perp ** 2).sum(0))
        for w in WIDTHS:
            m = np.isnan(hit[w]) & (d > w / 2)
            if m.any():
                qo = rot_frame(t, y0[:3]); ao = (qo * e).sum(0); do = np.sqrt(((qo - ao * e) ** 2).sum(0))
                s = (w / 2 - do[m]) / (d[m] - do[m]); hit[w][m] = t + s * dt; hit_depth[w][m] = A - (ao[m] + (along[m] - ao[m]) * s)
        bigger = d > dmax; dmax[bigger] = d[bigger]; t_dmax[bigger] = tn
        rd0 = (y0[:3] * y0[3:]).sum(0); rd1 = (y1[:3] * y1[3:]).sum(0)
        m = np.isnan(state["t_exit"]) & (tn > 600) & (rd0 > 0) & (rd1 <= 0)
        if m.any():
            state["t_exit"][m] = tn; state["p_exit"][:, m] = q[:, m]; state.setdefault("r_exit", np.zeros(n))[m] = np.sqrt((y1[:3, m] ** 2).sum(0))
        if keep_track and abs(tn - round(tn)) < dt / 2:
            trk.append(q.copy())
        return True
    rk4(rot_rhs(model), y, t1, dt, cb=cb)
    # exit point vs the far end of the tunnel (-e), measured along the surface; + = east
    pe = state["p_exit"]; pen = pe / np.maximum(np.sqrt((pe ** 2).sum(0)), 1.0)
    cosang = np.clip(-(pen * e).sum(0), -1, 1); off_km = A * np.arccos(cosang) / 1e3
    zf = np.array([np.zeros(n), np.zeros(n), np.ones(n)]); far = -e
    east = np.cross(zf.T, far.T).T; east = east / np.maximum(np.sqrt((east ** 2).sum(0)), 1e-12); sgn = np.sign((pen * east).sum(0))
    return dict(hit=hit, hit_depth=hit_depth, dmax=dmax, t_dmax=t_dmax, t_exit=state["t_exit"], exit_off_km=off_km, exit_sign=sgn, r_exit=state.get("r_exit"),
                track=np.array(trk) if keep_track else None)


def frictionless(model, lat_deg, t1=2700.0, dt=DT):
    """1D in the rotating frame along a diameter at latitude lat: centrifugal term along the tunnel; side force needed (Coriolis)"""
    g = gtab(model); c2 = math.cos(math.radians(lat_deg)) ** 2
    f = lambda y: np.array([y[1], -g(y[0]) * np.sign(y[0]) + OM ** 2 * c2 * y[0]])
    ev = Events(1); y = np.array([[A], [0.0]])
    rk4(f, y, t1, dt, cb=lambda t, a, b: ev(t, a, b, dt))
    return float(ev.tf[0]), float(ev.vmax[0]), float(2 * OM * math.cos(math.radians(lat_deg)) * ev.vmax[0] / E.G_SURF)


def st_rotation():
    out = dict(widths_m=WIDTHS, omega=OM)
    for model in ("prem", "uniform"):
        r = rot_run(model, [0.0], 2700.0, keep_track=True)
        tr = np.vstack([[[A, 0.0, 0.0]], r["track"][:, :, 0]])   # film row i = state at t = i s (the callback records after each step)
        out[model] = dict(equator=dict(hit_t={str(w): float(r["hit"][w][0]) for w in WIDTHS}, hit_depth_m={str(w): float(r["hit_depth"][w][0]) for w in WIDTHS},
                                       dmax_km=float(r["dmax"][0] / 1e3), t_dmax=float(r["t_dmax"][0]), t_exit=float(r["t_exit"][0]),
                                       exit_off_km=float(r["exit_off_km"][0]), exit_east=bool(r["exit_sign"][0] > 0),
                                       r_exit_km=float(r["r_exit"][0] / 1e3) if r.get("r_exit") is not None else None),
                          track=film_write(f"rot_{model}_eq", tr[:, :2] / 1e3))
        log("rotation", model, {w: round(float(r["hit"][w][0]), 2) for w in WIDTHS}, "dmax km", round(float(r["dmax"][0] / 1e3), 1),
            "exit off km", round(float(r["exit_off_km"][0]), 1))
    lats = np.arange(0.0, 90.0, 1.0)
    r = rot_run("prem", lats, 2700.0)
    out["lat"] = dict(lat=lats.tolist(), hit_t={str(w): r["hit"][w].round(4).tolist() for w in WIDTHS},
                      hit_depth_m={str(w): r["hit_depth"][w].round(2).tolist() for w in WIDTHS}, dmax_km=(r["dmax"] / 1e3).round(3).tolist())
    rp = rot_run("prem", [90.0], 2700.0); out["pole"] = dict(dmax_m=float(rp["dmax"][0]))
    out["frictionless"] = {}
    for model in ("uniform", "prem"):
        t_eq, vmax, side_g = frictionless(model, 0.0); t_nr, _, _ = frictionless(model, 90.0)
        out["frictionless"][model] = dict(t_equator=t_eq, t_no_rotation=t_nr, dt_s=t_eq - t_nr, v_max=vmax, side_g_max=side_g)
    log("rotation frictionless", out["frictionless"])
    dump(ST / "rotation.json", out)


def st_air():
    fs = np.logspace(-10, 0, 201)
    ev, samp, y = drop("prem", np.full(len(fs), A), 3 * 3600.0, dt=DT_LONG, f_air=fs, every=int(round(2.0 / DT_LONG)))
    short_km = (A + ev.xf) / 1e3          # how far below the far surface the first far turning point is (km)
    out = dict(f=fs.tolist(), v_term=V_TERM, k=K_AIR, rho0=1.225, t_centre=ev.tc.tolist(), x_far_km=(ev.xf / 1e3).tolist(),
               short_of_surface_km=short_km.tolist(), film=film_write("air_fan", samp[:, 0, :] / 1e3), film_dt=2.0)
    # sea-level air (f = 1): long run to the centre
    def sea(t1):
        e1 = Events(1); thr = {}; xs = [A]   # track row i = t = 60 i s
        def cb(t, a, b):
            for lim in (1000e3, 100e3, 10e3, 1e3):
                if lim not in thr and abs(b[0, 0]) < lim: thr[lim] = t + DT_LONG
            tn = t + DT_LONG
            if abs(tn / 60.0 - round(tn / 60.0)) < DT_LONG / 120: xs.append(float(b[0, 0]))
            return e1(t, a, b, DT_LONG)
        _, yy = rk4(radial_rhs("prem", np.array([1.0])), np.array([[A], [0.0]]), t1, DT_LONG, cb=cb)
        return e1, thr, xs, yy
    e1, thr, xs, yy = sea(7 * 86400.0)
    out["sea"] = dict(t_within_km={str(int(k / 1e3)): v for k, v in thr.items()}, t_centre=float(e1.tc[0]), x_far_m=float(e1.xf[0]) if not np.isnan(e1.xf[0]) else None,
                      v_max=float(e1.vmax[0]), x_end_m=float(yy[0, 0]), track_min=xs[::1])
    # terminal speed profile along the way (sea-level air): v_t(r) = sqrt(g(r)/k)
    rr = np.linspace(0, A, 300); out["vt_profile"] = dict(r_km=(rr / 1e3).tolist(), vt=np.sqrt(E.g_prem(rr) / K_AIR).tolist())
    # the faintest air that still lets you come out within 1 km / 10 km / 100 km of the far surface on the first pass
    out["f_for_short_km"] = {}
    for lim in (1.0, 10.0, 100.0):
        ok = fs[short_km <= lim]; out["f_for_short_km"][str(int(lim))] = float(ok.max()) if len(ok) else None
    log("air: sea", out["sea"]["t_within_km"], "f_for_short", out["f_for_short_km"])
    dump(ST / "air.json", out)


def chord_rhs(model, d):
    g = gtab(model)
    def f(y):
        u, v = y; r = np.sqrt(d ** 2 + u ** 2); return np.array([v, -g(r) * u / np.maximum(r, 1e-9)])
    return f


def chord_run(model, theta, t1=2700.0, every=None):
    th = np.asarray(theta, float); d = A * np.cos(th / 2); L = A * np.sin(th / 2)
    y = np.array([L, np.zeros_like(L)]); ev = Events(len(th))
    samp, _ = rk4(chord_rhs(model, d), y, t1, DT, every=every, cb=lambda t, a, b: ev(t, a, b, DT))
    return ev, samp, L


def sph(lat, lon):
    a, b = math.radians(lat), math.radians(lon); return np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)])


def st_chords():
    th = np.radians(np.arange(1.0, 180.0001, 1.0)); out = dict(theta_deg=np.degrees(th).round(3).tolist(), arc_km=(A * th / 1e3).round(2).tolist())
    for model in ("uniform", "prem", "const"):
        ev, _, _ = chord_run(model, th); out[model] = dict(t_one=ev.tf.round(4).tolist(), v_max=ev.vmax.round(3).tolist())
    out["routes"] = {}
    for k, (p, q) in ROUTES.items():
        t = math.acos(float(np.clip(sph(*p) @ sph(*q), -1, 1)))
        rec = dict(theta_deg=math.degrees(t), arc_km=A * t / 1e3, chord_km=2 * A * math.sin(t / 2) / 1e3, depth_km=A * (1 - math.cos(t / 2)) / 1e3)
        for model in ("uniform", "prem"):
            ev, _, _ = chord_run(model, [t]); rec[model] = dict(t_one=float(ev.tf[0]), v_max=float(ev.vmax[0]))
        out["routes"][k] = rec
    # film fan: 240 chords from one point (theta 1.5 ... 180 deg)
    thf = np.radians(np.linspace(1.5, 180.0, 240)); out["fan_theta_deg"] = np.degrees(thf).round(4).tolist()
    for model in ("uniform", "prem"):
        ev, samp, L = chord_run(model, thf, every=int(round(1.0 / DT)))
        out[model]["fan_t_one"] = ev.tf.round(4).tolist(); out[model]["fan"] = film_write(f"chords_{model}", samp[:, 0, :] / 1e3)
    log("chords: routes", {k: (round(v["uniform"]["t_one"], 1), round(v["prem"]["t_one"], 1)) for k, v in out["routes"].items()})
    dump(ST / "chords.json", out)


def st_passes():
    fs = np.array([0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]); T1 = 30 * 86400.0
    turns = [[] for _ in fs]; tturn = [[] for _ in fs]; trk = [np.full(len(fs), A)]
    f = radial_rhs("prem", fs)
    def cb(t, a, b):
        x0, v0 = a; x1, v1 = b; c = np.sign(v0) != np.sign(v1)
        for i in np.where(c & (v0 != 0))[0]:
            s = v0[i] / (v0[i] - v1[i]); turns[i].append(float(x0[i] + (x1[i] - x0[i]) * s)); tturn[i].append(float(t + s * DT_LONG))
        tn = t + DT_LONG   # b is the state at the end of the step: film row i = t = 30 i s
        if abs(tn / 30.0 - round(tn / 30.0)) < DT_LONG / 60: trk.append(b[0].copy())
        return True
    _, y = rk4(f, np.array([np.full(len(fs), A), np.zeros(len(fs))]), T1, DT_LONG, cb=cb)
    out = dict(f=fs.tolist(), T=T1, film=film_write("passes", np.array(trk) / 1e3), film_dt=30.0, runs=[])
    for i, fv in enumerate(fs):
        am = np.abs(np.array(turns[i])) / 1e3; tt = np.array(tturn[i])
        rec = dict(f=float(fv), n_turns=len(am), amp_km=am[:400].round(3).tolist(), t_turn=tt[:400].round(2).tolist(), amp_end_km=float(am[-1]) if len(am) else None)
        for lim in (1000.0, 100.0, 10.0, 1.0):
            k = np.where(am < lim)[0]; rec[f"pass_below_{int(lim)}km"] = int(k[0]) + 1 if len(k) else None
            rec[f"t_below_{int(lim)}km"] = float(tt[k[0]]) if len(k) else None
        for day in (1, 7, 30):
            k = np.where(tt <= day * 86400)[0]; rec[f"amp_day{day}_km"] = float(am[k[-1]]) if len(k) else None; rec[f"passes_day{day}"] = int(len(k))
        out["runs"].append(rec)
        log("passes f", fv, "turns", len(am), "amp day1/7/30", rec["amp_day1_km"], rec["amp_day7_km"], rec["amp_day30_km"])
    dump(ST / "passes.json", out)


def st_validate():
    from scipy.integrate import solve_ivp
    out = {}
    # V1 PREM polynomials vs Shearer's table (0.01 g/cc rounding)
    rows = [l.strip().split(",") for l in (HERE / "data/prem_shearer_table.csv").read_text().splitlines() if l and not l.startswith(("#", "radius"))]
    errs = []
    for r, d, side in rows:
        rm = float(r) * 1e3; eps = 1.0 if side == "above" else -1.0 if side == "below" else 0.0
        rr = min(max(rm + eps, 0.0), A); errs.append(abs(float(E.rho(np.array([rr]))[0]) / 1000 - float(d)))
    out["V1_table"] = dict(rows=len(rows), max_abs_err_gcc=float(max(errs)), pass_=bool(max(errs) <= 0.0051))
    # V2 uniform Earth vs exact x = A cos(w t)
    w = math.sqrt(E.GM / A ** 3); ev, samp, _ = drop("uniform", [A], 2600.0, every=20)
    t = np.arange(samp.shape[0]) * 1.0; err = np.max(np.abs(samp[:, 0, 0] - A * np.cos(w * t)))
    out["V2_uniform_exact"] = dict(t_one_exact=math.pi / w, t_one_sim=float(ev.tf[0]), dt_err_s=float(ev.tf[0] - math.pi / w), max_pos_err_m=float(err),
                                   pass_=bool(abs(ev.tf[0] - math.pi / w) < 0.01 and err < 1.0))
    # V3 independent: DOP853 with the exact polynomial g(r) (no table) for PREM; half-way time and far turning point
    def rhs(t, y): return [y[1], -float(E.g_prem(np.array([abs(y[0])]))[0]) * math.copysign(1.0, y[0])]
    tc = lambda t, y: y[0]; tc.terminal = False; tc.direction = -1
    tf_ = lambda t, y: y[1]; tf_.terminal = True; tf_.direction = 1
    s = solve_ivp(rhs, (0, 2600), [A, 0.0], method="DOP853", rtol=1e-12, atol=1e-6, events=[tc, tf_])
    evp, _, _ = drop("prem", [A], 2600.0)
    out["V3_dop853"] = dict(t_centre_dop=float(s.t_events[0][0]), t_one_dop=float(s.t_events[1][0]), t_one_rk4=float(evp.tf[0]),
                            diff_s=float(evp.tf[0] - s.t_events[1][0]), pass_=bool(abs(evp.tf[0] - s.t_events[1][0]) < 0.01))
    # V4 step halving (PREM diameter, chord 90 deg, implode r0 = A/2)
    e2, _, _ = drop("prem", [A, A / 2], 2600.0, dt=DT / 2); e1, _, _ = drop("prem", [A, A / 2], 2600.0, dt=DT)
    c1, _, _ = chord_run("prem", [math.pi / 2]); out["V4_halving"] = dict(diam_diff_s=float(e2.tf[0] - e1.tf[0]), half_depth_centre_diff_s=float(e2.tc[1] - e1.tc[1]),
                                                                       pass_=bool(abs(e2.tf[0] - e1.tf[0]) < 1e-3))
    # V5 energy (from the diameter stage) and V6 constant gravity vs 2 sqrt(2A/g)
    dia = load("diameter")
    out["V5_energy"] = {m: dia[m]["energy_rel_err"] for m in dia}; out["V5_energy"]["pass_"] = bool(max(dia[m]["energy_rel_err"] for m in ("uniform", "prem")) < 1e-6)
    out["V5_energy"]["note"] = "const: g jumps sign at the centre (a kink the fixed step does not resolve); its time is checked against the formula in V6"
    tcg = 2 * math.sqrt(2 * A / E.G_SURF); out["V6_const"] = dict(formula=tcg, sim=dia["const"]["t_one"], diff_s=dia["const"]["t_one"] - tcg, pass_=bool(abs(dia["const"]["t_one"] - tcg) < 0.05))
    # V7 centre pressure vs the table's 364.0 GPa
    pr = load("prem"); out["V7_pressure"] = dict(sim_GPa=pr["P_centre_GPa"], table_GPa=364.0, pass_=bool(abs(pr["P_centre_GPa"] - 364.0) < 1.0))
    # V8 Coriolis drift at the equator for small t vs (1/3) Omega g t^3
    r = rot_run("prem", [0.0], 30.0, dt=0.01, keep_track=True); tr = r["track"][:, :, 0]; tt = np.arange(1, tr.shape[0] + 1) * 1.0
    yd = np.abs(tr[:, 1]); pred = OM * E.G_SURF * tt ** 3 / 3; k = tt >= 5
    out["V8_coriolis"] = dict(t=tt[k].tolist(), sim_m=yd[k].tolist(), formula_m=pred[k].tolist(), max_rel_diff=float(np.max(np.abs(yd[k] / pred[k] - 1))),
                              pass_=bool(np.max(np.abs(yd[k] / pred[k] - 1)) < 0.02))
    # V9 the table vs the exact gravity
    rr = np.linspace(1.0, A, 200001); out["V9_gtable"] = dict(max_rel_err=float(np.max(np.abs(gtab("prem")(rr) / E.g_prem(rr) - 1))))
    out["V9_gtable"]["pass_"] = bool(out["V9_gtable"]["max_rel_err"] < 1e-5)
    out["all_pass"] = all(v.get("pass_", True) for v in out.values() if isinstance(v, dict))
    log("validate", {k: v.get("pass_") for k, v in out.items() if isinstance(v, dict)})
    dump(ST / "validate.json", out)


def placeholder_table():
    pr, dia, imp, rot, air, ch, ps, va = (load(n) for n in ("prem", "diameter", "implode", "rotation", "air", "chords", "passes", "validate"))
    P = {}
    def put(k, v, say=None, src=""):
        P[k] = dict(value=v, say=say, src=src)
    for m in ("uniform", "prem", "const"):
        t = dia[m]["t_one"]; put(f"T_{m.upper()}", round(t, 2), mmss(t), f"diameter.{m}.t_one"); put(f"T_{m.upper()}_MMSS", mmss(t), None, f"diameter.{m}.t_one")
        put(f"TC_{m.upper()}", round(dia[m]["t_centre"], 2), mmss(dia[m]["t_centre"]), f"diameter.{m}.t_centre")
        put(f"VMAX_{m.upper()}", round(dia[m]["v_max"] / 1000, 2), None, f"diameter.{m}.v_max (km/s)")
    put("DT_UNI_PREM_S", round(dia["uniform"]["t_one"] - dia["prem"]["t_one"], 1), None, "diameter uniform - prem (s)")
    put("G_MAX", round(pr["g_max"], 2), None, "prem.g_max"); put("G_MAX_R_KM", round(pr["g_max_r_km"]), None, "prem.g_max_r_km"); put("G_SURF", round(pr["g_surf"], 3), None, "prem.g_surf")
    put("CORE_MASS_PCT", round(100 * pr["core_mass_frac"], 1), None, "prem.core_mass_frac"); put("CORE_VOL_PCT", round(100 * pr["core_vol_frac"], 1), None, "prem.core_vol_frac")
    put("P_CENTRE_GPA", round(pr["P_centre_GPa"]), None, "prem.P_centre_GPa")
    put("IMP_UNI_T", round(imp["uniform_spread"]["t_min"], 2), mmss(imp["uniform_spread"]["t_min"]), "implode.uniform_spread")
    put("IMP_UNI_SPREAD_S", round(imp["uniform_spread"]["t_max"] - imp["uniform_spread"]["t_min"], 3), None, "implode.uniform_spread max - min")
    put("IMP_PREM_TMIN", round(imp["prem_spread"]["t_min"], 1), mmss(imp["prem_spread"]["t_min"]), "implode.prem_spread.t_min")
    put("IMP_PREM_TMAX", round(imp["prem_spread"]["t_max"], 1), mmss(imp["prem_spread"]["t_max"]), "implode.prem_spread.t_max")
    eq = rot["prem"]["equator"]
    for w in WIDTHS:
        put(f"WALL_T_{int(w)}M", round(eq["hit_t"][str(w)], 1), None, f"rotation.prem.equator.hit_t[{w}]")
        put(f"WALL_DEPTH_{int(w)}M_KM", round(eq["hit_depth_m"][str(w)] / 1000, 2), None, f"rotation.prem.equator.hit_depth_m[{w}]")
    put("DRIFT_MAX_KM", round(eq["dmax_km"]), None, "rotation.prem.equator.dmax_km"); put("EXIT_OFF_KM", round(eq["exit_off_km"]), None, "rotation.prem.equator.exit_off_km")
    put("EXIT_EAST", eq["exit_east"], None, "rotation.prem.equator.exit_east")
    put("T_EXIT_NOWALL", round(eq["t_exit"], 1), mmss(eq["t_exit"]), "rotation.prem.equator.t_exit (no walls: time to come up)")
    fr = rot["frictionless"]["prem"]; put("FRICTIONLESS_T", round(fr["t_equator"], 1), mmss(fr["t_equator"]), "rotation.frictionless.prem.t_equator")
    put("FRICTIONLESS_DT_S", round(fr["dt_s"], 1), None, "rotation.frictionless.prem.dt_s"); put("SIDE_G", round(fr["side_g_max"], 3), None, "rotation.frictionless.prem.side_g_max")
    put("POLE_DRIFT_M", rot["pole"]["dmax_m"], None, "rotation.pole.dmax_m")
    lat = np.array(rot["lat"]["lat"]); h10 = np.array(rot["lat"]["hit_t"]["10.0"])
    for L in (30, 45, 60, 80): put(f"WALL_T_10M_LAT{L}", round(float(h10[lat == L][0]), 1), None, f"rotation.lat.hit_t[10][{L}]")
    sea = air["sea"]; put("AIR_VT", V_TERM, None, "FACTS §4 (input)")
    for k, v in sea["t_within_km"].items(): put(f"AIR_T_WITHIN_{k}KM_H", round(v / 3600, 1), None, f"air.sea.t_within_km[{k}] (hours)")
    put("AIR_TC_H", round(sea["t_centre"] / 3600, 1) if sea["t_centre"] == sea["t_centre"] else None, None, "air.sea.t_centre (hours)")
    for k, v in air["f_for_short_km"].items(): put(f"AIR_F_SHORT_{k}KM", v, None, f"air.f_for_short_km[{k}]")
    put("AIR_OVERSHOOT_M", round(-sea["x_far_m"]) if sea["x_far_m"] is not None else None, None, "air.sea.x_far_m (metres past the centre)")
    put("AIR_SEA_VMAX", round(sea["v_max"], 1), None, "air.sea.v_max (m/s)")
    fa = np.array(air["f"]); sh = np.array(air["short_of_surface_km"], float)
    for e in range(0, 11):
        i = int(np.argmin(np.abs(np.log10(fa) + e))); put(f"AIR_SHORT_F{e}_KM", None if sh[i] != sh[i] else round(float(sh[i]), 3), None, f"air.short_of_surface_km at f = 1e-{e}")
    for k, r in ch["routes"].items():
        kk = k.replace("-", "_")
        for m in ("uniform", "prem"): put(f"CH_{kk}_{m.upper()}", round(r[m]["t_one"], 1), mmss(r[m]["t_one"]), f"chords.routes.{k}.{m}.t_one")
        put(f"CH_{kk}_VMAX_KMH", round(r["prem"]["v_max"] * 3.6), None, f"chords.routes.{k}.prem.v_max x 3.6")
        put(f"CH_{kk}_DEPTH_KM", round(r["depth_km"], 1), None, f"chords.routes.{k}.depth_km"); put(f"CH_{kk}_CHORD_KM", round(r["chord_km"]), None, f"chords.routes.{k}.chord_km")
    tu = np.array(ch["uniform"]["t_one"]); put("CH_UNI_SPREAD_S", round(float(tu.max() - tu.min()), 2), None, "chords.uniform.t_one max - min (s)")
    for rr in ps["runs"]:
        tag = "VAC" if rr["f"] == 0 else f"F{int(round(-math.log10(rr['f'])))}"
        for k in ("amp_day1_km", "amp_day7_km", "amp_day30_km", "passes_day1", "passes_day7", "pass_below_1000km", "pass_below_100km", "t_below_100km", "t_below_1000km"):
            put(f"PASS_{tag}_{k.upper()}", rr[k], None, f"passes.runs[f={rr['f']}].{k}")
    put("PERIOD_PREM", round(2 * dia["prem"]["t_one"], 1), mmss(2 * dia["prem"]["t_one"]), "2 x diameter.prem.t_one")
    put("TRIPS_PER_DAY", round(86400 / (2 * dia["prem"]["t_one"]), 1), None, "86400 / (2 x diameter.prem.t_one): round trips a day")
    put("VALID_ALL", va["all_pass"], None, "validate.all_pass")
    return P


def st_results():
    P = placeholder_table()
    res = dict(episode="ep11", generated=time.strftime("%Y-%m-%d %H:%M:%S"), placeholders=P, checks=load("validate"))
    dump(RES / "RESULTS.json", res)
    md = ["# EP11 results (generated by run.py results; do not edit)", "", "| key | value | say | source |", "|---|---|---|---|"]
    md += [f"| {k} | {v['value']} | {v['say'] or ''} | {v['src']} |" for k, v in P.items()]
    (RES / "RESULTS.md").write_text("\n".join(md) + "\n")
    films = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(FILM.glob("*.f32"))}
    commit = os.environ.get("GIT_COMMIT") or subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    meta = dict(commit=commit, python=platform.python_version(), numpy=np.__version__, machine=platform.machine(), system=platform.platform(),
                generated=res["generated"], dt=DT, dt_long=DT_LONG, g_table_step_m=float(RT[1] - RT[0]), v_term=V_TERM, film_sha256=films)
    dump(RES / "run_meta.json", meta); log("RESULTS.json written;", len(P), "placeholders")


STAGES = [("prem", st_prem), ("diameter", st_diameter), ("validate", st_validate), ("implode", st_implode), ("rotation", st_rotation),
          ("air", st_air), ("chords", st_chords), ("passes", st_passes), ("results", st_results)]

if __name__ == "__main__":
    want = [a for a in sys.argv[1:] if not a.startswith("--")] or ["all"]
    for name, fn in STAGES:
        if "all" in want or name in want:
            if name != "results" and done(name) and "all" in want:
                log("skip", name); continue
            log("stage", name); fn()
