"""EP11 Earth models: PREM density (Dziewonski & Anderson 1981, isotropic density polynomials), its enclosed mass M(r),
gravity g(r) = G M(r) / r^2 and pressure; a uniform-density Earth with the same total mass; constant gravity.

Units: SI (m, kg, s) unless a name says km. x = r / A with A = 6371 km (PREM's radius)."""
import numpy as np

G = 6.67430e-11            # CODATA 2018
A = 6371.0e3               # PREM radius, m
OMEGA = 7.292115e-5        # Earth's rotation rate, rad/s (WGS 84)
GM_IERS = 3.986004418e14   # for the check only (IERS / WGS 84)

# (r_inner km, r_outer km, name, density polynomial coefficients in x = r/A, g/cm^3, lowest power first)
SHELLS = [
    (0.0, 1221.5, "inner core", [13.0885, 0.0, -8.8381]),
    (1221.5, 3480.0, "outer core", [12.5815, -1.2638, -3.6426, -5.5281]),
    (3480.0, 5701.0, "lower mantle", [7.9565, -6.4761, 5.5283, -3.0807]),
    (5701.0, 5771.0, "transition zone", [5.3197, -1.4836]),
    (5771.0, 5971.0, "transition zone", [11.2494, -8.0298]),
    (5971.0, 6151.0, "transition zone", [7.1089, -3.8045]),
    (6151.0, 6346.6, "upper mantle (LVZ + lid)", [2.6910, 0.6924]),
    (6346.6, 6356.0, "lower crust", [2.900]),
    (6356.0, 6368.0, "upper crust", [2.600]),
    (6368.0, 6371.0, "ocean", [1.020]),
]
EDGES = np.array([s[0] for s in SHELLS] + [SHELLS[-1][1]]) * 1e3   # m


def rho(r):
    """PREM density, kg/m^3 (outer side of a discontinuity belongs to the upper shell)"""
    r = np.asarray(r, float); x = r / A; out = np.zeros_like(r)
    for (r0, r1, _, c) in SHELLS:
        m = (r >= r0 * 1e3) & (r < r1 * 1e3) if r1 < 6371.0 else (r >= r0 * 1e3) & (r <= r1 * 1e3)
        out[m] = 1000.0 * sum(ck * x[m] ** k for k, ck in enumerate(c))
    return out


def _shell_mass(c, x0, x1):
    """exact mass of a shell between x0 and x1 (polynomial integral of 4 pi r^2 rho dr)"""
    return 4 * np.pi * A ** 3 * 1000.0 * sum(ck * (x1 ** (k + 3) - x0 ** (k + 3)) / (k + 3) for k, ck in enumerate(c))


_CUM = np.cumsum([0.0] + [_shell_mass(c, r0 * 1e3 / A, r1 * 1e3 / A) for (r0, r1, _, c) in SHELLS])
M_PREM = float(_CUM[-1])
GM = G * M_PREM


def mass(r):
    """enclosed mass M(r), kg (exact for the polynomials)"""
    r = np.minimum(np.abs(np.asarray(r, float)), A); out = np.zeros_like(r)
    for i, (r0, r1, _, c) in enumerate(SHELLS):
        m = (r >= r0 * 1e3) & (r <= r1 * 1e3)
        out[m] = _CUM[i] + _shell_mass(c, r0 * 1e3 / A, r[m] / A)
    return out


def g_prem(r):
    """gravity magnitude inside the PREM Earth (and GM/r^2 outside), m/s^2"""
    r = np.abs(np.asarray(r, float)); out = np.zeros_like(r)
    inside = r <= A; pos = r > 0
    out[inside & pos] = G * mass(r[inside & pos]) / r[inside & pos] ** 2
    out[~inside] = GM / r[~inside] ** 2
    return out


G_SURF = float(GM / A ** 2)


def g_uniform(r):
    """uniform-density Earth with the same mass (same surface gravity): g = g_s r / A inside"""
    r = np.abs(np.asarray(r, float))
    return np.where(r <= A, G_SURF * r / A, GM / np.maximum(r, 1.0) ** 2)


def g_const(r):
    """constant gravity g_s everywhere inside (Klotz's 'constant gravitational field'), zero at the centre"""
    r = np.abs(np.asarray(r, float))
    return np.where(r <= A, np.where(r > 0, G_SURF, 0.0), GM / np.maximum(r, 1.0) ** 2)


MODELS = {"uniform": g_uniform, "prem": g_prem, "const": g_const}


def pressure_profile(n=20001):
    """hydrostatic pressure P(r) = integral_r^A rho g dr' on a fine grid (trapezoid; discontinuities resolved by the grid)"""
    r = np.linspace(0.0, A, n); f = rho(r) * g_prem(r)
    P = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(r))])
    return r, P[-1] - P
