"""FOAM-02 extraction + Biot/JCAL parameter fits for C5 validation.

Dataset: Caiazzo et al., "FOAM 02: Impedance tube measurements of two
porous materials with diameter variation", Zenodo record 15407780
(doi:10.5281/zenodo.15407780), Acta Acustica 2025
(doi:10.1051/aacus/2025033). License: CC BY 4.0 / Apache-2.0 (see the
record). This script downloads alphas.csv/targets.csv from Zenodo
(cached next to the script), decodes the one-hot targets
(thickness[30,40,50,60] | diameter[98,100,102] | material[PET,Basotect]
| rotation | specimen | repetition), exports the mean/std absorption
subset used by the Rust validation test, and refits the committed
model parameters:

 protocol A (equivalent fluid): JCAL rigid + limp, joint fit on
   30/40/50 mm (100 mm diameter, means over specimens/rotations/
   repetitions), 60 mm held out. Basotect: phi in [0.95, 0.999],
   limp rho1 fixed at the nominal material density 9 kg/m3.
 protocol B (elastic frame, Basotect): Biot elastic fit on 40 mm
   only (rho1 = 9 fixed), 50 mm held out for the (u,p) FEM test.

Usage:  python3 extract_and_fit.py [--fit]   (subset export always;
        --fit is slow, ~minutes). Copy foam02_mean_alpha.csv to
        crates/sonium-fem/tests/fixtures/ after regeneration.
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ZENODO = "https://zenodo.org/records/15407780/files/{}"
RHO0, C0, ETA, PR, GAM = 1.204, 343.0, 1.84e-5, 0.71, 1.4
P0 = RHO0 * C0 * C0 / GAM
FREQ = np.arange(150, 1601, 2).astype(float)
THICK = [30, 40, 50, 60]
MATERIALS = ["PintaPET", "Basotect"]


def load_dataset():
    for name in ["alphas.csv", "targets.csv"]:
        path = HERE / name
        if not path.exists():
            print(f"downloading {name} from Zenodo 15407780 ...")
            urllib.request.urlretrieve(ZENODO.format(name), path)
    alphas = np.loadtxt(HERE / "alphas.csv", delimiter=",", encoding="utf-8-sig")
    targets = np.loadtxt(HERE / "targets.csv", delimiter=",", encoding="utf-8-sig")
    assert alphas.shape == (864, 726) and targets.shape == (864, 19)
    return alphas, targets


def mean_curve(alphas, targets, mat_idx, thick_idx):
    m = (targets[:, thick_idx] == 1) & (targets[:, 5] == 1) & (targets[:, 7 + mat_idx] == 1)
    g = alphas[m]
    return g.mean(axis=0), g.std(axis=0), len(g)


def export_subset(alphas, targets):
    out = HERE / "foam02_mean_alpha.csv"
    rows = ["material,thickness_mm,frequency_hz,alpha_mean,alpha_std"]
    for mat_idx, mat in enumerate(MATERIALS):
        for ti, t in enumerate(THICK):
            mean, std, n = mean_curve(alphas, targets, mat_idx, ti)
            assert n == 36, (mat, t, n)
            for f in range(150, 1601, 50):
                i = (f - 150) // 2
                rows.append(f"{mat},{t},{f},{mean[i]:.4f},{std[i]:.4f}")
    out.write_text("\n".join(rows) + "\n")
    print(f"wrote {out} ({len(rows) - 1} rows)")


# --- models (crate e^{-j*omega*t} conventions, mirroring poroelastic.rs) ---

def jcal(f, sigma, phi, ai, lam, lamp, k0p):
    w = 2 * np.pi * f
    s = -1j * w
    rho = (ai * RHO0 / phi) * (1 + sigma * phi / (s * RHO0 * ai)
          * np.sqrt(1 + s * 4 * ai**2 * ETA * RHO0 / (sigma**2 * lam**2 * phi**2)))
    static = phi * ETA / (s * PR * RHO0 * k0p)
    shape = 4 * k0p**2 * PR * RHO0 / (ETA * lamp**2 * phi**2)
    den = GAM - (GAM - 1) / (1 + static * np.sqrt(1 + s * shape))
    return rho, (GAM * P0 / phi) / den


def alpha_tmm(f, L, rho_eq, K_eq):
    w = 2 * np.pi * f
    Zc = np.sqrt(rho_eq * K_eq)
    kc = w * np.sqrt(rho_eq / K_eq)
    Zs = 1j * Zc / np.tan(kc * L)
    z = Zs / (RHO0 * C0)
    return 1 - np.abs((z - 1) / (z + 1)) ** 2


def biot_coeffs(f, p, rho1, EL, eta_s):
    sigma, phi, ai, lam, lamp, k0p = p
    rho_eq, K_eq = jcal(f, sigma, phi, ai, lam, lamp, k0p)
    Kf = phi * K_eq
    P = (1 - phi)**2 * Kf / phi + EL * (1 - 1j * eta_s)
    Q = (1 - phi) * Kf
    R = phi * Kf
    at = phi * rho_eq / RHO0
    return dict(P=P, Q=Q, R=R, r22=phi * RHO0 * at, r12=-phi * RHO0 * (at - 1),
                r11=rho1 + phi * RHO0 * (at - 1), phi=phi)


def alpha_elastic(f, L, c):
    w = 2 * np.pi * f
    a = c['P'] * c['R'] - c['Q'] ** 2
    b = -w**2 * (c['P'] * c['r22'] + c['R'] * c['r11'] - 2 * c['Q'] * c['r12'])
    d = w**4 * (c['r11'] * c['r22'] - c['r12'] ** 2)
    disc = np.sqrt(b**2 - 4 * a * d)
    ks = []
    for k2 in [(-b - disc) / (2 * a), (-b + disc) / (2 * a)]:
        k = np.sqrt(k2)
        ks.append(-k if k.imag < 0 else k)
    mus = [-(c['Q'] * k**2 - w**2 * c['r12']) / (c['R'] * k**2 - w**2 * c['r22']) for k in ks]
    phi = c['phi']
    M = np.zeros((4, 4), complex)
    rhs = np.zeros(4, complex)
    for i, (k, mu) in enumerate(zip(ks, mus)):
        ep, em = np.exp(1j * k * L), np.exp(-1j * k * L)
        M[0, 2*i], M[0, 2*i+1] = ep, em
        M[1, 2*i], M[1, 2*i+1] = mu * ep, mu * em
        M[2, 2*i] = -1j * k * (c['Q'] + mu * c['R']) / phi
        M[2, 2*i+1] = 1j * k * (c['Q'] + mu * c['R']) / phi
        M[3, 2*i] = 1j * k * (c['P'] + mu * c['Q'])
        M[3, 2*i+1] = -1j * k * (c['P'] + mu * c['Q'])
    rhs[2] = 1
    rhs[3] = -1
    x = np.linalg.solve(M, rhs)
    u0 = sum(x[2*i] + x[2*i+1] for i in range(2))
    U0 = sum(mus[i] * (x[2*i] + x[2*i+1]) for i in range(2))
    v = -1j * w * ((1 - phi) * u0 + phi * U0)
    z = (1 / v) / (RHO0 * C0)
    return 1 - abs((z - 1) / (z + 1)) ** 2


def unpack(x):
    sigma, phi, ai, lam, lamp, r = x[:6]
    return sigma, phi, ai, lam, lamp, r * phi * lamp**2 / 8


def model_alpha(kind, x, f, L):
    p = unpack(x)
    rho_eq, K_eq = jcal(f, *p)
    if kind == 'rigid':
        return alpha_tmm(f, L, rho_eq, K_eq)
    if kind == 'limp':
        rho1 = x[6]
        m = rho1 + p[1] * RHO0
        rho_l = (m * rho_eq - RHO0**2) / (rho_eq + m - 2 * RHO0)
        return alpha_tmm(f, L, rho_l, K_eq)
    rho1, EL, eta_s = x[6], x[7], x[8]
    return np.array([alpha_elastic(float(fi), L, biot_coeffs(float(fi), p, rho1, EL, eta_s))
                     for fi in np.atleast_1d(f)])


def do_fits(alphas, targets):
    from scipy.optimize import least_squares
    rng = np.random.default_rng(23)
    fit_idx = np.arange(0, len(FREQ), 10)
    base_lo = [2e3, .8, 1, 10e-6, 10e-6, .2]
    base_hi = [2e5, .999, 3, 400e-6, 600e-6, 20]
    x0 = [12000, .98, 1.05, 100e-6, 150e-6, 1.0]

    def joint(kind, mat_idx, train_ti, lo, hi, start, fixed_rho1=None):
        curves = {ti: mean_curve(alphas, targets, mat_idx, ti)[0][fit_idx] for ti in range(4)}

        def resid(x):
            xx = x if fixed_rho1 is None else np.insert(x, 6, fixed_rho1)
            return np.concatenate([model_alpha(kind, xx, FREQ[fit_idx], THICK[ti] / 1000) - curves[ti]
                                     for ti in train_ti])
        best = None
        for trial in range(3):
            s0 = np.array(start, float) if trial == 0 else \
                np.array(lo) * (np.array(hi) / np.array(lo)) ** rng.random(len(lo))
            r = least_squares(resid, s0, bounds=(lo, hi),
                              x_scale=np.maximum(np.abs(s0), 1e-12), max_nfev=500)
            if best is None or r.cost < best.cost:
                best = r
        x = best.x if fixed_rho1 is None else np.insert(best.x, 6, fixed_rho1)
        per = {t: float(np.sqrt(np.mean((model_alpha(kind, x, FREQ[fit_idx], THICK[ti] / 1000) - curves[ti])**2)))
               for ti, t in enumerate(THICK)}
        return x, per

    for mat_idx, mat in enumerate(MATERIALS):
        lo, hi = base_lo.copy(), base_hi.copy()
        if mat == 'Basotect':
            lo[1] = 0.95
        x, per = joint('rigid', mat_idx, [0, 1, 2], lo, hi, x0)
        p = unpack(x)
        print(f"{mat} rigid  RMS " + " ".join(f"{t}={v:.4f}" for t, v in per.items()))
        print(f"  sigma={p[0]:.1f} phi={p[1]:.4f} ai={p[2]:.4f} lam={p[3]:.4e} lamp={p[4]:.4e} k0p={p[5]:.4e}")
        if mat == 'Basotect':
            x, per = joint('limp', mat_idx, [0, 1, 2], lo, hi, x0, fixed_rho1=9.0)
            print(f"{mat} limp(rho1=9) RMS " + " ".join(f"{t}={v:.4f}" for t, v in per.items()))
        else:
            lo7, hi7 = lo + [10], hi + [60]
            curves = {ti: mean_curve(alphas, targets, mat_idx, ti)[0][fit_idx] for ti in range(4)}
            best = None
            for trial in range(3):
                s0 = np.array(x0 + [25.], float) if trial == 0 else \
                    np.array(lo7) * (np.array(hi7) / np.array(lo7)) ** rng.random(7)
                r = least_squares(
                    lambda xx: np.concatenate([model_alpha('limp', xx, FREQ[fit_idx], THICK[ti] / 1000) - curves[ti] for ti in [0, 1, 2]]),
                    s0, bounds=(lo7, hi7), x_scale=np.maximum(np.abs(s0), 1e-12), max_nfev=500)
                if best is None or r.cost < best.cost:
                    best = r
            x = best.x
            per = {t: float(np.sqrt(np.mean((model_alpha('limp', x, FREQ[fit_idx], THICK[ti] / 1000) - curves[ti])**2)))
                   for ti, t in enumerate(THICK)}
            print(f"{mat} limp   RMS " + " ".join(f"{t}={v:.4f}" for t, v in per.items()) + f"  rho1={x[6]:.1f}")
        p = unpack(x)
        print(f"  sigma={p[0]:.1f} phi={p[1]:.4f} ai={p[2]:.4f} lam={p[3]:.4e} lamp={p[4]:.4e} k0p={p[5]:.4e}")

    lo = [2e3, .95, 1, 10e-6, 10e-6, .2, 5e3, .01]
    hi = [2e5, .999, 3, 400e-6, 600e-6, 20, 3e6, .6]
    x, per = joint('elastic', 1, [1], lo, hi, x0 + [3e5, .15], fixed_rho1=9.0)
    p = unpack(x)
    print("Basotect elastic (train 40) RMS " + " ".join(f"{t}={v:.4f}" for t, v in per.items()))
    print(f"  sigma={p[0]:.1f} phi={p[1]:.4f} ai={p[2]:.4f} lam={p[3]:.4e} lamp={p[4]:.4e} k0p={p[5]:.4e} rho1=9 EL={x[7]:.4g} eta={x[8]:.4f}")


if __name__ == "__main__":
    alphas, targets = load_dataset()
    export_subset(alphas, targets)
    if "--fit" in sys.argv:
        do_fits(alphas, targets)
