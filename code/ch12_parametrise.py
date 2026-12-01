"""ch12_parametrise.py -- how the control is parametrised.

The driven qubit of Chapter 4, H(t) = -(omega/2) sigma_z + (u(t)/2) sigma_x with
omega = 1, is to perform the Hadamard gate V = (X + Z)/sqrt(2) in the time T,
judged by the phase-invariant fidelity F = |Tr(V^dagger U(T))|^2/4.  The control
u is unbounded and is drawn from one of three families with k parameters:
    slices     u piecewise constant on k equal slices of [0, T];
    Fourier    u = c_0 + a_1 cos(2 pi t/T) + b_1 sin(2 pi t/T) + a_2 cos(4 pi t/T) + ...
               (the first k of these functions);
    Legendre   u = sum_{i<k} c_i P_i(2t/T - 1), a polynomial of degree k - 1.
The slices are propagated exactly; the smooth families with 512 steps of
length T/512, u taken at the midpoints.  Gradients are exact (the derivative
of each 2x2 exponential in closed form, then the chain rule; checked against
central differences and scipy.linalg.expm).

The gate needs a rotation about z through pi/2, which only the drift can give:
writing V = k_1 exp(-i theta Z/2) k_2 with k_1, k_2 rotations about x, the
angle theta = pi/2 is fixed by V X V^dagger = Z, so that no control, however
strong, reaches V before T_min = pi/(2 omega) = 1.571, and before that time the
infidelity is at least sin^2((pi/2 - omega T)/2) (time-optimal control of K + P
problems, Chapter 9; the bound is also checked here by minimising over
k_1 exp(-i theta Z/2) k_2 with |theta| <= omega T).

(a) The pulse of least energy int_0^T u^2 dt that performs the gate exactly at
    T = 2.5, in each family with k = 5 parameters (penalty continuation from 4
    random starts and, in the nested smooth families, the pulse for k - 1), and
    the pulse of least energy over all controls (dashed),
    approximated by the Legendre family with k = 10.  The slices make a
    staircase, the smooth families all but coincide with the limit.
(b) Their power spectra |u^(nu)|^2, u^(nu) = int_0^T u(t) e^{-i nu t} dt, on a
    logarithmic scale against nu T/(2 pi), drawn as the upper envelope (the
    maximum over bins of width 1/2), for the spectra of pulses that start and
    stop abruptly oscillate.  Below nu T/(2 pi) = 2 the three agree.  The
    staircase has side lobes about the multiples k/T, 2k/T of the slice rate,
    more than 25 times (here 40 to 130 times) the power of the smooth pulses
    there.  Beyond them the slices and the Fourier pulse fall off as nu^-2
    (fitted slopes -2.2 and -2.1), for both jump at t = 0 and t = T, by 0.29
    and 0.15; the Legendre pulse, which starts and ends at 0.016, falls as
    nu^-4 over this range.
(c) The least infidelity in each family against k (best of 8 random starts
    of BFGS), at T = 2.5 (solid) and at T = 1.5 < T_min (dashed).  At T = 2.5
    the Fourier family reaches the gate with k = 2, its second function being
    symmetric in time like the pulse of least energy; slices and Legendre
    polynomials need k = 3, the dimension of SU(2).  At T = 1.5 no family
    reaches it; the infidelity creeps down towards the bound 1.25e-3 (dotted)
    only as the amplitude of the pulse grows without limit (|u| up to 190 for
    the Legendre polynomial of degree 19).
(d) The excess energy E_k - E_inf of the least-energy pulse over the energy
    E_inf = 1.89174 of the limit, against k.  It falls like 1.6/k^2 for the
    slices, faster than any power for the Legendre polynomials (a hundredfold
    with every second degree, to 3.8e-7 at k = 7), and roughly as k^-2.5 for
    the Fourier series, whose periodic functions fit a pulse that is not
    periodic; its sines, odd about T/2, do not help a pulse that is even, so
    that its excess falls only when a cosine is added, at even k.
Writes figures/ch12_parametrise.tex.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import expm
from scipy.optimize import minimize
import needham as N
from ch04_examples import OMEGA, I2, X, Z

V = (X + Z) / np.sqrt(2)                     # the Hadamard gate
T_LONG, T_SHORT = 2.5, 1.5
T_MIN = np.pi / (2 * OMEGA)
BOUND = np.sin((np.pi / 2 - OMEGA * T_SHORT) / 2) ** 2
MF = 512                                     # steps for the smooth families
KS = range(1, 11)
K_SHOW = 5
FAMS = ["slices", "fourier", "legendre"]
COL = {"slices": "ndBlue", "fourier": "ndRed", "legendre": "ndGold"}
NAME = {"slices": "slices", "fourier": "Fourier", "legendre": "Legendre"}


def steps(u, dt):
    """exp(-i dt H(u_n)) and its derivative in u_n, for an array of amplitudes."""
    a1, a3 = u / 2, -OMEGA / 2 * np.ones_like(u)
    r = np.hypot(a1, a3)
    c, s = np.cos(r * dt), np.sin(r * dt)
    S, rp = s / r, a1 / (2 * r)
    Sp = (dt * c * r - s) / r ** 2
    G = a1[:, None, None] * X + a3[:, None, None] * Z
    U = c[:, None, None] * I2 - 1j * S[:, None, None] * G
    dU = (-s * dt * rp)[:, None, None] * I2 - 1j * ((Sp * rp)[:, None, None] * G + S[:, None, None] * 0.5 * X)
    return U, dU


def scan(U):
    """Prefix products P[n] = U[n] ... U[0], by doubling."""
    P, d = U.copy(), 1
    while d < len(U):
        P[d:] = np.einsum("nij,njk->nik", P[d:], P[:-d])
        d *= 2
    return P


def fid_grad(u, dt):
    """Phase-invariant fidelity to V and its gradient in the amplitudes."""
    U, dU = steps(u, dt)
    P = scan(U)
    R = np.empty_like(U)
    R[0], R[1:] = I2, P[:-1]
    Qd = scan(np.conj(np.transpose(U[::-1], (0, 2, 1))))      # U_{M-1}^+ ... products, reversed
    Sd = np.empty_like(U)
    Sd[-1], Sd[:-1] = I2, Qd[:-1][::-1]
    S = np.conj(np.transpose(Sd, (0, 2, 1)))                   # S[n] = U_{M-1} ... U_{n+1}
    tr = np.trace(V.conj().T @ P[-1])
    dtr = np.einsum("ij,njk,nkl,nli->n", V.conj().T, S, dU, R)
    return abs(tr) ** 2 / 4, np.real(np.conj(tr) * dtr) / 2, P[-1]


def funcs(fam, k, T, t):
    """The k basis functions of a family at the times t, as columns."""
    if fam == "fourier":
        cols, j = [np.ones_like(t)], 1
        while len(cols) < k:
            cols.append(np.cos(2 * np.pi * j * t / T))
            if len(cols) < k:
                cols.append(np.sin(2 * np.pi * j * t / T))
            j += 1
        return np.array(cols).T
    if fam == "legendre":
        return np.array([legendre.legval(2 * t / T - 1, np.eye(k)[i]) for i in range(k)]).T
    return np.minimum((t * k / T).astype(int), k - 1)[:, None] == np.arange(k)[None, :]


def basis(fam, k, T):
    """The matrix B with u_steps = B c, and the step length."""
    if fam == "slices":
        return np.eye(k), T / k
    t = (np.arange(MF) + 0.5) * T / MF
    return funcs(fam, k, T, t).astype(float), T / MF


def best_infidelity(fam, k, T, starts=8, seed=0):
    B, dt = basis(fam, k, T)
    rng = np.random.default_rng(seed)

    def f(c):
        F, g, _ = fid_grad(B @ c, dt)
        return 1 - F, -(B.T @ g)
    best = None
    for _ in range(starts):
        r = minimize(f, rng.normal(scale=3.0, size=k), jac=True, method="BFGS",
                     options=dict(gtol=1e-12, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    return max(best.fun, 0.0), np.abs(B @ best.x).max()


def least_energy(fam, k, T, init=None, starts=4, seed=1):
    """The exact pulse of least energy in a family (penalty continuation), or None."""
    B, dt = basis(fam, k, T)
    rng = np.random.default_rng(seed)
    out = None
    inits = [rng.normal(scale=3.0, size=k) for _ in range(starts)]
    if init is not None:
        inits.append(np.concatenate([init, np.zeros(k - len(init))]))
    for c in inits:
        for mu in [1e-1, 1e-3, 1e-5, 1e-7]:
            def f(c):
                u = B @ c
                F, g, _ = fid_grad(u, dt)
                return 1 - F + mu * np.sum(u ** 2) * dt / T, -(B.T @ g) + 2 * mu * (B.T @ u) * dt / T
            c = minimize(f, c, jac=True, method="BFGS", options=dict(gtol=1e-13, maxiter=3000)).x
        u = B @ c
        F, E = fid_grad(u, dt)[0], np.sum(u ** 2) * dt
        if 1 - F < 1e-9 and (out is None or E < out[1]):
            out = (c, E)
    return out


def pulse(fam, k, T, c, t):
    return funcs(fam, k, T, t).astype(float) @ c


def spectrum(fam, k, T, c, nus):
    """|u^(nu)|^2: exact for slices, by 8192-point midpoint quadrature otherwise."""
    if fam == "slices":
        edges = np.linspace(0, T, k + 1)
        uh = sum(c[j] * (np.exp(-1j * np.outer(nus, [edges[j]])) - np.exp(-1j * np.outer(nus, [edges[j + 1]])))[:, 0]
                 / (1j * nus) for j in range(k))
    else:
        t = (np.arange(8192) + 0.5) * T / 8192
        uh = np.exp(-1j * np.outer(nus, t)) @ pulse(fam, k, T, c, t) * T / 8192
    return np.abs(uh) ** 2


def kak_bound(T, starts=40, seed=5):
    """min over k1 exp(-i theta Z/2) k2, |theta| <= omega T, of the infidelity to V (multi-start)."""
    def rx(a):
        return np.cos(a / 2) * I2 - 1j * np.sin(a / 2) * X

    def f(p):
        W = rx(p[0]) @ (np.cos(p[1] / 2) * I2 - 1j * np.sin(p[1] / 2) * Z) @ rx(p[2])
        return 1 - abs(np.trace(V.conj().T @ W)) ** 2 / 4
    rng = np.random.default_rng(seed)
    lim = OMEGA * T
    return min(minimize(f, [rng.uniform(0, 2 * np.pi), rng.uniform(-lim, lim), rng.uniform(0, 2 * np.pi)],
                        method="L-BFGS-B", bounds=[(None, None), (-lim, lim), (None, None)],
                        options=dict(ftol=1e-15, gtol=1e-12)).fun for _ in range(starts))


def compute():
    res = {"inf": {}, "umax": {}, "E": {}, "c": {}}
    for T in (T_LONG, T_SHORT):
        for fam in FAMS:
            out = [best_infidelity(fam, k, T) for k in KS]
            res["inf"][T, fam] = np.array([o[0] for o in out])
            res["umax"][T, fam] = np.array([o[1] for o in out])
    res["deep"] = {fam: best_infidelity(fam, k, T_SHORT, starts=6) for fam, k in
                   [("slices", 40), ("fourier", 21), ("legendre", 20)]}
    for fam in FAMS:
        prev = None
        for k in range(3, 11):
            res["c"][fam, k], res["E"][fam, k] = least_energy(fam, k, T_LONG, None if fam == "slices" else prev)
            prev = res["c"][fam, k]
    return res


def checks(res):
    rng = np.random.default_rng(3)
    u, dt = rng.normal(size=7), 0.3                              # the propagator and the gradient
    F, g, Ut = fid_grad(u, dt)
    W = I2
    for un in u:
        W = expm(-1j * dt * (-OMEGA / 2 * Z + un / 2 * X)) @ W
    assert np.allclose(W, Ut)
    gn = [(fid_grad(u + 1e-6 * e, dt)[0] - fid_grad(u - 1e-6 * e, dt)[0]) / 2e-6 for e in np.eye(7)]
    assert np.max(np.abs(np.array(gn) - g)) < 1e-8
    assert np.allclose(V @ X @ V.conj().T, Z)                      # theta = pi/2, T_min = pi/(2 omega)
    assert abs(kak_bound(T_SHORT) - BOUND) < 2e-5 and kak_bound(T_MIN + 1e-9) < 2e-5
    inf = res["inf"]
    assert inf[T_LONG, "fourier"][1] < 1e-12 and inf[T_LONG, "slices"][1] > 1e-3 and inf[T_LONG, "legendre"][1] > 1e-3
    for fam in FAMS:
        assert inf[T_LONG, fam][0] > 1e-3 and np.all(inf[T_LONG, fam][2:] < 1e-12)
        assert np.all(inf[T_SHORT, fam] > BOUND)                   # nothing beats the bound
        assert BOUND < res["deep"][fam][0] < 3 * BOUND and res["deep"][fam][1] > 40
    for fam in ("fourier", "legendre"):                           # nested families: non-increasing
        assert np.all(np.diff(inf[T_SHORT, fam]) < 1e-9)
    E = res["E"]
    Einf = E["legendre", 10]
    assert abs(Einf - 1.89174) < 2e-5
    for k in range(3, 10):
        ex = {fam: E[fam, k] - Einf for fam in FAMS}
        assert ex["slices"] > ex["fourier"] > ex["legendre"] > -1e-7, (k, ex)
        assert 1.2 < k ** 2 * ex["slices"] < 3.0                   # ~ 1/k^2
    kf = np.arange(4, 11, 2)
    sf = np.polyfit(np.log(kf), np.log([E["fourier", k] - Einf for k in kf]), 1)[0]
    assert -3.0 < sf < -2.2, sf                                     # Fourier: roughly k^-2.5
    assert all(abs(E["fourier", k + 1] - E["fourier", k]) < 1e-7 for k in range(4, 10, 2))   # sines do not help
    assert all(abs(E["legendre", k + 1] - E["legendre", k]) < 1e-7 for k in range(3, 9, 2))  # nor odd polynomials
    assert 50 < (E["legendre", 4] - Einf) / (E["legendre", 6] - Einf) < 200 and E["legendre", 7] - Einf < 1e-6
    nus = np.linspace(0.05, 2 * np.pi * 12 / T_LONG, 4000)
    sp = {fam: spectrum(fam, K_SHOW, T_LONG, res["c"][fam, K_SHOW], nus) for fam in FAMS}
    xs = nus * T_LONG / (2 * np.pi)
    env = {fam: envelope(xs, sp[fam]) for fam in FAMS}
    xe = env["slices"][0]
    lobes = (np.abs(xe - K_SHOW) < 1.3) | (np.abs(xe - 2 * K_SHOW) < 1.3)
    for fam in ("fourier", "legendre"):                          # the side lobes of the steps
        ratio = env["slices"][1][lobes] / env[fam][1][lobes]
        assert ratio.min() > 25, (fam, ratio.min())
    far = np.linspace(2 * np.pi * 10 / T_LONG, 2 * np.pi * 37.5 / T_LONG, 9000)
    slope = {}
    for fam in FAMS:                                             # the tails, binned over one slice rate
        xf, vf = envelope(far * T_LONG / (2 * np.pi), spectrum(fam, K_SHOW, T_LONG, res["c"][fam, K_SHOW], far), K_SHOW)
        slope[fam] = np.polyfit(np.log(xf), np.log(vf), 1)[0]
    assert -2.4 < slope["slices"] < -1.8 and -2.4 < slope["fourier"] < -1.8 and slope["legendre"] < -3.5, slope
    edge = {fam: abs(pulse(fam, K_SHOW, T_LONG, res["c"][fam, K_SHOW], np.array([0.0]))[0]) for fam in FAMS}
    assert edge["legendre"] < 0.03 and 0.1 < edge["fourier"] < edge["slices"] < 0.3, edge
    for fam in FAMS:                                               # the pulses drawn are the pulses found
        m = 1000 * K_SHOW if fam == "slices" else MF
        t = (np.arange(m) + 0.5) * T_LONG / m
        assert abs(np.sum(pulse(fam, K_SHOW, T_LONG, res["c"][fam, K_SHOW], t) ** 2) * T_LONG / m
                   - E[fam, K_SHOW]) < 1e-9
    return sp, nus, slope, edge


def lg(v, floor=1e-15):
    return np.log10(np.maximum(v, floor))


def envelope(xs, v, width=0.5):
    """The upper envelope of an oscillating spectrum: its maximum over bins of the given width."""
    bins = np.floor(xs / width).astype(int)
    xe = np.array([xs[bins == i].mean() for i in np.unique(bins)])
    ve = np.array([v[bins == i].max() for i in np.unique(bins)])
    return xe, ve


def main():
    res = compute()
    sp, nus, slope, edge = checks(res)
    figure(res, sp, nus)
    res["slope"], res["edge"] = slope, edge
    return res


def figure(res, sp, nus):
    b = []
    # ---- (a) the pulses of least energy, k = 5
    pa = N.Plot((0, T_LONG), (-1.6, 0.3), 3.8, 3.0, origin=(0.9, 0.9))
    b += pa.axes(xlabel="{\\scriptsize $t$}", ylabel="{\\scriptsize $u(t)$}",
                 xticks=[(0, "$0$"), (1, "$1$"), (2, "$2$"), (T_LONG, "$T$")],
                 yticks=[(-1.5, "$-1.5$"), (-1, "$-1$"), (-0.5, "$-0.5$"), (0, "$0$")])
    b.append("\\draw[faint] %s -- %s;" % (pa.pt(0, 0), pa.pt(T_LONG, 0)))
    tt = np.linspace(0, T_LONG, 600)
    b.append(pa.curve(tt, pulse("legendre", 10, T_LONG, res["c"]["legendre", 10], tt),
                      "line width=0.6pt, ndInk, dash pattern=on 2.5pt off 1.5pt"))
    for fam in FAMS:
        b.append(pa.curve(tt, pulse(fam, K_SHOW, T_LONG, res["c"][fam, K_SHOW], tt), "line width=0.9pt, %s" % COL[fam]))
    b.append("\\node[note, anchor=west, text=ndBlue] (s) at %s {%d slices};" % (pa.pt(0.05, -1.35), K_SHOW))
    b.append("\\draw[pointer] (s.north) to[bend left=20] %s;" % pa.pt(0.62, -1.0))
    b.append("\\node[note, anchor=south] (e) at %s {least energy over all $u$};" % pa.pt(1.25, 0.02))
    b.append("\\draw[pointer] (e.south) to[bend left=25] %s;" % pa.pt(1.9, pulse("legendre", 10, T_LONG, res["c"]["legendre", 10], np.array([1.9]))[0]))
    b.append("\\node[font=\\small, anchor=north] at (%.3f,%.3f) {(a) pulses of least energy, $k=%d$};"
             % (pa.o[0] + 1.9, 0.0, K_SHOW))
    # ---- (b) the power spectra
    xs = nus * T_LONG / (2 * np.pi)
    pb = N.Plot((0, 12), (-7, 1), 3.0, 3.0, origin=(5.75, 0.9))
    b += pb.axes(xlabel="{\\scriptsize $\\nu T/2\\pi$}", ylabel="{\\scriptsize $\\abs{\\hat u(\\nu)}^2$}",
                 xticks=[(0, "$0$"), (5, "$5$"), (10, "$10$")],
                 yticks=[(v, "$10^{%d}$" % v) for v in (-6, -4, -2, 0)])
    for fam in ("legendre", "fourier", "slices"):
        xe, ve = envelope(xs, sp[fam])
        keep = xe < 11.8
        b.append(pb.curve(xe[keep], np.clip(lg(ve[keep]), -7, 1), "line width=0.8pt, %s" % COL[fam]))
    for m in (1, 2):
        b.append("\\draw[dashedink] %s -- %s;" % (pb.pt(m * K_SHOW, -7), pb.pt(m * K_SHOW, 0.6)))
    b.append("\\node[note, anchor=south] at %s {$k/T$};" % pb.pt(K_SHOW, 0.55))
    b.append("\\node[note, anchor=south] at %s {$2k/T$};" % pb.pt(2 * K_SHOW, 0.55))
    b.append("\\node[note, anchor=north, text=ndBlue] (l) at %s {side lobes};" % pb.pt(7.5, 0.35))
    xe, ve = envelope(xs, sp["slices"])
    for x in (5.25, 9.25):
        i5 = np.argmin(np.abs(xe - x))
        b.append("\\draw[pointer] (l.south) to[bend %s=15] %s;" % ("left" if x < 7 else "right", pb.pt(xe[i5], lg(ve[i5]) + 0.15)))
    b.append("\\node[font=\\small, anchor=north] at (%.3f,%.3f) {(b) their power spectra};" % (pb.o[0] + 1.5, 0.0))
    # ---- (c) the least infidelity against k
    pc = N.Plot((0.5, 10.5), (-15, 1.2), 3.0, 3.0, origin=(10.9, 0.9))
    b += pc.axes(xlabel="{\\scriptsize $k$}", ylabel="{\\scriptsize least infidelity}",
                 xticks=[(1, "$1$"), (3, "$3$"), (5, "$5$"), (10, "$10$")],
                 yticks=[(v, "$10^{%d}$" % v) for v in (-15, -10, -5, 0)])
    b.append("\\draw[ndInk!60, line width=0.5pt, dash pattern=on 0.6pt off 1.4pt] %s -- %s;"
             % (pc.pt(0.5, np.log10(BOUND)), pc.pt(10.5, np.log10(BOUND))))
    ks = np.array(list(KS))
    for T, sty in ((T_LONG, ""), (T_SHORT, ", dash pattern=on 2.5pt off 1.5pt")):
        for fam in FAMS:
            y = np.maximum(lg(res["inf"][T, fam]), -15)
            off = {"slices": -0.1, "fourier": 0.0, "legendre": 0.1}[fam]
            b.append(pc.curve(ks + off, y, "line width=0.8pt, %s%s" % (COL[fam], sty)))
            b += ["\\fill[%s] %s circle (1.1pt);" % (COL[fam], pc.pt(k + off, v)) for k, v in zip(ks, y)]
    b.append("\\node[note, anchor=north west, align=left] at %s {$T=1.5<T_{\\min}$\\\\ (dashed): never\\\\ below the bound\\\\ (dotted)};" % pc.pt(4.0, -4.2))
    b.append("\\node[note, anchor=south] at %s {$T=2.5$: reached};" % pc.pt(6.8, -14.6))
    b.append("\\node[font=\\small, anchor=north] at (%.3f,%.3f) {(c) the gate, reached or not};" % (pc.o[0] + 1.5, 0.0))
    # ---- (d) the excess energy against k
    Einf = res["E"]["legendre", 10]
    pd = N.Plot((2.5, 10.5), (-8, 0), 2.4, 3.0, origin=(15.25, 0.9))
    b += pd.axes(xlabel="{\\scriptsize $k$}", ylabel="{\\scriptsize $E_k-E_\\infty$}",
                 xticks=[(3, "$3$"), (6, "$6$"), (9, "$9$")],
                 yticks=[(v, "$10^{%d}$" % v) for v in (-8, -6, -4, -2, 0)])
    for fam in FAMS:
        kk = np.arange(3, 11)
        ex = np.array([res["E"][fam, k] - Einf for k in kk])
        kk, ex = kk[ex > 1e-8], ex[ex > 1e-8]                     # below 1e-8: the tolerance of the optimiser
        y = lg(ex)
        b.append(pd.curve(kk, y, "line width=0.8pt, %s" % COL[fam]))
        b += ["\\fill[%s] %s circle (1.1pt);" % (COL[fam], pd.pt(k, v)) for k, v in zip(kk, y)]
    b.append("\\node[note, anchor=south, text=ndBlue] at %s {$\\approx1.6/k^{2}$};" % pd.pt(8.3, -1.2))
    b.append("\\node[font=\\small, anchor=north] at (%.3f,%.3f) {(d) excess energy};" % (pd.o[0] + 1.2, 0.0))
    # ---- the key
    y0 = 4.75
    for i, fam in enumerate(FAMS):
        x0 = 5.6 + 2.6 * i
        b.append("\\draw[line width=0.9pt, %s] (%.2f,%.2f) -- (%.2f,%.2f) node[right, font=\\scriptsize] {%s};"
                 % (COL[fam], x0, y0, x0 + 0.45, y0, NAME[fam]))
    N.write("ch12_parametrise", b)


if __name__ == "__main__":
    res = main()
    for T in (T_LONG, T_SHORT):
        for fam in FAMS:
            print("T=%.1f %-9s least infidelity" % (T, fam), " ".join("%.1e" % v for v in res["inf"][T, fam]),
                  " max|u| at k=10: %.1f" % res["umax"][T, fam][-1])
    for fam, v in res["deep"].items():
        print("T=1.5 deep %-9s infidelity %.3e, max|u| %.0f (bound %.3e)" % (fam, v[0], v[1], BOUND))
    Einf = res["E"]["legendre", 10]
    for fam in FAMS:
        print("excess energy %-9s" % fam, " ".join("%.1e" % (res["E"][fam, k] - Einf) for k in range(3, 11)))
    print("tail slopes", res["slope"], "edge values", res["edge"])
    print("E_inf = %.5f; written figures/ch12_parametrise.tex" % Einf)
