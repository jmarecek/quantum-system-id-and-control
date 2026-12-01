"""ch12_open.py -- speed against decoherence: GRAPE for an open qubit.

The driven qubit of Chapter 4, H = -(omega/2) sigma_z + (u/2) sigma_x with
omega = 1 and the bound |u| <= u0 = 1.5 of Chapter 9 (code/ch09_timeoptimal.py),
now with the dissipation of the qubit of Chapter 5 (code/ch05_spectrum.py):
amplitude damping towards |0>, the ground state of the drift, at the rate
s gamma1, and pure dephasing at the rate s gphi, gamma1 = 0.2, gphi = 0.4,
scaled by s = 0, 0.01, 0.1, 1.  We work in the laboratory frame of H and write
the density matrix as its coherence (Bloch) vector x = (<X>, <Y>, <Z>, 1), so
that the master equation is the affine linear system x' = (A0 + u B) x of
Chapters 3 and 5 (ch05_spectrum.qubit_A).  Times are in units of 1/omega, and
t* = 2 pi/sqrt(u0^2 + omega^2) = 3.485 is the least time of the transfer
|0> -> |1> found in Chapter 9.

GRAPE: u is constant on NSL = 60 slices of [0, T]; the propagator of a slice
and its exact derivative with respect to u_n are read off one exponential of
the doubled generator [[G, dt B], [0, G]] (the auxiliary-matrix method), the
gradient comes from one forward and one backward sweep, and L-BFGS-B keeps
|u_n| <= u0.  For each T the best of several starts is kept: the optimum at
the previous T (for the transfer also with an idle stretch prepended), the
bang-bang pulses of Chapter 9 stretched to T, and two random pulses.
Two problems:
  transfer  infidelity 1 - P_1(T) = (1 + <Z>(T))/2 of |0> -> |1>;
  gate      1 - F_avg for the NOT gate (rotation by pi about x), where
            F_avg = (2 F_e + 1)/3 and F_e = (1 + Tr(O^T M))/4, with M the
            linear part of the Bloch map and O = diag(1, -1, -1).

(a) The transfer.  The closed system (s = 0) reaches |1> exactly from t* on,
    and not before (checked at 0.95 t* and 1.05 t*).  With dissipation the
    best infidelity falls until about t* and then levels off: waiting costs
    nothing here, since |0> is a fixed point of both the drift and the
    dissipation, so the best infidelity can never rise with T; at 2 t* it is
    within 10% of its value at t* (6%, 4.5% and 0.6% lower for s = 0.01,
    0.1 and 1).
(b) The NOT gate.  The closed system needs three bangs and the time
    T_g = 4.2005 = 1.2052 t*, found by solving for the three durations
    (0.7152, 2.7701, 0.7152; checked with GRAPE at 0.97 T_g, infidelity
    1.8e-3, and at 1.03 T_g, 6e-16).  With dissipation every state of the
    qubit decays while it waits.  For s = 0.01 and 0.1 the best duration is
    1.2 t*, next to T_g (infidelities 0.0083 and 0.077), and at 2 t* the
    infidelity is 1.6 times as large; for s = 1 the shortest pulse is best.
(c) The optimal pulses.  Top: the closed transfer at t*, the two bangs of
    Chapter 9, switching at t1 = 1.127.  Middle: the open transfer at t* for
    s = 1, which is no longer bang-bang: an interior arc with |u| < u0 lies
    between the bangs, as Lapert et al. (2010) found for dissipative spins;
    it does better than the bang-bang pulse, 0.3916 against 0.4024.  Bottom:
    the open gate (s = 0.1) at its best duration: three bangs.
(d) Where the error of the gate comes from (s = 0.1): the coherent part, the
    infidelity of the same pulse without dissipation, and the rest, which is
    due to the decoherence along the path.  Below T_g the coherent part
    dominates, above it the decoherence, which grows with T; above T_g the
    coherent part is below 1e-5.
Writes figures/ch12_open.tex.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize, least_squares

import needham as N
import ch05_spectrum as Q
import ch09_timeoptimal as TO

U0, DELTA, TSTAR, T1 = TO.U0, TO.DELTA, TO.TSTAR, TO.T1
SVALS = [0.0, 0.01, 0.1, 1.0]
NSL = 60
B = np.zeros((4, 4))
B[1, 2], B[2, 1] = -1.0, 1.0                      # u sigma_x / 2 on the Bloch vector
X0 = np.array([0.0, 0.0, 1.0, 1.0])               # |0>
CT = np.array([0.0, 0.0, 0.5, 0.5])               # 1 - P_1 = (1 + <Z>)/2
OHAT = np.zeros((4, 4))
OHAT[:3, :3] = np.diag([1.0, -1.0, -1.0])         # the NOT gate on the Bloch sphere
FR_TRANSFER = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0]
FR_GATE = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.6, 1.8, 2.0]


def A0(s):
    return Q.qubit_A(omega=DELTA, u=0.0, gamma1=s * Q.GAMMA1, gphi=s * Q.GPHI)


def bexpm(G, order=14):
    """Batched exponential (scaling and squaring of a Taylor series) of G with shape (n, m, m)."""
    j = max(0, int(np.ceil(np.log2(max(np.abs(G).sum(axis=1).max(), 1e-300) / 0.25))))
    G = G / 2.0 ** j
    X = np.broadcast_to(np.eye(G.shape[-1]), G.shape).copy()
    term = X.copy()
    for k in range(1, order + 1):
        term = term @ G / k
        X = X + term
    for _ in range(j):
        X = X @ X
    return X


def slices(u, T, s):
    """Slice propagators E_n and their derivatives dE_n/du_n (auxiliary-matrix method)."""
    dt = T / len(u)
    G = dt * (A0(s)[None] + u[:, None, None] * B[None])
    big = np.zeros((len(u), 8, 8))
    big[:, :4, :4], big[:, 4:, 4:], big[:, :4, 4:] = G, G, dt * B
    X = bexpm(big)
    return X[:, :4, :4], X[:, :4, 4:]


def transfer(u, T, s):
    E, D = slices(u, T, s)
    xs = [X0]
    for e in E:
        xs.append(e @ xs[-1])
    lam, g = CT.copy(), np.zeros(len(u))
    for n in range(len(u) - 1, -1, -1):
        g[n] = lam @ D[n] @ xs[n]
        lam = lam @ E[n]
    return CT @ xs[-1], g


def gate(u, T, s):
    E, D = slices(u, T, s)
    R = [np.eye(4)]
    for e in E:
        R.append(e @ R[-1])
    J = 1 - (2 * (1 + np.trace(OHAT.T @ R[-1])) / 4 + 1) / 3
    L, g = OHAT.T.copy(), np.zeros(len(u))
    for n in range(len(u) - 1, -1, -1):
        g[n] = -np.trace(L @ D[n] @ R[n]) / 6
        L = L @ E[n]
    return J, g


def bang(T, cuts, signs, n=NSL):
    """Piecewise-constant samples of the bang-bang pulse with switching times cuts (scaled to T)."""
    t = (np.arange(n) + 0.5) * T / n
    k = np.searchsorted(np.asarray(cuts), t)
    return U0 * np.asarray(signs)[k]


def bangbang(s):
    """Infidelity of the time-optimal transfer of Chapter 9 (switch at t1) under the dissipation s."""
    E1 = expm(T1 * (A0(s) + U0 * B))
    E2 = expm((TSTAR - T1) * (A0(s) - U0 * B))
    return CT @ E2 @ E1 @ X0


def resample(u, n=NSL):
    return u[np.minimum((np.arange(n) * len(u)) // n, len(u) - 1)]


def run(f, T, s, starts):
    best = None
    for u in starts:
        r = minimize(f, np.clip(u, -U0, U0), args=(T, s), jac=True, method="L-BFGS-B",
                     bounds=[(-U0, U0)] * len(u), options=dict(maxiter=4000, ftol=1e-15, gtol=1e-12))
        if best is None or r.fun < best.fun:
            best = r
    return max(best.fun, 0.0), best.x


def gate_time():
    """The least time of the NOT gate with three bangs (+, -, +), by solving for the durations."""
    W = np.hypot(U0, DELTA)
    O = np.diag([1.0, -1.0, -1.0])

    def resid(tau, s0):
        R, s = np.eye(3), s0
        for d in tau:
            R = TO.rot(np.array([s * U0, 0, DELTA]) / W, W * d) @ R
            s = -s
        return (R - O).ravel()
    sols = []
    rng = np.random.default_rng(7)
    for s0 in (1, -1):
        for _ in range(60):
            r = least_squares(resid, rng.uniform(0.2, 3.5, 3), args=(s0,), bounds=(0, 10), xtol=1e-15, ftol=1e-15)
            if np.abs(r.fun).max() < 1e-10:
                sols.append((r.x.sum(), s0, r.x))
    return min(sols, key=lambda z: z[0])


def sweep(f, frs, s, prev_s0=None, rng=None, extra=None):
    """Best infidelity on the grid frs (units of t*), warm-starting along the grid."""
    out, us, prev = [], [], None
    for k, fr in enumerate(frs):
        T = fr * TSTAR
        starts = [rng.uniform(-U0, U0, NSL) for _ in range(2)] + extra(T)
        if prev is not None:
            starts.append(resample(prev))
            if f is transfer:                        # idle first, then the previous pulse
                m = int(round(NSL * (1 - frs[k - 1] / fr)))
                starts.append(np.concatenate([np.zeros(m), resample(prev, NSL - m)]))
        if prev_s0 is not None:
            starts.append(prev_s0[k])
        J, u = run(f, T, s, starts)
        out.append(J)
        us.append(u)
        prev = u
    return np.array(out), us


def compute():
    rng = np.random.default_rng(11)
    tg, g0, gtau = gate_time()
    cuts_g = np.cumsum(gtau)[:2] / tg
    ex_t = lambda T: [bang(T, [T1 / TSTAR * T], [s, -s]) for s in (1, -1)]
    ex_g = lambda T: [bang(T, cuts_g * T, [g0, -g0, g0])]
    res = dict(tg=tg, gtau=gtau, g0=g0)
    for name, f, frs, ex in (("transfer", transfer, FR_TRANSFER, ex_t), ("gate", gate, FR_GATE, ex_g)):
        curves, pulses, closed = {}, {}, None
        for s in SVALS:
            J, us = sweep(f, frs, s, prev_s0=closed, rng=rng, extra=ex)
            curves[s], pulses[s] = J, us
            if s == 0.0:
                closed = us
        res[name] = (np.array(frs), curves, pulses)
    # the closed problems near their least times, and the pulses of panel (c)
    res["t_below"] = run(transfer, 0.95 * TSTAR, 0.0, ex_t(0.95 * TSTAR) + [rng.uniform(-U0, U0, NSL) for _ in range(4)])[0]
    res["t_above"] = run(transfer, 1.05 * TSTAR, 0.0, ex_t(1.05 * TSTAR))[0]
    res["g_below"] = run(gate, 0.97 * tg, 0.0, ex_g(0.97 * tg) + [rng.uniform(-U0, U0, NSL) for _ in range(6)])[0]
    res["g_above"] = run(gate, 1.03 * tg, 0.0, ex_g(1.03 * tg))[0]
    res["bb_closed"], res["bb_open"] = bangbang(0.0), bangbang(1.0)
    k = FR_TRANSFER.index(1.0)
    res["u_open"] = res["transfer"][2][1.0][k]
    res["J_open"] = res["transfer"][1][1.0][k]
    frs, cg, pg = res["gate"]
    kb = int(np.argmin(cg[0.1]))
    res["u_gate"], res["T_gate"] = pg[0.1][kb], frs[kb] * TSTAR
    res["coh"] = np.array([gate(u, fr * TSTAR, 0.0)[0] for u, fr in zip(pg[0.1], frs)])
    return res


def checks(res):
    frt, ct, _ = res["transfer"]
    frg, cg, _ = res["gate"]
    # (a) the closed transfer: exactly from t* on, not before (Chapter 9)
    assert res["t_below"] > 1e-3 and res["t_above"] < 1e-9, (res["t_below"], res["t_above"])
    assert res["bb_closed"] < 1e-9
    assert all(ct[0.0][frt >= 1.05] < 1e-9) and all(ct[0.0][frt <= 0.95] > 1e-3)
    for s in SVALS[1:]:
        assert np.all(np.diff(ct[s]) <= 1e-6), (s, ct[s])                 # never worse when slower
        k1 = list(frt).index(1.0)
        assert ct[s][-1] >= 0.9 * ct[s][k1], (s, ct[s][-1], ct[s][k1])    # and hardly better
    # (b) the closed gate: three bangs, T_g, checked by GRAPE
    assert 1.20 < res["tg"] / TSTAR < 1.21, res["tg"] / TSTAR
    assert res["g_below"] > 1e-4 and res["g_above"] < 1e-9, (res["g_below"], res["g_above"])
    for s in (0.01, 0.1):
        kb = int(np.argmin(cg[s]))
        assert abs(frg[kb] * TSTAR - res["tg"]) < 0.12 * TSTAR, (s, frg[kb])
        assert cg[s][-1] > 1.3 * cg[s][kb], (s, cg[s][-1], cg[s][kb])     # slower is worse
    # (c) the pulses
    u = res["u_open"]
    assert np.mean(np.abs(u) < 0.95 * U0) > 0.2                           # an interior arc
    assert res["J_open"] < res["bb_open"] - 0.005, (res["J_open"], res["bb_open"])
    ug = res["u_gate"]
    assert np.mean(np.abs(ug) > 0.99 * U0) > 0.9 and np.sum(np.abs(np.diff(np.sign(ug))) > 0) == 2
    # (d) the decomposition of the gate error
    coh, tot = res["coh"], cg[0.1]
    big = frg * TSTAR > 1.05 * res["tg"]
    assert np.all(coh[big] < 1e-5) and np.all(np.diff((tot - coh)[big]) > 0)
    assert np.all(coh[frg < 0.95] > (tot - coh)[frg < 0.95])
    return True


def logy(v, lo=-4.0):
    return np.log10(np.maximum(v, 10.0 ** lo))


def to_floor(xs, J, lo=-4.0):
    """The points of a curve down to the first value below the floor, which is drawn on the floor."""
    px, py = [], []
    for x, v in zip(xs, J):
        if v < 10.0 ** lo:
            px.append(x)
            py.append(lo)
            break
        px.append(x)
        py.append(np.log10(v))
    return px, py


XT = [(0.5, "$\\tfrac12t^\\star$"), (1, "$t^\\star$"), (1.5, "$\\tfrac32t^\\star$"), (2, "$2t^\\star$")]
YT = [(-4, "$10^{-4}$"), (-2, "$10^{-2}$"), (0, "$1$")]
COLS = {0.0: "ndInk", 0.01: "ndBlue", 0.1: "ndGold!80!ndInk", 1.0: "ndRed"}


def panel_curves(b, origin, frs, curves, title, mark, mark_lab, ylabel):
    pl = N.Plot((0.5, 2.0), (-4.0, 0.0), 3.05, 3.1, origin=origin)
    b += pl.axes(xlabel="{\\scriptsize $T$}", ylabel="{\\scriptsize %s}" % ylabel, xticks=XT, yticks=YT)
    b.append("\\draw[dashedink] %s -- %s;" % (pl.pt(mark, -4), pl.pt(mark, 0)))
    b.append("\\node[font=\\scriptsize, anchor=south] at %s {%s};" % (pl.pt(mark, 0.05), mark_lab))
    for s, J in curves.items():
        px, py = to_floor(frs, J)
        b.append(pl.curve(px, py, "line width=0.9pt, %s" % COLS[s]))
        for x, y in zip(px, py):
            if y > -4:
                b.append("\\fill[%s] %s circle (0.9pt);" % (COLS[s], pl.pt(x, y)))
    b.append("\\node[font=\\small, anchor=north] at %s {%s};" % (N.pt(pl.P(1.25, -4) + np.array([0, -0.6])), title))
    return pl


def panel_pulse(b, origin, u, T, lab, col, height=0.7, width=2.7, marks=()):
    pl = N.Plot((0, T), (-U0, U0), width, height, origin=origin)
    b.append("\\draw[faint] %s -- %s;" % (pl.pt(0, 0), pl.pt(T, 0)))
    b.append("\\draw[faint] %s -- %s;" % (pl.pt(0, -U0), pl.pt(0, U0)))
    dt = T / len(u)
    pts = []
    for n, v in enumerate(u):
        pts += [(n * dt, v), ((n + 1) * dt, v)]
    b.append(pl.curve([p[0] for p in pts], [p[1] for p in pts], "line width=0.8pt, %s" % col))
    for t in marks:
        b.append("\\draw[dashedink] %s -- %s;" % (pl.pt(t, -U0), pl.pt(t, U0)))
    b.append("\\node[note, anchor=south west, inner sep=1pt] at %s {%s};" % (N.pt(pl.P(0, U0) + np.array([0.05, 0.06])), lab))
    return pl


def figure(res):
    b = []
    frt, ct, _ = res["transfer"]
    frg, cg, _ = res["gate"]
    tg = res["tg"] / TSTAR
    pa = panel_curves(b, (0.95, 0.9), frt, ct, "(a) the transfer $\\ket0\\to\\ket1$", 1.0, "$t^\\star$", "infidelity")
    b.append("\\node[note, anchor=west] at %s {waiting is free};" % pa.pt(1.05, -1.68))
    b.append("\\node[note, anchor=north west] at %s {$s=0$: exact\\\\ from $t^\\star$ on};" % pa.pt(1.1, -2.6))
    pb = panel_curves(b, (5.4, 0.9), frg, cg, "(b) the NOT gate", tg, "$T_g$", "infidelity")
    b.append("\\node[note, anchor=west] at %s {slower is worse};" % pb.pt(1.25, -1.5))
    leg = [("$s=1$", 1.0), ("$s=0.1$", 0.1), ("$s=0.01$", 0.01), ("$s=0$, closed", 0.0)]
    x = 4.2
    b.append("\\node[font=\\scriptsize, anchor=east] at (%.2f,4.85) {dissipation $s\\times(\\gamma_1,\\gamma_\\phi)$:};" % (x - 0.1))
    for lab, s in leg:
        b.append("\\draw[line width=0.9pt, %s] (%.2f,4.85) -- (%.2f,4.85);" % (COLS[s], x, x + 0.4))
        b.append("\\node[font=\\scriptsize, anchor=west] at (%.2f,4.85) {%s};" % (x + 0.45, lab))
        x += 1.55 if s != 0.01 else 1.75
    # (c) the pulses
    x0 = 9.85
    p1 = panel_pulse(b, (x0, 3.3), bang(TSTAR, [T1], [1, -1], n=600), TSTAR,
                     "transfer, closed, $T=t^\\star$", "ndInk", marks=[T1])
    p2 = panel_pulse(b, (x0, 2.1), res["u_open"], TSTAR, "transfer, $s=1$, $T=t^\\star$", "ndRed")
    p3 = panel_pulse(b, (x0, 0.9), res["u_gate"], res["T_gate"],
                     "gate, $s=0.1$, $T=%.1ft^\\star$" % (res["T_gate"] / TSTAR), "ndGold!80!ndInk",
                     width=2.7 * res["T_gate"] / TSTAR / 1.2)
    b.append("\\node[font=\\scriptsize, anchor=east] at %s {$u_0$};" % N.pt(p1.P(0, U0) + np.array([-0.05, 0])))
    b.append("\\node[font=\\scriptsize, anchor=east] at %s {$-u_0$};" % N.pt(p1.P(0, -U0) + np.array([-0.05, 0])))
    b.append("\\node[font=\\scriptsize, anchor=west] at %s {$t_1$};" % N.pt(p1.P(T1, 0.75) + np.array([0.03, 0.0])))
    u = res["u_open"]
    k = int(np.argmax(np.abs(u) < 0.95 * U0)) + 6
    tk = (k + 0.5) * TSTAR / len(u)
    b.append("\\node[note, anchor=west] (arc) at %s {interior arc};" % N.pt(p2.P(TSTAR * 0.55, -0.55)))
    b.append("\\draw[pointer] (arc.west) to[bend left=20] %s;" % p2.pt(tk, u[k]))
    b.append("\\node[font=\\small, anchor=north] at (%.3f,0.3) {(c) the optimal pulses};" % (x0 + 1.35))
    # (d) the error budget of the gate
    pd = N.Plot((0.5, 2.0), (-4.0, 0.0), 2.8, 3.1, origin=(13.95, 0.9))
    b += pd.axes(xlabel="{\\scriptsize $T$}", ylabel="{\\scriptsize infidelity}", xticks=XT, yticks=YT)
    coh, tot = res["coh"], cg[0.1]
    b.append("\\draw[dashedink] %s -- %s;" % (pd.pt(tg, -4), pd.pt(tg, 0)))
    b.append("\\node[font=\\scriptsize, anchor=south] at %s {$T_g$};" % pd.pt(tg, 0.05))
    px, py = to_floor(frg, coh)
    b.append(pd.curve(px, py, "line width=0.9pt, ndBlue"))
    b.append(pd.curve(frg, logy(tot - coh), "line width=0.9pt, ndGreen"))
    b.append(pd.curve(frg, logy(tot), "line width=0.9pt, ndGold!80!ndInk, dash pattern=on 3pt off 1.5pt"))
    b.append("\\node[note, text=ndBlue, anchor=east] at %s {coherent};" % pd.pt(1.02, -2.6))
    b.append("\\node[note, text=ndGreen, anchor=north west] at %s {decoherence};" % pd.pt(1.3, -1.25))
    b.append("\\node[note, text=ndGold!80!ndInk, anchor=south west] at %s {total};" % pd.pt(1.42, -0.85))
    b.append("\\node[font=\\small, anchor=north] at %s {(d) the gate at $s=0.1$};" % N.pt(pd.P(1.25, -4) + np.array([0, -0.6])))
    N.write("ch12_open", b)


def main():
    res = compute()
    checks(res)
    figure(res)
    frt, ct, _ = res["transfer"]
    frg, cg, _ = res["gate"]
    print("t* = %.4f, T_g = %.4f = %.4f t*  (durations %s, first sign %+d)" % (TSTAR, res["tg"], res["tg"] / TSTAR,
                                                                            np.round(res["gtau"], 4), res["g0"]))
    print("closed transfer: 0.95 t* -> %.2e, 1.05 t* -> %.1e;  gate: 0.97 T_g -> %.2e, 1.03 T_g -> %.1e"
          % (res["t_below"], res["t_above"], res["g_below"], res["g_above"]))
    for s in SVALS:
        print("s = %-5g transfer: %s" % (s, " ".join("%.3g" % v for v in ct[s])))
        print("        gate:     %s" % " ".join("%.3g" % v for v in cg[s]))
    print("open transfer at t*, s = 1: GRAPE %.4f, bang-bang %.4f" % (res["J_open"], res["bb_open"]))
    print("gate s = 0.1: best T = %.3f t*; coherent part %s" % (res["T_gate"] / TSTAR, " ".join("%.2g" % v for v in res["coh"])))
    print("written figures/ch12_open.tex")


if __name__ == "__main__":
    main()
