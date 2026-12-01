"""ch12_grapepmp.py -- GRAPE with a bounded control finds the maximum principle.

The time-optimal transfer of Chapter 9 (code/ch09_timeoptimal.py): the driven
qubit H = (1/2)(Delta sigma_z + u sigma_x), Delta = -omega = -1, the bound
|u| <= u0 = 1.5, from |0> to |1>.  Its least time is t* = 2 pi/Omega = 3.485,
Omega = (u0^2 + Delta^2)^(1/2), reached by two bangs of lengths
t1 = 1.127 and t2 = 2.358 (in either order).  Here the control is piecewise
constant on N = 200 slices of [0, T], and GRAPE (the gradient of
F = |<1|psi(T)>|^2 by one forward and one backward sweep, as in
code/ch12_grape.py) drives L-BFGS-B with the bounds |u_n| <= u0, at fixed T.
(a) For T > t* there are many exact transfers.  With a small penalty
    1e-4 int u^2 dt (1 - F < 1e-6) GRAPE finds the one of least energy,
    followed in T by continuation (fresh starts from six guesses do no
    better, to 5e-4 in the cost).  At T = 1.5 t* and 1.2 t* it is smooth and inside the
    bounds; at 1.1 t*, 1.05 t* and 1.02 t* it lies on the bounds on 33%, 50%
    and 65% of the slices.  At T = 0.98 t* no control makes the transfer, and
    the best one is bang-bang (red).
(b) At T = 0.98 t*: the best control, with the switching function
    Phi(t) = Im <chi(t)|H_1|psi(t)> computed from GRAPE's own state and
    costate.  The control sits on the bound u0 sgn Phi on every slice but the
    one in which Phi changes sign, as the maximum principle demands; the switch
    is within a slice of the best two-bang control of the closed form
    (Chapter 9), and tends to the switch of the time-optimal control as T
    increases to t*.
(c) The least infidelity 1 - F against T/t*: GRAPE (dots, best of six starts)
    and the best two-bang control of the closed form (line).  For T < t*
    GRAPE never does better, and does worse by less than 2e-5, since a grid
    of 200 slices cannot place the switch exactly; for T <= 0.5 t* the best control is a single bang.  At
    t* the infidelity reaches zero (1e-8 with 200 slices, whose grid misses the
    switch), and beyond t* GRAPE reaches 1e-12.
Writes figures/ch12_grapepmp.tex.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize, minimize_scalar
import tikzexport as T
import needham as N
import ch09_timeoptimal as TO

I2, SX, SY, SZ = T.pauli()
DELTA, U0, W, TSTAR = TO.DELTA, TO.U0, TO.W, TO.TSTAR
H1 = 0.5 * SX
NS, PEN = 200, 1e-4
PSI0, TARGET = np.array([1, 0], dtype=complex), np.array([0, 1], dtype=complex)


def props(u, dt):
    """exp(-i dt (Delta sigma_z + u sigma_x)/2) for every slice, in closed form."""
    a = 0.5 * np.hypot(u, DELTA)
    c, s = np.cos(a * dt), np.sin(a * dt) / a
    return (c[:, None, None] * I2 - 1j * s[:, None, None] * (0.5 * u[:, None, None] * SX + 0.5 * DELTA * SZ))


def sweeps(u, tf):
    """Fidelity, GRAPE gradient, states psi_n and costates chi_n (after each slice)."""
    n, dt = len(u), tf / len(u)
    U = props(u, dt)
    psi = np.empty((n + 1, 2), complex)
    psi[0] = PSI0
    for k in range(n):
        psi[k + 1] = U[k] @ psi[k]
    ov = TARGET.conj() @ psi[n]
    chi = np.empty((n + 1, 2), complex)
    chi[n] = ov * TARGET
    for k in range(n, 0, -1):
        chi[k - 1] = U[k - 1].conj().T @ chi[k]
    phi = np.imag(np.einsum("ni,ij,nj->n", chi[1:].conj(), H1, psi[1:]))
    return abs(ov) ** 2, 2 * dt * phi, phi


def solve(tf, guess, pen=0.0):
    dt = tf / len(guess)

    def fun(u):
        F, g, _ = sweeps(u, tf)
        return 1 - F + pen * dt * np.sum(u ** 2), -g + 2 * pen * dt * u
    return minimize(fun, guess, jac=True, method="L-BFGS-B", bounds=[(-U0, U0)] * len(guess),
                    options=dict(maxiter=20000, ftol=1e-16, gtol=1e-14)).x


def guesses(k, seed=0):
    rng = np.random.default_rng(seed)
    out = [0.3 * np.ones(NS)]
    for _ in range(k - 1):
        out.append(rng.uniform(-0.6, 0.6) + 0.5 * np.sin(np.pi * rng.integers(1, 4) * np.linspace(0, 1, NS)))
    return out


def best(tf, starts=6):
    us = [solve(tf, g) for g in guesses(starts)]
    fs = [sweeps(u, tf)[0] for u in us]
    i = int(np.argmax(fs))
    return 1 - fs[i], us[i]


def two_bang(tf):
    """The best two-bang control of length tf in closed form (Chapter 9): (1 - P, first bang)."""
    pr = lambda a, b: U0 ** 2 / W ** 4 * (4 * DELTA ** 2 * np.sin(W * a / 2) ** 2 * np.sin(W * b / 2) ** 2
                                          + W ** 2 * np.sin(W * (a - b) / 2) ** 2)
    a = np.linspace(0, tf, 4001)
    i = int(np.argmax(pr(a, tf - a)))
    lo, hi = a[max(i - 1, 0)], a[min(i + 1, len(a) - 1)]
    r = minimize_scalar(lambda x: -pr(x, tf - x), bounds=(lo, hi), method="bounded", options=dict(xatol=1e-13))
    return 1 + r.fun, r.x


FRACS = [1.5, 1.2, 1.1, 1.05, 1.02]
F_B = 0.98
GRID = np.round(np.arange(0.4, 1.3001, 0.05), 2)


def family():
    """Least-energy exact transfers, by continuation from T = 1.02 t* upwards."""
    out, prev = {}, 0.3 * np.ones(NS)
    for f in sorted(FRACS):
        prev = solve(f * TSTAR, prev, PEN)
        out[f] = prev
    return out


def checks():
    fam = family()
    sat = {f: np.mean(np.abs(np.abs(u) - U0) < 1e-6) for f, u in fam.items()}
    for f, u in fam.items():
        assert 1 - sweeps(u, f * TSTAR)[0] < 1e-6
    # continuation found the least energy: fresh starts do no better (to 5e-4 relatively)
    for f in (1.02, 1.2, 1.5):
        tf, dt = f * TSTAR, f * TSTAR / NS
        cost = lambda u: 1 - sweeps(u, tf)[0] + PEN * dt * np.sum(u ** 2)
        fresh = min(cost(solve(tf, g, PEN)) for g in guesses(6, seed=1))
        assert cost(fam[f]) <= fresh * (1 + 5e-4)
    assert sat[1.5] == 0 and sat[1.2] == 0
    assert abs(sat[1.1] - 0.33) < 0.02 and abs(sat[1.05] - 0.50) < 0.02 and abs(sat[1.02] - 0.65) < 0.02
    # below t*: bang-bang, u = u0 sgn(Phi) on the saturated slices, one switch, as in the closed form
    tb = F_B * TSTAR
    inf_b, ub = best(tb)
    _, _, phi = sweeps(ub, tb)
    satb = np.abs(np.abs(ub) - U0) < 1e-6
    assert satb.sum() == NS - 1 and np.all(np.sign(ub[satb]) == np.sign(phi[satb]))
    flips = np.where(np.diff(np.sign(phi)) != 0)[0]
    assert len(flips) == 1
    p2, a2 = two_bang(tb)
    t_sw = (flips[0] + 1) * tb / NS
    first = a2 if abs(t_sw - a2) < abs(t_sw - (tb - a2)) else tb - a2
    assert abs(t_sw - first) < 1.5 * tb / NS and -1e-12 < inf_b - p2 < 2e-5
    # the least infidelity against T
    curve = {f: best(f * TSTAR)[0] for f in GRID}
    for f, v in curve.items():
        if f < 1:
            assert -1e-12 < v - two_bang(f * TSTAR)[0] < 2e-5         # never better; the grid costs < 2e-5
        elif f == 1:
            assert v < 1e-7
        else:
            assert v < 1e-12
    assert two_bang(0.5 * TSTAR)[1] < 1e-6 or two_bang(0.5 * TSTAR)[1] > 0.5 * TSTAR - 1e-6   # one bang
    assert abs(two_bang(TSTAR)[0]) < 1e-12 and min(abs(two_bang(TSTAR)[1] - TO.T1), abs(two_bang(TSTAR)[1] - TO.T2)) < 1e-6
    return fam, sat, ub, phi, t_sw, first, curve


def main():
    fam, sat, ub, phi, t_sw, first, curve = checks()
    b = []
    # ---- (a) the controls
    tmax = 1.5 * TSTAR
    pa = N.Plot((0, tmax), (-1.9, 1.9), 5.0, 3.3, origin=(0.8, 0.85))
    b += pa.axes(xlabel="{\\scriptsize $t$}", ylabel="{\\scriptsize $u(t)$}",
                 xticks=[(0, "$0$"), (TSTAR, "$t^\\star$"), (1.5 * TSTAR, "$1.5t^\\star$")],
                 yticks=[(-U0, "$-u_0$"), (0, "$0$"), (U0, "$u_0$")])
    b.append("\\draw[faint] %s -- %s;" % (pa.pt(0, 0), pa.pt(tmax, 0)))
    for v in (-U0, U0):
        b.append("\\draw[dashedink] %s -- %s;" % (pa.pt(0, v), pa.pt(tmax, v)))

    def steps(u, tf):
        e = np.linspace(0, tf, len(u) + 1)
        xs, ys = [], []
        for k in range(len(u)):
            xs += [e[k], e[k + 1]]
            ys += [u[k], u[k]]
        return xs, ys
    shade = {1.5: "ndBlue!30", 1.2: "ndBlue!50", 1.1: "ndBlue!65", 1.05: "ndBlue!80", 1.02: "ndBlue"}
    for f in FRACS:
        b.append(pa.curve(*steps(fam[f], f * TSTAR), "line width=0.9pt, %s" % shade[f]))
    b.append(pa.curve(*steps(ub, F_B * TSTAR), "line width=1.3pt, ndRed"))
    b.append("\\node[note, anchor=west, text=ndBlue!55!ndInk] at %s {$1.5t^\\star$};" % pa.pt(1.5 * TSTAR + 0.05, fam[1.5][-1]))
    b.append("\\node[note, anchor=south, text=ndBlue] at %s {$T=1.02t^\\star$};" % pa.pt(0.75, U0 + 0.05))
    b.append("\\node[note, anchor=west, text=ndRed] (lb) at %s {$T=0.98t^\\star$:\\\\ bang-bang};" % pa.pt(3.7, 1.05))
    b.append("\\draw[pointer] (lb.west) to[bend right=20] %s;" % pa.pt(3.2, U0 * np.sign(ub[int(3.2 / (F_B * TSTAR) * NS)])))
    b.append("\\node[font=\\small, anchor=north] at %s {(a) controls as $T$ falls to $t^\\star$};" % pa.pt(tmax / 2, -2.65))

    # ---- (b) the switching function at T = 0.98 t*
    tb = F_B * TSTAR
    tt = (np.arange(NS) + 0.5) * tb / NS
    sc = 1 / np.abs(phi).max()
    pb = N.Plot((0, tb), (-1.25, 1.25), 4.6, 3.3, origin=(7.0, 0.85))
    b += pb.axes(xlabel="{\\scriptsize $t$}", xticks=[(t_sw, "$t_{\\rm s}$"), (tb, "$T$")],
                 yticks=[(-1, "$-u_0$"), (0, "$0$"), (1, "$u_0$")])
    b.append("\\draw[faint] %s -- %s;" % (pb.pt(0, 0), pb.pt(tb, 0)))
    b.append(pb.curve(*steps(ub / U0, tb), "line width=1.3pt, ndBlue"))
    b.append(pb.curve(tt, phi * sc, "line width=1.0pt, ndRed"))
    b.append("\\draw[dashedink] %s -- %s;" % (pb.pt(t_sw, -1.2), pb.pt(t_sw, 1.2)))
    sgn = np.sign(ub[0])
    b.append("\\node[font=\\scriptsize, text=ndBlue, anchor=%s] at %s {$u(t)/u_0$};" % ("south" if sgn > 0 else "north", pb.pt(0.75, 1.02 * sgn)))
    b.append("\\node[font=\\scriptsize, text=ndRed, anchor=west] at %s {$\\Phi(t)$};" % pb.pt(2.45, 0.6 * np.sign(phi[-1])))
    b.append("\\node[note] at %s {$u=u_0\\operatorname{sgn}\\Phi$,\\\\ $\\Phi$ from GRAPE's\\\\ own costate};" % pb.pt(1.15, 0.62 * sgn * -1))
    b.append("\\node[font=\\small, anchor=north] at %s {(b) $T=0.98t^\\star$: the switch};" % pb.pt(tb / 2, -1.74))

    # ---- (c) least infidelity against T
    pc = N.Plot((0.38, 1.32), (0, 0.42), 4.4, 3.3, origin=(12.55, 0.85))
    b += pc.axes(xlabel="{\\scriptsize $T/t^\\star$}", ylabel="{\\scriptsize least $1-F$}",
                 xticks=[(0.5, "$0.5$"), (1, "$1$")], yticks=[(0, "$0$"), (0.2, "$0.2$"), (0.4, "$0.4$")])
    ff = np.linspace(0.38, 1.0, 160)
    vals = [two_bang(f * TSTAR)[0] for f in ff]
    assert max(vals) < 0.42
    b.append(pc.curve(ff, vals, "line width=1.1pt, ndBlue"))
    b.append(pc.curve([1.0, 1.32], [0, 0], "line width=1.1pt, ndBlue"))
    for f, v in curve.items():
        b.append("\\node[dot, fill=ndRed, minimum size=3pt] at %s {};" % pc.pt(f, max(v, 0)))
    b.append("\\draw[dashedink] %s -- %s;" % (pc.pt(1, 0), pc.pt(1, 0.36)))
    b.append("\\node[note, anchor=south] at %s {$t^\\star$ of Chapter 9};" % pc.pt(1.0, 0.36))
    b.append("\\node[note, anchor=west, text=ndBlue] at %s {two bangs,\\\\ closed form};" % pc.pt(0.78, 0.25))
    b.append("\\node[note, anchor=west, text=ndRed] (gd) at %s {GRAPE};" % pc.pt(0.45, 0.08))
    b.append("\\draw[pointer] (gd.north) to[bend left=15] %s;" % pc.pt(0.6, curve[0.6] - 0.01))
    b.append("\\node[font=\\small, anchor=north] at %s {(c) the least infidelity};" % pc.pt(0.85, -0.083))
    N.write("ch12_grapepmp", b)
    return fam, sat, ub, phi, t_sw, first, curve


if __name__ == "__main__":
    fam, sat, ub, phi, t_sw, first, curve = main()
    print("t* = %.4f, t1 = %.4f, t2 = %.4f" % (TSTAR, TO.T1, TO.T2))
    for f in FRACS:
        print("T = %.2f t*: on the bounds %.2f of the slices, energy %.3f" % (f, sat[f], f * TSTAR / NS * np.sum(fam[f] ** 2)))
    print("T = 0.98 t*: switch at %.4f, closed form %.4f, first sign %+d" % (t_sw, first, np.sign(ub[0])))
    for f, v in curve.items():
        cf = two_bang(f * TSTAR)[0] if f < 1 else 0.0
        print("T/t* = %.2f: GRAPE 1 - F = %.3e, two bangs %.3e" % (f, v, cf))
    print("written figures/ch12_grapepmp.tex")
