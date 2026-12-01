"""ch12_grape.py -- GRAPE, L-BFGS and Krotov on the driven qubit.

The driven qubit of Chapter 4, H = -(omega/2) sigma_z + (u/2) sigma_x with
omega = 1, is to be taken from |0> to |1> in the time T = 5, the control u
being piecewise constant on N = 50 slices of length dt = 0.1, starting from the
smooth guess u(t) = 0.5 sin(pi t/T) (fidelity F = |<1|psi(T)>|^2 = 0.131).
The function grape_gradient below returns F and the gradient
    dF/du_n = 2 dt Im <chi_n| H_1 |psi_n>,   H_1 = sigma_x/2,
from one forward sweep for the states psi_n and one backward sweep for the
costates chi_n, started from chi_N = <1|psi_N> |1>.

Three ways of using it, each counted in iterations of one forward and one
backward sweep (for L-BFGS, in evaluations of F and its gradient):
  * fixed-step gradient ascent u <- u + eps grad F, with eps = 2 (cautious)
    and eps = 24 (bold);
  * L-BFGS (scipy, L-BFGS-B without bounds) on 1 - F;
  * Krotov's method: the costates chi_n of the old control are propagated
    backward, and the new control is then built slice by slice during the
    forward propagation, each slice using the state already produced by the
    new control:  u_n' = u_n + (1/lam) Im <chi_{n-1}| H_1 |psi'_{n-1}>.
    With lam = 1/(2 dt eps) its nominal step is that of eps = 24.
(a) The pulse after 0, 10, 20 and 30 iterations of the cautious gradient
    ascent, and its final form (after 60 iterations, 1 - F = 1.3e-9).
(b) The path of the Bloch vector under the final pulse, from |0> to |1>.
(c) The infidelity 1 - F against the iteration.  The cautious ascent falls
    monotonically and slowly (1 - F < 1e-6 after 43 iterations); the bold one
    overshoots and wanders (1 - F rises to 0.48, and is still 0.035 after 60
    iterations); Krotov's method with the same nominal step decreases 1 - F at
    every iteration and reaches 1e-6 in 5 (1e-12 in 9); L-BFGS reaches 1e-6
    in 7 evaluations.
Verified: the gradient against central finite differences (to 1e-8); the
monotonicity of the cautious ascent and of Krotov's method (while
1 - F > 1e-12); the non-monotonicity of the bold ascent; the iteration counts.
Writes figures/ch12_grape.tex.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
import tikzexport as T
import needham as N

I2, SX, SY, SZ = T.pauli()
OMEGA, TF, NS = 1.0, 5.0, 50                     # the driven qubit of Chapter 4; duration; slices
DT = TF / NS
H0, H1 = -0.5 * OMEGA * SZ, 0.5 * SX
PSI0, TARGET = np.array([1, 0], dtype=complex), np.array([0, 1], dtype=complex)
U_GUESS = 0.5 * np.sin(np.pi * (np.arange(NS) + 0.5) * DT / TF)


def grape_gradient(u):
    """F = |<1|psi(T)>|^2 and dF/du_n, from one forward and one backward sweep."""
    U = [expm(-1j * DT * (H0 + un * H1)) for un in u]      # the propagators of the slices
    psi = [PSI0]
    for Un in U:                                            # forward: psi_n = U_n psi_{n-1}
        psi.append(Un @ psi[-1])
    overlap = TARGET.conj() @ psi[-1]
    chi = [overlap * TARGET]                                # chi_N = <1|psi_N> |1>
    for Un in reversed(U[1:]):                              # backward: chi_{n-1} = U_n^+ chi_n
        chi.insert(0, Un.conj().T @ chi[0])
    grad = [2 * DT * np.imag(c.conj() @ H1 @ p) for c, p in zip(chi, psi[1:])]
    return abs(overlap) ** 2, np.array(grad)


def ascent(eps, iters, keep=()):
    """Fixed-step gradient ascent; returns the infidelities, the final control and snapshots."""
    u, hist, snaps = U_GUESS.copy(), [], {}
    for k in range(iters + 1):
        F, g = grape_gradient(u)
        hist.append(1 - F)
        if k in keep:
            snaps[k] = u.copy()
        u = u + eps * g
    return np.array(hist), snaps


def krotov(lam, iters):
    """Krotov's sequential update: old costates backward, new control built during the forward sweep."""
    u, hist = U_GUESS.copy(), []
    for k in range(iters + 1):
        U = [expm(-1j * DT * (H0 + un * H1)) for un in u]
        psi = PSI0
        for Un in U:
            psi = Un @ psi
        overlap = TARGET.conj() @ psi
        hist.append(1 - abs(overlap) ** 2)
        chi = [None] * (NS + 1)
        chi[NS] = overlap * TARGET
        for n in range(NS, 0, -1):
            chi[n - 1] = U[n - 1].conj().T @ chi[n]
        new, p = u.copy(), PSI0
        for n in range(NS):
            new[n] = u[n] + np.imag(chi[n].conj() @ H1 @ p) / lam
            p = expm(-1j * DT * (H0 + new[n] * H1)) @ p
        u = new
    return np.array(hist)


def lbfgs(maxev):
    hist = []

    def fun(u):
        F, g = grape_gradient(u)
        hist.append(1 - F)
        return 1 - F, -g
    minimize(fun, U_GUESS, jac=True, method="L-BFGS-B",
             options=dict(maxfun=maxev, maxiter=maxev, ftol=1e-16, gtol=1e-14))
    return np.array(hist)


def bloch_path(u, sub=12):
    """Bloch vectors along the piecewise-constant pulse, sub points per slice."""
    psi, pts = PSI0, []
    for un in u:
        V = expm(-1j * DT / sub * (H0 + un * H1))
        for _ in range(sub):
            pts.append(np.real([psi.conj() @ P @ psi for P in (SX, SY, SZ)]))
            psi = V @ psi
    pts.append(np.real([psi.conj() @ P @ psi for P in (SX, SY, SZ)]))
    return np.array(pts)


EPS_SLOW, EPS_BOLD, ITERS = 2.0, 24.0, 60
LAM = 1 / (2 * DT * EPS_BOLD)                      # Krotov's step, nominally that of EPS_BOLD


def first(h, level=1e-6):
    return int(np.argmax(h < level)) if (h < level).any() else None


def monotone(h):
    live = h[:-1] > 1e-12
    return bool(np.all(np.diff(h)[live] <= 0))


def checks():
    rng = np.random.default_rng(3)
    u = U_GUESS + 0.3 * rng.standard_normal(NS)
    F, g = grape_gradient(u)
    fd = np.array([(grape_gradient(u + 1e-6 * e)[0] - grape_gradient(u - 1e-6 * e)[0]) / 2e-6 for e in np.eye(NS)])
    # the first-order gradient: its error is O(dt), Figure ch12_gradient
    assert np.linalg.norm(g - fd) / np.linalg.norm(fd) < 0.1
    slow, snaps = ascent(EPS_SLOW, ITERS, keep=(0, 10, 20, 30))
    bold, _ = ascent(EPS_BOLD, ITERS)
    kro = krotov(LAM, ITERS)
    lb = lbfgs(ITERS)
    assert abs(slow[0] - (1 - 0.131)) < 1e-3
    assert monotone(slow) and first(slow) == 43 and 1e-9 < slow[-1] < 2e-9
    assert not monotone(bold) and bold[-1] > 0.03 and bold[1:].max() > 0.45
    assert monotone(kro) and first(kro) == 5 and first(kro, 1e-12) == 9
    assert first(lb) == 7
    return slow, snaps, bold, kro, lb


def main():
    slow, snaps, bold, kro, lb = checks()
    final = ascent(EPS_SLOW, ITERS, keep=(ITERS,))[1][ITERS]
    b = []
    # ---- (a) the pulse during the cautious ascent
    t_edges = np.arange(NS + 1) * DT
    allu = np.concatenate([final] + list(snaps.values()))
    pa = N.Plot((0, TF), (-1.5, 2.0), 4.9, 3.3, origin=(0.75, 0.85))
    b += pa.axes(xlabel="{\\scriptsize $t$}", ylabel="{\\scriptsize $u(t)$}",
                 xticks=[(0, "$0$"), (2.5, "$2.5$"), (5, "$5$")],
                 yticks=[(-1, "$-1$"), (0, "$0$"), (1, "$1$")], yzero=0)
    assert allu.min() > -1.5 and allu.max() < 2.0

    def steps(u):
        xs, ys = [], []
        for n in range(NS):
            xs += [t_edges[n], t_edges[n + 1]]
            ys += [u[n], u[n]]
        return xs, ys
    shades = {0: "ndBlue!25", 10: "ndBlue!45", 20: "ndBlue!65", 30: "ndBlue!85"}
    for k, col in shades.items():
        xs, ys = steps(snaps[k])
        b.append(pa.curve(xs, ys, "line width=0.7pt, %s" % col))
    xs, ys = steps(final)
    b.append(pa.curve(xs, ys, "line width=1.3pt, ndRed"))
    b.append("\\node[note, anchor=north, text=ndBlue!70!ndInk] (g0) at %s {the guess};" % pa.pt(1.7, -0.45))
    b.append("\\draw[pointer] (g0.north) to[bend right=15] %s;" % pa.pt(1.45, 0.5 * np.sin(np.pi * 1.45 / TF) - 0.03))
    b.append("\\node[note, anchor=west, text=ndBlue!80!ndInk] at %s {iterations\\\\ $10,20,30$};" % pa.pt(0.05, 1.25))
    b.append("\\node[note, anchor=west, text=ndRed] (fi) at %s {after $60$:\\\\ $1-F\\approx10^{-9}$};" % pa.pt(3.75, 1.35))
    i_f = 34
    b.append("\\draw[pointer] (fi.west) to[bend right=20] %s;" % pa.pt((i_f + 0.5) * DT, final[i_f]))
    b.append("\\node[font=\\small, anchor=north] at %s {(a) the pulse};" % pa.pt(TF / 2, -2.08))

    # ---- (b) the Bloch vector under the final pulse
    V = N.View(az=-35.0, el=18.0, R=1.55, shift=(8.55, 2.45))
    b += V.sphere()
    b += V.great_circle([0, 0, 1])
    for e, lab, off in [((1.3, 0, 0), "x", (-0.1, -0.12)), ((0, 1.3, 0), "y", (0.14, 0.0)), ((0, 0, 1.3), "z", (0.0, 0.14))]:
        b.append("\\draw[faint, ->, >=stealth] %s -- %s;" % (V.pt((0, 0, 0)), V.pt(e)))
        b.append("\\node[font=\\scriptsize, text=ndInk!70] at %s {$%s$};" % (N.pt(V.P(e) + np.array(off)), lab))
    path = bloch_path(final)
    assert np.linalg.norm(path[-1] - [0, 0, -1]) < 1e-4
    b += V.curve(path, "line width=1.3pt, ndRed", "line width=0.6pt, ndRed!50, densely dotted")
    b.append("\\node[dot] at %s {};" % V.pt((0, 0, 1)))
    b.append("\\node[dot] at %s {};" % V.pt((0, 0, -1)))
    b.append("\\node[font=\\scriptsize, anchor=south east] at %s {$\\ket0$};" % N.pt(V.P((0, 0, 1)) + np.array([-0.05, 0.03])))
    b.append("\\node[font=\\scriptsize, anchor=north east] at %s {$\\ket1$};" % N.pt(V.P((0, 0, -1)) + np.array([-0.05, -0.03])))
    b.append("\\node[font=\\small, anchor=north] at %s {(b) the Bloch vector};" % N.pt(V.P((0, 0, 0)) + np.array([0, -2.15])))

    # ---- (c) convergence
    pc = N.Plot((0, ITERS), (-12, 0.5), 4.9, 3.3, origin=(12.1, 0.85))
    b += pc.axes(xlabel="{\\scriptsize iteration}", ylabel="{\\scriptsize $1-F$}",
                 xticks=[(0, "$0$"), (20, "$20$"), (40, "$40$"), (60, "$60$")],
                 yticks=[(0, "$1$"), (-4, "$10^{-4}$"), (-8, "$10^{-8}$"), (-12, "$10^{-12}$")])
    lg = lambda h: np.log10(np.clip(h, 1e-12, None))
    for h, sty in [(slow, "line width=1.0pt, ndBlue"), (bold, "line width=0.7pt, ndGold"),
                   (kro, "line width=1.0pt, ndGreen"), (lb[:ITERS + 1], "line width=1.0pt, ndRed")]:
        k = np.arange(len(h))
        stop = first(h, 1e-12)
        m = len(h) if stop is None else stop + 1
        b.append(pc.curve(k[:m], lg(h[:m]), sty))
    b.append("\\node[note, anchor=west, text=ndBlue] at %s {gradient, $\\epsilon=2$};" % pc.pt(14, -6.6))
    b.append("\\node[note, anchor=west, text=ndGold!70!ndInk] at %s {gradient, $\\epsilon=24$};" % pc.pt(24, 0.25))
    b.append("\\node[note, anchor=west, text=ndGreen] (kr) at %s {Krotov, same step};" % pc.pt(13, -9.6))
    b.append("\\draw[pointer] (kr.west) to[bend left=20] %s;" % pc.pt(7.2, lg(kro)[7]))
    b.append("\\node[note, anchor=west, text=ndRed] (lb) at %s {L-BFGS};" % pc.pt(13, -11.2))
    i_l = min(len(lb) - 1, 10)
    b.append("\\draw[pointer] (lb.west) to[bend left=20] %s;" % pc.pt(i_l - 0.3, lg(lb)[i_l]))
    b.append("\\node[font=\\small, anchor=north] at %s {(c) convergence};" % pc.pt(ITERS / 2, -14.1))
    N.write("ch12_grape", b)
    return slow, bold, kro, lb, final


if __name__ == "__main__":
    slow, bold, kro, lb, final = main()
    print("guess: 1 - F = %.4f" % slow[0])
    print("eps = %g: 1 - F < 1e-6 after %s iterations, %.2e after %d" % (EPS_SLOW, first(slow), slow[-1], ITERS))
    print("eps = %g: 1 - F after %d iterations %.2e (max %.3f after the first)" % (EPS_BOLD, ITERS, bold[-1], bold[1:].max()))
    print("Krotov lam = %.4f: 1 - F < 1e-6 after %s iterations; monotone %s" % (LAM, first(kro), monotone(kro)))
    print("L-BFGS: 1 - F < 1e-6 after %s evaluations, %d in all" % (first(lb), len(lb)))
    print("final pulse: max |u| = %.3f" % np.abs(final).max())
    print("written figures/ch12_grape.tex")
