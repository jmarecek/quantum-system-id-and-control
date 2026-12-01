"""ch12_gradient.py -- how good is the GRAPE gradient?

The driven qubit of Chapter 4, H(u) = -(omega/2) sigma_z + (u/2) sigma_x with
omega = 1, and the transfer |0> -> |1> of Figure ch12_grape: F = |<1|psi(T)>|^2
with T = 5, at the smooth guess u(t) = 0.5 sin(pi t/T) of that figure, sampled
at the midpoints of N slices of length dt = T/N.  Three gradients of F with
respect to the slice values u_n:
  * GRAPE's first-order formula, dU_n/du_n ~ -i dt H_1 U_n, which gives
    dF/du_n = 2 dt Im <chi_n|H_1|psi_n> (code/ch12_grape.py);
  * the exact derivative of the slice propagator, the Frechet derivative of
    the matrix exponential (scipy.linalg.expm_frechet), which is what the
    auxiliary-matrix method computes from exp([[A, 0], [dA, A]]);
  * central finite differences with the step h = 1e-6.
The exact derivative is -i dt int_0^1 e^{-i(1-s) dt H} H_1 e^{-i s dt H} ds;
moving H_1 to the left of the propagator costs the commutator
[H, H_1] = -(omega/2)[sigma_z, sigma_x]/2, and the error of each component is
O(dt^2), that of the gradient (whose components are O(dt)) O(dt) relatively.
The symmetrised formula -i dt (H_1 U_n + U_n H_1)/2 cancels the first term
of that expansion and is O(dt^2) relatively.
(a) The relative error ||g - g_exact|| / ||g_exact|| against dt: the
    first-order formula 0.637 dt (slope 1.000), the symmetrised one with
    slope 2.00, and finite differences at 1e-10 to 1e-8 (rounding).  With
    omega = 0 the Hamiltonian commutes with H_1 and the first-order formula is
    exact (relative error 2e-16).
(b) The cost of one gradient in propagations of the Schrodinger equation over
    [0, T], counted by instrumenting the code: two for GRAPE (one forward
    sweep, and a backward sweep one slice shorter), and two for the exact
    gradient as well (whose slice propagators are exponentials of matrices of
    twice the size), against N + 1 for one-sided finite differences.
(c) The gradient as a function of time, g_n/dt, for N = 10 slices (dt = 0.5):
    exact (blue) and first order (red, 32% off in norm), with the limit
    dt -> 0 (N = 640, thin).  The exact gradient is the average of the limit
    over each slice; the first-order formula samples it at the end of the
    slice (to 0.02), a shift of half a slice, which is the O(dt) error.
Writes figures/ch12_gradient.tex.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.linalg import expm, expm_frechet
import needham as N
import ch12_grape as G

H0, H1, PSI0, TARGET, TF = G.H0, G.H1, G.PSI0, G.TARGET, G.TF
NS = [5, 10, 20, 40, 80, 160, 320, 640]


def guess(t):
    return 0.5 * np.sin(np.pi * t / TF)


class Counter:
    """Counts the applications of slice propagators, so that propagations = count / N."""
    def __init__(self):
        self.n = 0

    def apply(self, M, v):
        self.n += 1
        return M @ v


def gradients(n, h0=H0, fd=True, cnt=None):
    """First-order, symmetrised, exact and finite-difference gradients of F at the guess."""
    cnt = cnt or {k: Counter() for k in ("grape", "exact", "fd")}
    dt = TF / n
    u = guess((np.arange(n) + 0.5) * dt)
    U = [expm(-1j * dt * (h0 + x * H1)) for x in u]
    psi = [PSI0]
    for Un in U:
        psi.append(cnt["grape"].apply(Un, psi[-1]))
    ov = TARGET.conj() @ psi[-1]
    chi = [None] * (n + 1)
    chi[n] = ov * TARGET
    for k in range(n, 1, -1):
        chi[k - 1] = cnt["grape"].apply(U[k - 1].conj().T, chi[k])
    first = np.array([2 * dt * np.imag(chi[k + 1].conj() @ H1 @ psi[k + 1]) for k in range(n)])
    sym = np.array([2 * np.real(chi[k + 1].conj() @ (-0.5j * dt * (H1 @ U[k] + U[k] @ H1)) @ psi[k]) for k in range(n)])
    # the exact gradient: the same two sweeps, with the exact derivative of each slice
    dU = [expm_frechet(-1j * dt * (h0 + x * H1), -1j * dt * H1, compute_expm=False) for x in u]
    cnt["exact"].n += 2 * n - 1
    exact = np.array([2 * np.real(chi[k + 1].conj() @ dU[k] @ psi[k]) for k in range(n)])
    out = dict(dt=dt, u=u, first=first, sym=sym, exact=exact, cnt=cnt)
    if fd:
        def F(v, c=None):
            p = PSI0
            for x in v:
                M = expm(-1j * dt * (h0 + x * H1))
                p = c.apply(M, p) if c else M @ p
            return abs(TARGET.conj() @ p) ** 2
        F0 = F(u, cnt["fd"])                                      # one-sided: N + 1 propagations
        hh = 1e-6
        out["fd1"] = np.array([(F(u + hh * e, cnt["fd"]) - F0) / hh for e in np.eye(n)])
        out["fd"] = np.array([(F(u + hh * e) - F(u - hh * e)) / (2 * hh) for e in np.eye(n)])
    return out


def rel(g, ref):
    return np.linalg.norm(g - ref) / np.linalg.norm(ref)


def slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def checks():
    rows = []
    for n in NS:
        r = gradients(n, fd=n <= 160)
        rows.append(r)
    dts = np.array([r["dt"] for r in rows])
    e1 = np.array([rel(r["first"], r["exact"]) for r in rows])
    e2 = np.array([rel(r["sym"], r["exact"]) for r in rows])
    efd = np.array([rel(r["fd"], r["exact"]) for r in rows if "fd" in r])
    s1, s2 = slope(dts, e1), slope(dts, e2)
    assert abs(s1 - 1) < 0.01 and abs(s2 - 2) < 0.03, (s1, s2)
    assert np.allclose((e1 / dts)[2:], 0.637, rtol=0.005)         # 0.637 dt for dt <= 0.25
    assert efd.max() < 2e-8                                        # finite differences agree with the exact gradient
    for r in rows:                                                  # the propagation counts
        n = len(r["u"])
        assert r["cnt"]["grape"].n == 2 * n - 1 and r["cnt"]["exact"].n == 2 * n - 1
        if "fd1" in r:
            assert r["cnt"]["fd"].n == n * (n + 1)
    z = gradients(20, h0=0 * H0, fd=False)
    assert rel(z["first"], z["exact"]) < 1e-14                      # commuting: the first-order formula is exact
    ten = rows[1]
    assert abs(rel(ten["first"], ten["exact"]) - 0.32) < 0.01
    # the first-order formula samples the gradient at the end of each slice, the exact one averages it
    fine = rows[-1]
    gfine = lambda t: np.interp(t, (np.arange(len(fine["u"])) + 0.5) * fine["dt"], fine["exact"] / fine["dt"])
    ends, mids = np.arange(1, 11) * ten["dt"], (np.arange(10) + 0.5) * ten["dt"]
    assert np.abs(ten["first"] / ten["dt"] - gfine(np.minimum(ends, TF - fine["dt"] / 2))).max() < 0.02
    assert np.abs(ten["first"] / ten["dt"] - gfine(mids)).max() > 0.07
    return rows, dts, e1, e2, efd, s1, s2


def main():
    rows, dts, e1, e2, efd, s1, s2 = checks()
    b = []
    lg = np.log10
    # ---- (a) relative error against dt
    pa = N.Plot((-2.3, 0.15), (-10.5, 0.4), 4.8, 3.3, origin=(0.8, 0.85))
    b += pa.axes(xlabel="{\\scriptsize $\\Delta t$}", ylabel="{\\scriptsize relative error}",
                 xticks=[(-2, "$10^{-2}$"), (-1, "$10^{-1}$"), (0, "$1$")],
                 yticks=[(0, "$1$"), (-4, "$10^{-4}$"), (-8, "$10^{-8}$")])
    b.append(pa.curve(lg(dts), lg(e1), "line width=1.1pt, ndRed"))
    b.append(pa.curve(lg(dts), lg(e2), "line width=1.0pt, ndGold"))
    for x, y in zip(lg(dts), lg(e1)):
        b.append("\\node[dot, fill=ndRed, minimum size=2.6pt] at %s {};" % pa.pt(x, y))
    for x, y in zip(lg(dts), lg(e2)):
        b.append("\\node[dot, fill=ndGold, minimum size=2.6pt] at %s {};" % pa.pt(x, y))
    for x, y in zip(lg(dts[:len(efd)]), lg(efd)):
        b.append("\\node[dot, fill=ndInk!55, minimum size=2.6pt] at %s {};" % pa.pt(x, y))
    b.append("\\node[note, anchor=west, text=ndRed] (f1) at %s {first order:\\\\ $0.64\\,\\Delta t$};" % pa.pt(-2.25, -0.25))
    b.append("\\node[note, anchor=west, text=ndGold!70!ndInk] at %s {symmetrised:\\\\ slope $2$};" % pa.pt(-1.15, -4.6))
    b.append("\\node[note, anchor=west, text=ndInk!70] at %s {finite\\\\ differences};" % pa.pt(-1.55, -7.15))
    b.append("\\node[font=\\small, anchor=north] at %s {(a) the error of the gradient};" % pa.pt(-1.07, -12.81))

    # ---- (b) propagations per gradient
    nn = np.array([4, 2048])
    pb = N.Plot((0.5, 3.4), (0, 3.6), 4.3, 3.3, origin=(6.95, 0.85))
    b += pb.axes(xlabel="{\\scriptsize $N$}", ylabel="{\\scriptsize propagations}",
                 xticks=[(1, "$10$"), (2, "$10^2$"), (3, "$10^3$")],
                 yticks=[(lg(2), "$2$"), (1, "$10$"), (2, "$10^2$"), (3, "$10^3$")])
    b.append(pb.curve(lg(nn), lg(nn + 1), "line width=1.1pt, ndBlue"))
    b.append(pb.curve(lg(nn), lg(2) * np.ones(2), "line width=1.1pt, ndRed"))
    for r in rows:
        n = len(r["u"])
        b.append("\\node[dot, fill=ndRed, minimum size=2.6pt] at %s {};" % pb.pt(lg(n), lg(r["cnt"]["grape"].n / n)))
        if "fd1" in r:
            b.append("\\node[dot, fill=ndBlue, minimum size=2.6pt] at %s {};" % pb.pt(lg(n), lg(r["cnt"]["fd"].n / n)))
    b.append("\\node[note, anchor=west, text=ndBlue] at %s {finite differences:\\\\ $N+1$};" % pb.pt(0.65, 2.55))
    b.append("\\node[note, anchor=west, text=ndRed] at %s {GRAPE, or exact:\\\\ two sweeps};" % pb.pt(1.6, 0.85))
    b.append("\\node[font=\\small, anchor=north] at %s {(b) the cost of a gradient};" % pb.pt(1.95, -0.76))

    # ---- (c) the gradient along the pulse
    ten, fine = rows[1], rows[-1]
    t_fine = (np.arange(len(fine["u"])) + 0.5) * fine["dt"]
    gf = fine["exact"] / fine["dt"]
    ge, g1 = ten["exact"] / ten["dt"], ten["first"] / ten["dt"]
    lo = min(gf.min(), ge.min(), g1.min())
    hi = max(gf.max(), ge.max(), g1.max())
    pc = N.Plot((0, TF), (-0.36, 0.36), 4.7, 3.3, origin=(12.35, 0.85))
    assert lo > -0.36 and hi < 0.36
    b += pc.axes(xlabel="{\\scriptsize $t$}", ylabel="{\\scriptsize $\\partial F/\\partial u_n\\,/\\Delta t$}",
                 xticks=[(0, "$0$"), (2.5, "$2.5$"), (5, "$5$")],
                 yticks=[(-0.2, "$-0.2$"), (0, "$0$"), (0.2, "$0.2$")])
    b.append("\\draw[faint] %s -- %s;" % (pc.pt(0, 0), pc.pt(TF, 0)))
    edges = np.arange(11) * ten["dt"]

    def steps(v):
        xs, ys = [], []
        for k in range(10):
            xs += [edges[k], edges[k + 1]]
            ys += [v[k], v[k]]
        return xs, ys
    b.append(pc.curve(t_fine, gf, "line width=0.6pt, ndInk!60"))
    b.append(pc.curve(*steps(ge), "line width=1.2pt, ndBlue"))
    b.append(pc.curve(*steps(g1), "line width=1.0pt, ndRed, dash pattern=on 3pt off 1.5pt"))
    b.append("\\node[note, anchor=west, text=ndBlue] at %s {exact};" % pc.pt(1.75, -0.15))
    b.append("\\node[note, anchor=west, text=ndRed] at %s {first order};" % pc.pt(1.75, -0.23))
    b.append("\\node[note, anchor=west, text=ndInk!70] at %s {$\\Delta t\\to0$};" % pc.pt(1.75, -0.31))
    b.append("\\node[font=\\small, anchor=north] at %s {(c) the gradient, $N=10$};" % pc.pt(TF / 2, -0.51))
    N.write("ch12_gradient", b)
    return rows, dts, e1, e2, efd, s1, s2


if __name__ == "__main__":
    rows, dts, e1, e2, efd, s1, s2 = main()
    for d, a, c in zip(dts, e1, e2):
        print("dt = %.5f: first order %.3e (%.3f dt), symmetrised %.3e" % (d, a, a / d, c))
    print("slopes %.4f and %.4f; finite differences %.1e to %.1e" % (s1, s2, efd.min(), efd.max()))
    print("written figures/ch12_gradient.tex")
