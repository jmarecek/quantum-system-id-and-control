"""ch12_magnus.py -- how good is the polynomial model of the propagator?

The three-level system of Bondar et al., "Globally optimal quantum control"
(the drift H0 = diag(0, 0.515916, 1) and the control V with <1|V|2> = 1/sqrt 2
and <2|V|3> = 1, scaled from an IBM two-qubit device), the control
E(t) = x0 + x1 t + x2 t^2 with x uniform in [-1, 1]^3, and the generator
A(t) = -i (H0 + E(t) V) = A0 + E(t) A1.  The propagator U(T) is computed by
an adaptive Runge-Kutta method (DOP853, relative tolerance 1e-13); norms are
operator norms.

QCPOP replaces U(T) by a polynomial in x in two steps.
  Magnus:     U(T) = exp(Lambda_n) + ...,  Lambda_n = Omega_1 + ... + Omega_n,
              Omega_1 = int A,  Omega_2 = (1/2) int_{t>s} [A(t), A(s)],
              Omega_3 = (1/6) int_{t1>t2>t3} ([A1,[A2,A3]] + [A3,[A2,A1]]),
              convergent when int_0^T ||A(t)|| dt < pi.  Here the Omega_n are
              computed from the Dyson terms D_k (the stacked linear equation
              D_k' = A D_{k-1}) by the series of the logarithm,
              Omega_n = sum_m (-1)^(m+1)/m sum_{k1+...+km=n} D_k1 ... D_km;
              Omega_1, Omega_2 and Omega_3 agree with the integrals above to
              1e-12, for A = A0 + E A1 reducing to
              Omega_2 = (1/2) [A0,A1] int_{t>s} (E(s) - E(t)), and
              Omega_3 = (1/6) ([A0,C] a + [A1,C] b), C = [A0,A1], with
              scalar integrals a, b of E over the simplex.
  Chebyshev:  for anti-Hermitian Lambda with ||Lambda|| <= alpha,
              exp(Lambda) = J_0(alpha) I + 2 sum_{k>=1} J_k(alpha) C_k(Lambda/alpha),
              C_0 = I, C_1 = B, C_{k+1} = 2 B C_k + C_{k-1}   (B = Lambda/alpha),
              truncated at the order p.  On an eigenvector, B = i mu with mu in
              [-1, 1] and C_k = i^k T_k(mu), so ||C_k|| <= 1 and the error is at
              most 2 sum_{k>p} |J_k(alpha)|, the Bessel tail.  With the minus
              sign, C_{k+1} = 2 B C_k - C_{k-1}, one gets the Chebyshev
              polynomials T_k(B) themselves, and the series converges to the
              wrong matrix (error 0.59 at p = 5 and at p = 15 for alpha = 1.15).
              A polynomial in x needs one alpha for all controls: the largest
              ||Lambda_3|| over a grid of the box [-1, 1]^3 is 1.143, at a
              corner, and we take alpha = 1.15.

(a) The error of exp(Lambda_n), n = 1, 2, 3, 4, against T: medians over 100
    random x.  For small T it falls like T^3, T^5, T^5 and T^7 (for this
    A = A0 + E A1 the leading terms of Omega_3 cancel); at T = 0.5, the time
    of the paper, it is 3.5e-3, 5.6e-5, 1.0e-5 and 4.6e-7.  The shaded part is
    beyond the median T = 1.84 at which int ||A|| dt reaches pi; the
    condition is sufficient, not necessary, and the further terms keep
    helping a little beyond it, until at about 1.5 times that T they no
    longer do.
(b) The error of the Chebyshev (blue) and the Taylor (red) polynomials of
    exp(alpha B), ||B|| = 1 (B = Lambda_3 / ||Lambda_3|| for one control),
    against p, for alpha = 1.15 (circles; the bound used in (c)) and
    alpha = 4.29 (squares; the trap problem of code/ch12_traps.py), with the
    Bessel tails (grey), which the Chebyshev errors follow.  For alpha = 1.15,
    p = 5 gives 9.6e-5 (Taylor 3.2e-3); for alpha = 4.29, p = 10 gives
    1.5e-4 (Taylor 0.22).
(c) For 1000 random x and T = 0.5: the values of int_0^T ||A|| dt, between
    0.50 and 1.13 and so all well below pi (above), and the error of the
    (n, p) = (3, 5) model of the paper (below; median 9.3e-5, largest
    1.9e-4).  The Chebyshev part (median 8.8e-5) is ten times the Magnus part
    (median 8.0e-6): raising p to 7 brings the median to 8.1e-6, the Magnus
    part, whereas raising n to 4 leaves it at 8.2e-5.
Writes figures/ch12_magnus.tex.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from numpy.polynomial import Polynomial as P
from scipy.integrate import solve_ivp, quad
from scipy.linalg import expm
from scipy.special import jv, factorial

import needham as N

H0 = np.diag([0.0, 0.515916, 1.0])
V = np.zeros((3, 3))
V[0, 1] = V[1, 0] = 1 / np.sqrt(2)
V[1, 2] = V[2, 1] = 1.0
A0, A1 = -1j * H0, -1j * V
C01 = A0 @ A1 - A1 @ A0
T_PAPER, NMAX, ALPHA_C, ALPHA_TRAP = 0.5, 4, 1.15, 4.2926
TS = np.linspace(0.05, 3.0, 60)
RNG = np.random.default_rng(12)
XA = RNG.uniform(-1, 1, (100, 3))            # panel (a)
XC = RNG.uniform(-1, 1, (1000, 3))           # panel (c)


def comm(a, b):
    return a @ b - b @ a


def E(t, x):
    return x[0] + x[1] * t + x[2] * t * t


def int_norm(x, T):
    return quad(lambda t: np.linalg.norm(A0 + E(t, x) * A1, 2), 0, T, epsabs=1e-12)[0]


def exact(x, Ts):
    def rhs(t, y):
        return ((A0 + E(t, x) * A1) @ y.reshape(3, 3)).ravel()
    s = solve_ivp(rhs, (0, Ts[-1]), np.eye(3, dtype=complex).ravel(), t_eval=Ts,
                  rtol=1e-13, atol=1e-15, method="DOP853")
    return s.y.T.reshape(len(Ts), 3, 3)


def dyson(x, Ts, nmax=NMAX):
    def rhs(t, y):
        D = y.reshape(nmax + 1, 3, 3)
        out = np.zeros_like(D)
        out[1:] = (A0 + E(t, x) * A1) @ D[:-1]
        return out.ravel()
    y0 = np.zeros((nmax + 1, 3, 3), complex)
    y0[0] = np.eye(3)
    s = solve_ivp(rhs, (0, Ts[-1]), y0.ravel(), t_eval=Ts, rtol=1e-13, atol=1e-15, method="DOP853")
    return s.y.T.reshape(len(Ts), nmax + 1, 3, 3)


def compositions(n, m):
    if m == 1:
        yield (n,)
        return
    for k in range(1, n - m + 2):
        for rest in compositions(n - k, m - 1):
            yield (k,) + rest


def magnus_from_dyson(D):
    """Omega_1, ..., Omega_nmax from the Dyson terms, by the series of the logarithm."""
    om = [None]
    for n in range(1, len(D)):
        S = np.zeros((3, 3), complex)
        for m in range(1, n + 1):
            for c in compositions(n, m):
                Pm = np.eye(3, dtype=complex)
                for k in c:
                    Pm = Pm @ D[k]
                S += (-1) ** (m + 1) / m * Pm
        om.append(S)
    return om


def magnus_closed(x, T):
    """Omega_1, Omega_2, Omega_3 in closed form for A = A0 + E(t) A1."""
    e = P([x[0], x[1], x[2]])
    one = P([1.0])
    I = lambda p: p.integ(lbnd=0)
    o1 = A0 * T + I(e)(T) * A1
    c2 = (I(I(e)) - I(e * I(one)))(T)                          # int_{t>s} (E(s) - E(t))
    o2 = 0.5 * c2 * C01
    # simplex t1 > t2 > t3:  int g(t1) h(t2) k(t3)
    tri = lambda g, h, k: I(g * I(h * I(k)))(T)
    a = tri(one, one, e) - 2 * tri(one, e, one) + tri(e, one, one)
    b = 2 * tri(e, one, e) - tri(e, e, one) - tri(one, e, e)
    o3 = (comm(A0, C01) * a + comm(A1, C01) * b) / 6
    return [None, o1, o2, o3]


def chebyshev(L, alpha, p, sign=+1):
    B = L / alpha
    Cm, Ck = np.eye(3, dtype=complex), B
    U = jv(0, alpha) * np.eye(3) + 2 * jv(1, alpha) * B
    for k in range(2, p + 1):
        Cm, Ck = Ck, 2 * B @ Ck + sign * Cm
        U = U + 2 * jv(k, alpha) * Ck
    return U


def taylor(L, p):
    U, term = np.eye(3, dtype=complex), np.eye(3, dtype=complex)
    for k in range(1, p + 1):
        term = term @ L / k
        U = U + term
    return U


def tail(alpha, p):
    return 2 * sum(abs(jv(k, alpha)) for k in range(p + 1, p + 60))


def opn(M):
    return np.linalg.norm(M, 2)


def compute():
    # (a) Magnus errors against T
    err = np.zeros((len(XA), len(TS), NMAX))
    tpi = []
    for i, x in enumerate(XA):
        D, U = dyson(x, TS), exact(x, TS)
        for j in range(len(TS)):
            om = magnus_from_dyson(D[j])
            Lam = np.zeros((3, 3), complex)
            for n in range(1, NMAX + 1):
                Lam = Lam + om[n]
                err[i, j, n - 1] = opn(expm(Lam) - U[j])
        cum = np.array([int_norm(x, T) for T in TS])
        tpi.append(np.interp(np.pi, cum, TS) if cum[-1] > np.pi else np.nan)
    # (b) Chebyshev and Taylor against p
    x0 = XA[0]
    L3 = sum(magnus_closed(x0, T_PAPER)[1:])
    B = L3 / opn(L3)
    ps = np.arange(1, 17)
    cheb = {a: np.array([opn(chebyshev(a * B, a, p) - expm(a * B)) for p in ps]) for a in (ALPHA_C, ALPHA_TRAP)}
    tay = {a: np.array([opn(taylor(a * B, p) - expm(a * B)) for p in ps]) for a in (ALPHA_C, ALPHA_TRAP)}
    wrong = {p: opn(chebyshev(ALPHA_C * B, ALPHA_C, p, sign=-1) - expm(ALPHA_C * B)) for p in (5, 15)}
    # (c) 1000 controls at T = 0.5
    ints, tot, mag, che, n3p7, n4p5, lam_norm = [], [], [], [], [], [], []
    corners = max(opn(sum(magnus_closed(np.array(v, float), T_PAPER)[1:]))
                  for v in np.array(np.meshgrid(*[np.linspace(-1, 1, 11)] * 3)).reshape(3, -1).T)
    for x in XC:
        U = exact(x, np.array([T_PAPER]))[0]
        om = magnus_closed(x, T_PAPER)
        L3 = om[1] + om[2] + om[3]
        lam_norm.append(opn(L3))
        ints.append(int_norm(x, T_PAPER))
        tot.append(opn(chebyshev(L3, ALPHA_C, 5) - U))
        mag.append(opn(expm(L3) - U))
        che.append(opn(chebyshev(L3, ALPHA_C, 5) - expm(L3)))
        n3p7.append(opn(chebyshev(L3, ALPHA_C, 7) - U))
    for x in XC[:200]:
        U = exact(x, np.array([T_PAPER]))[0]
        D = dyson(x, np.array([T_PAPER]))[0]
        L4 = sum(magnus_from_dyson(D)[1:5])
        n4p5.append(opn(chebyshev(L4, ALPHA_C, 5) - U))
    return dict(err=err, tpi=np.array(tpi), ps=ps, cheb=cheb, tay=tay, wrong=wrong, B=B, corners=corners,
                ints=np.array(ints), tot=np.array(tot), mag=np.array(mag), che=np.array(che),
                n3p7=np.array(n3p7), n4p5=np.array(n4p5), lam_norm=np.array(lam_norm))


def checks(r):
    # the Magnus terms: Dyson route against the closed forms, and anti-Hermitian
    for x in XA[:5]:
        for T in (0.3, 0.5, 1.2):
            D = dyson(x, np.array([T]))[0]
            om, oc = magnus_from_dyson(D), magnus_closed(x, T)
            for n in (1, 2, 3):
                assert np.abs(om[n] - oc[n]).max() < 1e-11, (n, np.abs(om[n] - oc[n]).max())
            for n in range(1, NMAX + 1):
                assert np.abs(om[n] + om[n].conj().T).max() < 1e-11
    # Omega_2 against the defining double integral, by quadrature
    x, T = XA[1], 0.7
    g = lambda t, s: comm(A0 + E(t, x) * A1, A0 + E(s, x) * A1)
    o2 = np.zeros((3, 3), complex)
    nodes, w = np.polynomial.legendre.leggauss(30)
    for ti, wi in zip(nodes, w):
        t = T * (ti + 1) / 2
        for si, vi in zip(nodes, w):
            s = t * (si + 1) / 2
            o2 += 0.5 * (T / 2) * wi * (t / 2) * vi * g(t, s)
    assert np.abs(o2 - magnus_closed(x, T)[2]).max() < 1e-12
    # (a)
    med = np.median(r["err"], axis=0)
    j = int(np.argmin(np.abs(TS - T_PAPER)))
    assert abs(TS[j] - 0.5) < 1e-12
    for n, want in enumerate([3.5e-3, 5.6e-5, 1.0e-5, 4.6e-7]):
        assert abs(med[j, n] / want - 1) < 0.05, (n, med[j, n])
    assert all(med[j, n + 1] < med[j, n] for n in range(NMAX - 1))
    k = TS < 0.3
    for n, want in enumerate([3, 5, 5, 7]):
        sl = np.polyfit(np.log(TS[k]), np.log(med[k, n]), 1)[0]
        assert abs(sl - want) < 0.15, (n, sl)
    tpi = np.nanmedian(r["tpi"])
    assert abs(tpi - 1.84) < 0.01
    beyond = (TS > tpi) & (TS < 1.3 * tpi)
    assert np.all(med[beyond, 3] < 0.6 * med[beyond, 0])                 # still helping past the radius
    far = TS > 1.5 * tpi
    assert far.any() and np.all(med[far, 3] > 0.75 * med[far, 0])       # but not much further
    # (b)
    for a in (ALPHA_C, ALPHA_TRAP):
        for i, p in enumerate(r["ps"]):
            assert r["cheb"][a][i] <= tail(a, p) + 1e-13                 # the Bessel tail bounds the error
        assert all(r["cheb"][a][i] < r["tay"][a][i] for i in range(len(r["ps"])))
    i5, i10 = list(r["ps"]).index(5), list(r["ps"]).index(10)
    for v, want in [(r["cheb"][ALPHA_C][i5], 9.6e-5), (r["tay"][ALPHA_C][i5], 3.2e-3),
                    (r["cheb"][ALPHA_TRAP][i10], 1.5e-4), (r["tay"][ALPHA_TRAP][i10], 0.22)]:
        assert abs(v / want - 1) < 0.05, (v, want)
    assert abs(r["wrong"][5] - 0.59) < 0.01 and abs(r["wrong"][15] - 0.59) < 0.01   # the minus sign: wrong limit
    assert abs(np.linalg.norm(r["B"], 2) - 1) < 1e-12 and np.abs(r["B"] + r["B"].conj().T).max() < 1e-12
    # (c)
    assert abs(r["corners"] - 1.143) < 1e-3 and r["corners"] <= ALPHA_C and r["lam_norm"].max() <= ALPHA_C
    assert abs(r["ints"].min() - 0.50) < 0.01 and abs(r["ints"].max() - 1.13) < 0.01
    for v, want in [(np.median(r["tot"]), 9.3e-5), (r["tot"].max(), 1.9e-4), (np.median(r["che"]), 8.8e-5),
                    (np.median(r["mag"]), 8.0e-6), (np.median(r["n3p7"]), 8.1e-6), (np.median(r["n4p5"]), 8.2e-5)]:
        assert abs(v / want - 1) < 0.05, (v, want)


def hist(b, P, vals, edges, style):
    h, _ = np.histogram(vals, edges)
    top = h.max()
    for lo, hi, c in zip(edges[:-1], edges[1:], h):
        if c:
            b.append("\\draw[%s] %s rectangle %s;" % (style, P.pt(lo, 0), P.pt(hi, c / top)))
    return h


def main():
    r = compute()
    checks(r)
    b = []
    cols = ["ndGold!90!ndInk", "ndRed", "ndBlue", "ndGreen"]

    # ---- (a) the Magnus truncations
    pa = N.Plot((0, 3.0), (-14, 0.5), 5.4, 3.7, origin=(1.1, 0.9))
    tpi = np.nanmedian(r["tpi"])
    b.append("\\fill[ndRose!45] %s rectangle %s;" % (pa.pt(tpi, -14), pa.pt(3.0, 0.5)))
    b += pa.axes(xlabel="{\\scriptsize $T$}", ylabel="{\\scriptsize $\\norm{\\ee^{\\Lambda_n}-U(T)}$}",
                 xticks=[(0, "$0$"), (0.5, "$0.5$"), (1, "$1$"), (2, "$2$"), (3, "$3$")],
                 yticks=[(-12, "$10^{-12}$"), (-8, "$10^{-8}$"), (-4, "$10^{-4}$"), (0, "$1$")])
    med = np.log10(np.median(r["err"], axis=0))
    for n in range(NMAX):
        b.append(pa.curve(TS, np.maximum(med[:, n], -14), "line width=0.9pt, %s" % cols[n]))
    b.append("\\draw[dashedink] %s -- %s;" % (pa.pt(T_PAPER, -14), pa.pt(T_PAPER, 0.5)))
    for n in range(NMAX):
        y = -6.6 - 1.25 * n
        b.append("\\draw[line width=0.9pt, %s] %s -- %s;" % (cols[n], pa.pt(0.95, y), pa.pt(1.2, y)))
        b.append("\\node[note, anchor=west, text=%s] at %s {$n=%d$};" % (cols[n], pa.pt(1.22, y), n + 1))
    b.append("\\node[note, anchor=north west] (pi) at %s {$\\int_0^T\\norm{A}\\,\\mathrm dt>\\pi$};" % pa.pt(tpi + 0.05, -9.6))
    b.append("\\node[note, anchor=north] at %s {$T=0.5$};" % pa.pt(T_PAPER + 0.02, -12.2))
    b.append("\\node[font=\\small, anchor=north] at %s {(a) the Magnus truncations};"
             % N.pt(pa.P(1.5, -14) + np.array([0, -0.55])))

    # ---- (b) Chebyshev against Taylor
    pb = N.Plot((0.5, 16.5), (-14, 1), 4.3, 3.7, origin=(7.7, 0.9))
    b += pb.axes(xlabel="{\\scriptsize $p$}", ylabel="{\\scriptsize error}",
                 xticks=[(1, "$1$"), (5, "$5$"), (10, "$10$"), (15, "$15$")],
                 yticks=[(-12, "$10^{-12}$"), (-8, "$10^{-8}$"), (-4, "$10^{-4}$"), (0, "$1$")])
    ps = r["ps"]
    for a, shape in [(ALPHA_C, "circle"), (ALPHA_TRAP, "square")]:
        tl = np.array([np.log10(max(tail(a, p), 1e-16)) for p in ps])
        b.append(pb.curve(ps[tl > -13.9], tl[tl > -13.9], "line width=2.2pt, ndInk!18"))
        for data, col in [(r["cheb"][a], "ndBlue"), (r["tay"][a], "ndRed")]:
            y = np.log10(np.maximum(data, 1e-14))
            keep = y > -13.9
            b.append(pb.curve(ps[keep], y[keep], "line width=0.7pt, %s" % col))
            for p, v in zip(ps[keep], y[keep]):
                q = pb.P(p, v)
                if shape == "circle":
                    b.append("\\draw[%s, line width=0.6pt, fill=white] %s circle (1.3pt);" % (col, N.pt(q)))
                else:
                    s = 1.25 / 28.45
                    b.append("\\draw[%s, line width=0.6pt, fill=white] (%.3f,%.3f) rectangle (%.3f,%.3f);"
                             % (col, q[0] - s, q[1] - s, q[0] + s, q[1] + s))
    b.append("\\node[note, anchor=south, text=ndRed] (ta) at %s {Taylor};" % pb.pt(5.0, 1.6))
    b.append("\\draw[pointer] (ta.east) to[bend left=25] %s;" % pb.pt(7.0, np.log10(r["tay"][ALPHA_TRAP][6]) + 0.3))
    b.append("\\node[note, anchor=north east, text=ndBlue] (ch) at %s {Chebyshev,\\\\ on its\\\\ Bessel tail};" % pb.pt(7.4, -8.6))
    b.append("\\draw[pointer] (ch.north) to[bend left=20] %s;" % pb.pt(5.15, np.log10(r["cheb"][ALPHA_C][4]) - 0.3))
    b.append("\\node[note, anchor=west] at %s {$\\square$\\,$\\alpha=4.29$};" % pb.pt(11.6, 1.0))
    b.append("\\node[note, anchor=west] at %s {$\\circ$\\,$\\alpha=1.15$};" % pb.pt(11.6, -0.25))
    b.append("\\node[font=\\small, anchor=north] at %s {(b) the exponential, $\\ee^{\\alpha B}$};"
             % N.pt(pb.P(8.5, -14) + np.array([0, -0.55])))

    # ---- (c) histograms at T = 0.5
    p1 = N.Plot((0, np.pi + 0.2), (0, 1), 4.4, 1.25, origin=(12.95, 3.35))
    b += p1.axes(xlabel="{\\scriptsize $\\int_0^T\\norm{A}$}", xticks=[(0, "$0$"), (1, "$1$"), (2, "$2$"), (np.pi, "$\\pi$")])
    hist(b, p1, r["ints"], np.linspace(0.3, 1.2, 19), "fill=ndSky, draw=ndBlue, line width=0.3pt")
    b.append("\\draw[dashedink] %s -- %s;" % (p1.pt(np.pi, 0), p1.pt(np.pi, 1.0)))
    b.append("\\node[note, anchor=west] at %s {all below $\\pi$};" % p1.pt(1.45, 0.65))
    p2 = N.Plot((-7.5, -3.4), (0, 1), 4.4, 1.25, origin=(12.95, 0.9))
    b += p2.axes(xlabel="{\\scriptsize error}", xticks=[(-7, "$10^{-7}$"), (-6, "$10^{-6}$"), (-5, "$10^{-5}$"), (-4, "$10^{-4}$")])
    edges = np.linspace(-7.4, -3.6, 39)
    hist(b, p2, np.log10(r["mag"]), edges, "fill=ndGreen!20, draw=ndGreen, line width=0.3pt")
    hist(b, p2, np.log10(r["che"]), edges, "fill=ndSky, draw=ndBlue, line width=0.3pt")
    hist(b, p2, np.log10(r["tot"]), edges, "draw=ndRed, line width=0.7pt")
    b.append("\\node[note, anchor=south, text=ndGreen] (mp) at %s {Magnus part};" % p2.pt(-6.3, 0.75))
    b.append("\\draw[pointer] (mp.south) to[bend right=15] %s;" % p2.pt(-5.4, 0.45))
    b.append("\\node[note, anchor=east, text=ndBlue] (cp) at %s {Chebyshev\\\\ part};" % p2.pt(-4.45, 1.25))
    b.append("\\draw[pointer] (cp.east) -- %s;" % p2.pt(-4.12, 0.9))
    b.append("\\node[note, anchor=west, text=ndRed] (tt) at %s {total};" % p2.pt(-3.85, 1.1))
    b.append("\\draw[pointer] (tt.south) -- %s;" % p2.pt(-3.98, 0.85))
    b.append("\\node[font=\\small, anchor=north] at %s {(c) $1000$ controls, $(n,p)=(3,5)$};"
             % N.pt(p2.P(-5.45, 0) + np.array([0, -0.55])))
    N.write("ch12_magnus", b)
    return r


if __name__ == "__main__":
    r = main()
    med = np.median(r["err"], axis=0)
    j = int(np.argmin(np.abs(TS - T_PAPER)))
    print("(a) median errors at T = 0.5:", ["%.2e" % v for v in med[j]], " median T_pi %.3f" % np.nanmedian(r["tpi"]))
    for a in (ALPHA_C, ALPHA_TRAP):
        print("(b) alpha %.2f: cheb %s" % (a, " ".join("%.1e" % v for v in r["cheb"][a][:12])))
        print("              taylor %s" % " ".join("%.1e" % v for v in r["tay"][a][:12]))
    print("    minus-sign recurrence, alpha %.2f: p=5 %.3g, p=15 %.3g" % (ALPHA_C, r["wrong"][5], r["wrong"][15]))
    print("(c) int||A|| in [%.3f, %.3f]; ||Lambda_3|| <= %.3f; (3,5) median %.2e max %.2e; Magnus part %.2e, Chebyshev part %.2e; (3,7) %.2e; (4,5) %.2e"
          % (r["ints"].min(), r["ints"].max(), r["lam_norm"].max(), np.median(r["tot"]), r["tot"].max(),
             np.median(r["mag"]), np.median(r["che"]), np.median(r["n3p7"]), np.median(r["n4p5"])))
    print("written figures/ch12_magnus.tex")
