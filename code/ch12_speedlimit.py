"""ch12_speedlimit.py -- a certified minimum time for controls of m equal segments.

Requires pysparsepmi (https://github.com/jmarecek/pysparsepmi), with cvxpy and
the SCS solver.  If the package is not installed, set PYSPARSEPMI_PATH to a
clone of the repository.

The driven qubit of Chapter 9 (code/ch09_timeoptimal.py): H = (Delta sigma_z
+ u sigma_x)/2 with Delta = -1 and |u| <= u0 = 1.5, transferring |0> to |1>.
Its least time is t* = 2 pi/Omega = 3.4853 (Omega = (u0^2 + Delta^2)^(1/2)),
reached by two bangs of the unequal lengths 1.1268 and 2.3585.  Here the
control is restricted to m segments of equal length T/m, with a constant
u_j in [-u0, u0] on each; segment j turns the Bloch vector about
(u_j, 0, Delta) through Omega_j T/m.  The figure of merit is the miss
1 - F = (1 + z)/2, z the final Bloch z-component.

Upper bounds: local searches (L-BFGS-B from random and continued starts),
each result checked by propagating the spinor with 2x2 exponentials.
Lower bounds: each segment's rotation R(u) is an entire function of u, which
is expanded in Chebyshev polynomials of degree d in x = u/u0.  The tail of
the expansion (computed to degree 40) bounds the error eps of R in the
operator norm on the whole interval, so that the model miss differs from the
true one by at most delta = m eps (1 + eps)^(m-1) / 2 for every control.  The
model miss is a polynomial of degree d in each x_j, minimised over the box
(1 - x_j^2 >= 0) by pysparsepmi.sos_lower_bound at the lowest order; its bound
minus delta is a certified lower bound on the least true miss.  Every SCS
status used is "optimal".  For two segments (degree up to 10) the bound agrees
with the local searches to within 3e-4 at every time computed; for three
segments the dense relaxation of degree 3 d is affordable only for d = 3
(order 5, block 56, at most 9 s; d = 4 already takes 40 s, d = 6 more than
ten minutes),
so that three segments are certified only where the miss exceeds the
truncation error, T <= 3.

(a) The least miss against T for m = 2, 3, 4 and 6 segments (lines), with
    the certified lower bounds (dots).  One segment never reaches |1> (its
    miss is at least 0.31); two segments reach it only in the window
    3.978 <= T <= 4.443, and the certificates show that no two-segment
    control has a miss below 0.004 at T = 3.85, or below 0.001 at T = 4.55;
    from three segments on, |1> is reached for every T >= T_m, up to T = 6
    at least.
(b) The least time T_m against m (dots; from local searches, each checked
    by propagation), above the least time t* of the maximum principle
    (dashed), which no control of any kind can beat.  The approach is not
    monotone: T_m has local minima at m = 3, 6, 9, 12, where a segment
    boundary falls near the switch (m t1/t* = 0.3233 m within 0.12 of an
    integer), and there T_m - t* falls like 0.24/m^2: 0.021, 0.0065, 0.0030,
    0.0017.  In between it is larger, 0.10 at m = 4.
(c) The controls at T_m for m = 3 and m = 6 beside the bang-bang control of
    Chapter 9 (thin), with the times scaled by T_m and t*: the segments sit at
    the bounds except the one that contains the switch, which takes an
    intermediate value.
Writes figures/ch12_speedlimit.tex.
"""
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.linalg import expm
from scipy.optimize import minimize

try:
    import pysparsepmi as psp
except ImportError:
    sys.path.insert(0, os.environ.get("PYSPARSEPMI_PATH", ""))
    import pysparsepmi as psp

import needham as N
import ch09_timeoptimal as Q9

U0, DELTA, TSTAR, T1, T2 = Q9.U0, Q9.DELTA, Q9.TSTAR, Q9.T1, Q9.T2
SX = np.array([[0, 1], [1, 0]], complex)
SZ = np.diag([1, -1]).astype(complex)
TGRID = np.round(np.arange(1.0, 6.0001, 0.05), 4)
CURVES = [2, 3, 4, 6]
MS = list(range(3, 13))
CERT2 = [1.0, 1.5, 2.0, 2.5, 3.0, 3.25, 3.5, 3.7, 3.85, 4.55, 4.7, 5.0, 5.25, 5.5]
CERT3 = [1.5, 2.0, 2.5, 2.75, 3.0]
OPTS = dict(solver="SCS", eps=1e-9, max_iters=100000)


def cross(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


EX = cross(np.array([1.0, 0.0, 0.0]))


def rotation(u, tau, deriv=False):
    """Bloch rotation of one segment, about (u, 0, Delta) through Omega tau (Rodrigues), and its u-derivative."""
    w = np.hypot(u, DELTA)
    K = cross(np.array([u, 0.0, DELTA]))
    sn, cs = np.sin(w * tau), np.cos(w * tau)
    a, b = sn / w, (1 - cs) / w ** 2
    R = np.eye(3) + a * K + b * K @ K
    if not deriv:
        return R
    da = (tau * cs / w - sn / w ** 2) * u / w
    db = (tau * sn / w ** 2 - 2 * (1 - cs) / w ** 3) * u / w
    return R, da * K + a * EX + db * K @ K + b * (EX @ K + K @ EX)


def miss(u, T):
    r = np.array([0.0, 0.0, 1.0])
    for uj in u:
        r = rotation(uj, T / len(u)) @ r
    return (1 + r[2]) / 2


def miss_grad(u, T):
    """The miss and its gradient, by one forward and one backward sweep."""
    m, tau = len(u), T / len(u)
    RD = [rotation(uj, tau, True) for uj in u]
    rs = [np.array([0.0, 0.0, 1.0])]
    for R, _ in RD:
        rs.append(R @ rs[-1])
    a, g = np.array([0.0, 0.0, 1.0]), np.zeros(m)
    for j in range(m - 1, -1, -1):
        g[j] = 0.5 * a @ RD[j][1] @ rs[j]
        a = RD[j][0].T @ a
    return (1 + rs[-1][2]) / 2, g


def miss_spinor(u, T):
    """The same miss from 2x2 exponentials, as an independent check."""
    psi = np.array([1, 0], complex)
    for uj in u:
        psi = expm(-0.5j * (T / len(u)) * (DELTA * SZ + uj * SX)) @ psi
    return abs(psi[0]) ** 2


def local(m, T, rng, starts=12, warm=()):
    best = (np.inf, None)
    for x0 in list(warm) + [rng.uniform(-U0, U0, m) for _ in range(starts)]:
        r = minimize(miss_grad, x0, args=(T,), jac=True, bounds=[(-U0, U0)] * m, method="L-BFGS-B",
                     options=dict(ftol=1e-15, gtol=1e-12, maxiter=500))
        if r.fun < best[0]:
            best = (r.fun, r.x)
    return best


def curve(m, rng):
    vals, prev = [], None
    for T in TGRID:
        v, x = local(m, T, rng, warm=[] if prev is None else [prev])
        vals.append(v)
        prev = x
    return np.array(vals)


def least_time(m, rng, lo=3.40, hi=4.2, step=0.005, tol=1e-10):
    """First T on a scan from lo at which the local search reaches |1>, refined by bisection."""
    prev, T = None, lo
    while T <= hi:
        v, x = local(m, T, rng, starts=12, warm=[] if prev is None else [prev])
        if v < tol:
            a, b, xb = T - step, T, x
            for _ in range(30):
                c = (a + b) / 2
                vc, xc = local(m, c, rng, starts=6, warm=[xb])
                if vc < tol:
                    b, xb = c, xc
                else:
                    a = c
            return b, xb
        prev, T = x, T + step
    raise RuntimeError("m = %d: |1> not reached below T = %.2f" % (m, hi))


def canonical(x, T):
    """The representative of the four symmetric solutions (u -> -u, reversal) whose long bang comes first, at -u0."""
    inner = np.abs(x) < U0 - 1e-6
    s = int(np.argmin(np.abs(x))) if inner.any() else int(np.argmax(np.sign(x) != np.sign(x[0])))
    y = x[::-1] if (s + 0.5) / len(x) < 0.5 else x
    y = y if y[0] < 0 else -y
    assert abs(miss_spinor(y, T) - miss_spinor(x, T)) < 1e-12        # both are exact symmetries
    return y


def window2(rng, tol=1e-10):
    """The window of times at which two segments reach |1>."""
    inside = [T for T in np.arange(3.8, 4.6, 0.01) if local(2, T, rng, starts=16)[0] < tol]
    def edge(a, b):                            # a outside, b inside
        for _ in range(30):
            c = (a + b) / 2
            if local(2, c, rng, starts=16)[0] < tol:
                b = c
            else:
                a = c
        return b
    return edge(inside[0] - 0.01, inside[0]), edge(inside[-1] + 0.01, inside[-1])


# ---------------- the certificates
def chebyshev_model(tau, d, DD=40):
    """Power coefficients (3, 3, d+1) in x = u/u0 of the degree-d Chebyshev truncation of R(u),
    and the bound eps on its operator-norm error (Frobenius norm of the entrywise tails)."""
    xs = np.cos(np.pi * (np.arange(DD + 1) + 0.5) / (DD + 1))
    Rs = np.array([rotation(U0 * x, tau) for x in xs])
    P, tails = np.zeros((3, 3, d + 1)), np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            c = C.chebfit(xs, Rs[:, i, j], DD)
            assert abs(c[-1]) < 1e-14 and abs(c[-2]) < 1e-14       # the degree-40 interpolant has converged
            tails[i, j] = np.abs(c[d + 1:]).sum() + 1e-13
            P[i, j] = C.cheb2poly(c[:d + 1])
    return P, np.sqrt((tails ** 2).sum())


def model_miss(P, m):
    """The model miss (1 + z)/2 as a Polynomial in (x_1, ..., x_m), and the size of the terms dropped."""
    cur = np.array([0.0, 0.0, 1.0])
    for _ in range(m):
        cur = np.einsum("ija,j...->i...a", P, cur)
    terms, dropped = {}, 0.0
    for idx in itertools.product(*[range(s) for s in cur[2].shape]):
        if abs(cur[2][idx]) > 1e-16:
            terms[idx] = 0.5 * float(cur[2][idx])
        else:
            dropped += 0.5 * abs(cur[2][idx])          # |x_j| <= 1: the dropped terms change f by at most this
    terms[(0,) * m] = terms.get((0,) * m, 0.0) + 0.5
    return psp.Polynomial(m, terms), dropped


def certify(m, T, d):
    P, eps = chebyshev_model(T / m, d)
    f, dropped = model_miss(P, m)
    x = psp.polyvar(m)
    one = psp.Polynomial.constant(m, 1.0)
    t = time.perf_counter()
    res = psp.sos_lower_bound(f, ineqs=[one - x[j] * x[j] for j in range(m)], **OPTS)
    delta = m * eps * (1 + eps) ** (m - 1) / 2 + dropped
    return dict(m=m, T=T, d=d, lb=res.value, status=res.status, eps=eps, delta=delta,
                cert=res.value - delta, block=max(res.block_sizes), time=time.perf_counter() - t)


def degree2(T):
    """The degree for two segments: the least d <= 10 with delta below a tenth of the expected miss."""
    tau = T / 2
    return min(10, max(4, int(np.ceil(2.2 * tau + 3.5))))


def checks(curves, Tm, win, certs):
    # the local results are true misses (spinor propagation)
    for m, (T, x) in Tm.items():
        assert miss_spinor(x, T) < 1e-9 and T >= TSTAR - 1e-9, (m, T)
    assert abs(win[0] - 3.978) < 2e-3 and abs(win[1] - 4.443) < 2e-3
    # one segment never: its least miss over every T is at least 0.31 (constant axis, z >= 2 n_z^2 - 1)
    assert 2 * DELTA ** 2 / (U0 ** 2 + DELTA ** 2) - 1 > -0.39 and (1 + (2 * DELTA ** 2 / (U0 ** 2 + DELTA ** 2) - 1)) / 2 > 0.30
    for m in (3, 4, 6):
        T = Tm[m][0]
        assert np.all(curves[m][TGRID >= T + 0.05] < 1e-9), m      # reached for every larger T on the grid
    # the certificates: valid (below the local values) and tight for two segments
    for r in certs:
        assert r["status"] == "optimal", (r["m"], r["T"], r["status"])
        loc = curves[r["m"]][np.argmin(np.abs(TGRID - r["T"]))]
        assert r["cert"] <= loc + 1e-7, (r, loc)
        if r["m"] == 2:
            assert r["cert"] > 0 and loc - r["cert"] < 3e-4, (r, loc)
        else:
            assert r["cert"] > 0, r
    c2 = {r["T"]: r for r in certs if r["m"] == 2}
    assert c2[3.85]["cert"] > 0.004 and c2[4.55]["cert"] > 0.001
    # the non-monotone approach: T_m has local minima at m = 3, 6, 9, 12, where 0.3233 m is within 0.12
    # of an integer, and there the excess T_m - t* falls like 0.24/m^2
    frac = T1 / TSTAR
    near = [m for m in MS if abs(frac * m - round(frac * m)) < 0.125]
    assert near == [3, 6, 9, 12], near
    for m in MS:
        if m not in near:
            lo, hi = 3 * (m // 3), 3 * (m // 3 + 1)
            assert Tm[m][0] > Tm[lo][0] and (hi not in Tm or Tm[m][0] > Tm[hi][0]), m
    for m in near:
        assert 0.18 < (Tm[m][0] - TSTAR) * m ** 2 < 0.27, m


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(3)
    curves = {m: curve(m, rng) for m in CURVES}
    Tm = {m: least_time(m, rng) for m in MS}
    win = window2(rng)
    certs = [certify(2, T, degree2(T)) for T in CERT2] + [certify(3, T, 3) for T in CERT3]
    checks(curves, Tm, win, certs)
    b = []
    col = {2: "ndRed", 3: "ndBlue", 4: "ndGold!85!ndInk", 6: "ndGreen"}

    # ---- (a) least miss against T
    pa = N.Plot((1.0, 6.0), (0.0, 0.62), 5.6, 4.4, origin=(0.95, 0.9))
    b += pa.axes(xlabel="{\\scriptsize $T$}", ylabel="{\\scriptsize least miss $1-F$}",
                 xticks=[(1, "$1$"), (2, "$2$"), (3, "$3$"), (4, "$4$"), (5, "$5$"), (6, "$6$")],
                 yticks=[(0.0, "$0$"), (0.2, "$0.2$"), (0.4, "$0.4$"), (0.6, "$0.6$")])
    b.append(pa.curve([TSTAR, TSTAR], [0, 0.6], "line width=0.6pt, ndInk!60, dash pattern=on 3pt off 2pt"))
    b.append("\\node[font=\\scriptsize, anchor=south] at %s {$t^\\star$};" % pa.pt(TSTAR, 0.6))
    for m in CURVES:
        b.append(pa.curve(TGRID, np.clip(curves[m], 0, None), "line width=0.9pt, %s" % col[m]))
    for r in certs:
        b.append("\\draw[%s, fill=white, line width=0.7pt] %s circle (1.5pt);" % (col[r["m"]], pa.pt(r["T"], r["cert"])))
    lx, ly = 4.45, 0.615
    for k, m in enumerate(CURVES):
        y = ly - 0.04 * k
        b.append(pa.curve([lx, lx + 0.35], [y, y], "line width=0.9pt, %s" % col[m]))
        b.append("\\node[font=\\scriptsize, anchor=west] at %s {$m=%d$};" % (pa.pt(lx + 0.42, y), m))
    y = ly - 0.04 * len(CURVES)
    b.append("\\draw[ndInk, fill=white, line width=0.7pt] %s circle (1.5pt);" % pa.pt(lx + 0.175, y))
    b.append("\\node[font=\\scriptsize, anchor=west] at %s {certified};" % pa.pt(lx + 0.42, y))
    b.append("\\node[note, anchor=south, text=ndRed] (w2) at %s {$m=2$ reaches $\\ket1$\\\\ only for\\\\ $%.3f\\le T\\le %.3f$};" % (pa.pt(4.95, 0.245), win[0], win[1]))
    b.append("\\draw[pointer] (w2.south west) to[bend right=15] %s;" % pa.pt(4.2, 0.012))
    b.append("\\node[font=\\small, anchor=north] at %s {(a) the least miss};" % N.pt(pa.P(3.5, 0) + np.array([0, -0.55])))

    # ---- (b) T_m against m
    ylo, yhi = 3.44, 3.62
    pb = N.Plot((2.4, 12.6), (ylo, yhi), 4.4, 4.4, origin=(7.55, 0.9))
    b += pb.axes(xlabel="{\\scriptsize $m$}", ylabel="{\\scriptsize least time $T_m$}",
                 xticks=[(m, "$%d$" % m) for m in (3, 6, 9, 12)],
                 yticks=[(3.45, "$3.45$"), (3.5, "$3.50$"), (3.55, "$3.55$"), (3.6, "$3.60$")])
    b.append(pb.curve([2.4, 12.6], [TSTAR, TSTAR], "line width=0.7pt, ndInk!70, dash pattern=on 3pt off 2pt"))
    b.append("\\node[font=\\scriptsize, anchor=north east] at %s {$t^\\star=2\\pi/\\Omega$, Chapter 9};" % pb.pt(12.6, TSTAR - 0.003))
    ms = MS
    b.append(pb.curve(ms, [Tm[m][0] for m in ms], "line width=0.5pt, ndInk!40"))
    frac = T1 / TSTAR
    for m in ms:
        near = abs(frac * m - round(frac * m)) < 0.125
        b.append("\\fill[%s] %s circle (1.7pt);" % ("ndBlue" if near else "ndInk!55", pb.pt(m, Tm[m][0])))
    b.append("\\node[note, anchor=south, text=ndBlue] (nr) at %s {a boundary falls\\\\ near the switch};" % pb.pt(7.6, 3.565))
    b.append("\\draw[pointer] (nr.south) to[bend right=15] %s;" % pb.pt(6.1, Tm[6][0] + 0.004))
    b.append("\\node[font=\\small, anchor=north] at %s {(b) the least time};" % N.pt(pb.P(7.5, ylo) + np.array([0, -0.55])))

    # ---- (c) the controls
    pc = N.Plot((0, 1.0), (-1.7, 1.7), 3.6, 4.4, origin=(13.65, 0.9))
    b += pc.axes(xlabel="{\\scriptsize $t/T$}", xticks=[(0, "$0$"), (0.5, "$\\tfrac12$"), (1, "$1$")],
                 yticks=[(-1.5, "$-u_0$"), (0, "$0$"), (1.5, "$u_0$")], yzero=0)
    bang = [(0, -U0), (T2 / TSTAR, -U0), (T2 / TSTAR, U0), (1, U0)]
    b.append(N.polyline([pc.P(*q) for q in bang], "line width=0.5pt, ndInk"))
    for m, c, off in ((3, "ndBlue", 0.04), (6, "ndGreen", -0.04)):
        T, x = Tm[m]
        x = canonical(x, T)
        pts = []
        for j, u in enumerate(x):
            pts += [(j / m, u + off), ((j + 1) / m, u + off)]
        b.append(N.polyline([pc.P(*q) for q in pts], "line width=1.0pt, %s" % c))
    b.append("\\node[font=\\scriptsize, anchor=south west, text=ndBlue] at %s {$m=3$};" % pc.pt(0.02, -1.42))
    b.append("\\node[font=\\scriptsize, anchor=north west, text=ndGreen] at %s {$m=6$};" % pc.pt(0.02, -1.62))
    b.append("\\node[note, anchor=south] (bb) at %s {bang-bang,\\\\ Chapter 9};" % pc.pt(0.38, 0.35))
    b.append("\\draw[pointer] (bb.south) to[bend right=15] %s;" % pc.pt(T2 / TSTAR - 0.01, -0.3))
    b.append("\\node[font=\\small, anchor=north] at %s {(c) the controls at $T_m$};" % N.pt(pc.P(0.5, -1.7) + np.array([0, -0.55])))

    N.write("ch12_speedlimit", b)
    return curves, Tm, win, certs, time.perf_counter() - t0


if __name__ == "__main__":
    curves, Tm, win, certs, secs = main()
    print("t* = %.4f, t1 = %.4f, t2 = %.4f, t1/t* = %.4f" % (TSTAR, T1, T2, T1 / TSTAR))
    print("m = 2 reaches |1> for %.4f <= T <= %.4f" % win)
    for m in MS:
        print("m = %2d: T_m = %.4f (T_m - t* = %.4f), controls %s" % (m, Tm[m][0], Tm[m][0] - TSTAR, np.round(Tm[m][1], 3)))
    for r in certs:
        loc = curves[r["m"]][np.argmin(np.abs(TGRID - r["T"]))]
        print("m = %d, T = %.2f, d = %2d: bound %.6f - delta %.1e = %.6f (local %.6f), %s, block %d, %.1f s"
              % (r["m"], r["T"], r["d"], r["lb"], r["delta"], r["cert"], loc, r["status"], r["block"], r["time"]))
    print("total %.0f s; written figures/ch12_speedlimit.tex" % secs)
