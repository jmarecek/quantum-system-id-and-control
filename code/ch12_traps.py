"""ch12_traps.py -- the trap of Pechen and Tannor, solved globally.

Requires pysparsepmi (https://github.com/jmarecek/pysparsepmi) and cvxpy with
the SCS solver.  If the package is not installed, set PYSPARSEPMI_PATH to a
clone of the repository.

The three-level problem of Pechen and Tannor (2011) in the form of the
notebook accompanying Bondar et al. (QControlPolyOpt,
Three_level_system_with_trap--piecewise_constant.ipynb): the drift
H0 = diag(1, 1.1, 1.2), the control V coupling |1> with |3> and |3> with |2>
(v13 = v31 = v23 = v32 = 1), the observable O = diag(0.1, 1, 0), the initial
state |1>, a constant control lambda over the time T = 0.5, and the objective
    J(lambda) = <psi(T)| O |psi(T)>,   psi(T) = exp(-i T (H0 + lambda V)) |1>.
The intermediate level |3> carries O = 0, so that a weak control first moves
population there and J falls below its value 0.1 at lambda = 0: lambda = 0 is
a local maximum (J'' = -0.05), a trap, whose basin is |lambda| < 0.866, where J
has its minima 0.0909.  The global maxima are at lambda = +-4.4428, with
J = 0.99956.  J is even in lambda, since conjugation by diag(1, 1, -1) fixes
H0, O and |1> and changes the sign of V.  We search |lambda| <= L = 6.

The polynomial model.  Since a multiple of the identity only changes the global
phase, the drift is shifted to H0 - 1.1 I = diag(-0.1, 0, 0.1).  With
lambda = L x, x in [-1, 1], the generator -i T (H0 + lambda V) = alpha B(x) has
||B(x)|| <= 1 for alpha = T (||H0 - 1.1 I|| + L ||V||) = 4.293, and
    exp(alpha B) = J_0(alpha) I + 2 sum_{k>=1} J_k(alpha) C_k(B),
    C_0 = I, C_1 = B, C_{k+1} = 2 B C_k + C_{k-1}
(the Jacobi-Anger expansion: on an eigenvector with B = i mu, C_k = i^k T_k(mu));
truncated at the order p it is a matrix polynomial of degree p in x, and J is
approximated by a polynomial P_p of degree 2p.  The recurrence with the minus
sign, that of the Chebyshev polynomials T_k(B) themselves, does not converge
for anti-Hermitian B (checked below).  The Taylor polynomial of the same order
is far worse, its error being largest at the ends of the interval.

  max |P_p - J| over |lambda| <= 6:  p = 4: 0.22, 6: 0.022, 10: 5.6e-5, 14: 2.8e-8
  Taylor, p = 10: 0.046

(a) J (grey band) and the Chebyshev models of the orders 4, 6 and 10 (gold,
    red, blue dashed), with the Taylor model of the order 10 (green dotted).
(b) The global maximum of each model P_p, p = 4, 6, ..., 14, certified by the
    moment relaxation of pysparsepmi.sos_lower_bound (applied to -P_p, with
    1 - x^2 >= 0, at the lowest order p, every SCS status 'optimal'), and its
    distance from the true maximum 0.99956, against p, beside the uniform
    error of the model, which bounds it.  (An odd order adds almost nothing:
    the error of P_{2q+1} is within 1% of that of P_{2q}, so only even p are
    drawn; all p from 4 to 14 are certified.)  For every p >= 5 the moment matrix
    is flat of rank two, and its two atoms, +-lambda*, are global maximisers;
    for p >= 10 they lie within 3e-3 of +-4.4428 and J at them is within
    1e-5 of its maximum.  At the order p + 1 the bound is the same.
(c) J with every real critical point of P_10, the roots of P_10' in
    [-1, 1] (numpy.roots), which is what homotopy continuation returns for
    the first-order conditions: the trap at 0, the minima at +-0.866 and the
    global maxima.  Gradient ascent started at lambda = 0.8, inside the basin
    of the trap, climbs back to 0 (dots); started at 1.0 it reaches 4.44.
Writes figures/ch12_traps.tex.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize_scalar
from scipy.special import jv

try:
    import pysparsepmi as psp
except ImportError:
    sys.path.insert(0, os.environ.get("PYSPARSEPMI_PATH", ""))
    import pysparsepmi as psp

import needham as N

H0 = np.diag([1.0, 1.1, 1.2])
V = np.array([[0, 0, 1], [0, 0, 1], [1, 1, 0]], dtype=float)
O = np.diag([0.1, 1.0, 0.0])
T, L = 0.5, 6.0
E1 = np.array([1, 0, 0], dtype=complex)
HS = H0 - 1.1 * np.eye(3)                       # the same J: a global phase
ALPHA = T * (np.linalg.norm(HS, 2) + L * np.linalg.norm(V, 2))
BX = [-1j * T * HS / ALPHA, -1j * T * L * V / ALPHA]    # B(x) = B0 + x B1
AX = [-1j * T * HS, -1j * T * L * V]                     # the generator, for Taylor
PS = list(range(4, 15))
X = psp.polyvar(1)[0]


def J(lam):
    psi = expm(-1j * T * (H0 + lam * V)) @ E1
    return float(np.real(np.vdot(psi, O @ psi)))


def dJ(lam, h=1e-5):
    return (J(lam + h) - J(lam - h)) / (2 * h)


# ---- matrix polynomials in x: lists of 3 x 3 coefficient matrices
def mul(P, Q):
    R = [np.zeros((3, 3), complex) for _ in range(len(P) + len(Q) - 1)]
    for i, a in enumerate(P):
        for j, b in enumerate(Q):
            R[i + j] = R[i + j] + a @ b
    return R


def add(P, Q, c=1.0):
    R = [np.zeros((3, 3), complex) for _ in range(max(len(P), len(Q)))]
    for i, a in enumerate(P):
        R[i] = R[i] + a
    for i, b in enumerate(Q):
        R[i] = R[i] + c * b
    return R


def chebyshev(p, sign=+1):
    """exp(alpha B(x)) to the order p; sign=-1 is the (wrong) recurrence of T_k(B)."""
    I = [np.eye(3, dtype=complex)]
    U = add([jv(0, ALPHA) * I[0]], [2 * jv(1, ALPHA) * m for m in BX])
    Cm, Ck = I, BX
    for k in range(2, p + 1):
        Cn = add([2 * m for m in mul(BX, Ck)], Cm, c=sign)
        U = add(U, [2 * jv(k, ALPHA) * m for m in Cn])
        Cm, Ck = Ck, Cn
    return U


def taylor(p):
    U = term = [np.eye(3, dtype=complex)]
    for k in range(1, p + 1):
        term = [m / k for m in mul(AX, term)]
        U = add(U, term)
    return U


def model(U):
    """Coefficients (ascending, in x) of <psi|O|psi> for psi = U(x)|1>."""
    psi = [m @ E1 for m in U]
    c = np.zeros(2 * len(psi) - 1)
    for i, a in enumerate(psi):
        for j, b in enumerate(psi):
            c[i + j] += np.real(np.vdot(a, O @ b))
    return c


def evaluate(c, lam):
    return np.polyval(c[::-1], np.asarray(lam) / L)


def certify(c, extra=0):
    """Certified max of the model over [-1, 1], its atoms (as lambda) and the SCS status."""
    f = psp.Polynomial(1, {(j,): float(-c[j]) for j in range(len(c)) if c[j] != 0})
    d = (len(c) - 1 + 1) // 2 + extra
    res = psp.sos_lower_bound(f, ineqs=[1 - X * X], order=d, solver="SCS", eps=1e-10, max_iters=400000)
    try:
        at = np.sort(L * res.atoms()[:, 0])
    except ValueError:
        at = None
    return -res.value, at, res.status


def critical_points(c):
    """Real roots of the derivative of the model in [-1, 1], as lambda, with second derivatives."""
    d1 = np.polynomial.polynomial.polyder(c)
    d2 = np.polynomial.polynomial.polyder(d1)
    r = np.polynomial.polynomial.polyroots(d1)
    r = np.unique(np.round(r[(np.abs(r.imag) < 1e-7) & (np.abs(r.real) <= 1)].real, 9))
    return L * r, np.polynomial.polynomial.polyval(r, d2)


def ascent(lam, steps=200, eta=8.0):
    """Gradient ascent with an Armijo backtracking line search: every step increases J."""
    path = [lam]
    for _ in range(steps):
        g, t = dJ(lam), eta
        while J(lam + t * g) < J(lam) + 0.5 * t * g * g and t > 1e-12:
            t /= 2
        lam = lam + t * g
        path.append(lam)
    return np.array(path)


def exact_extrema():
    mx = minimize_scalar(lambda l: -J(l), bounds=(4, 5), method="bounded", options={"xatol": 1e-12})
    mn = minimize_scalar(J, bounds=(0.5, 3.5), method="bounded", options={"xatol": 1e-12})
    return mx.x, -mx.fun, mn.x, mn.fun


def compute():
    grid = np.linspace(-L, L, 1201)
    Jg = np.array([J(l) for l in grid])
    models = {p: model(chebyshev(p)) for p in PS}
    wrong = {p: model(chebyshev(p, sign=-1)) for p in (6, 10, 14)}
    tay = model(taylor(10))
    cert = {p: certify(models[p]) for p in PS}
    cert_up = certify(models[10], extra=1)
    lmax, Jmax, lmin, Jmin = exact_extrema()
    crit = critical_points(models[10])
    paths = {0.8: ascent(0.8), 1.0: ascent(1.0)}
    return dict(grid=grid, Jg=Jg, models=models, wrong=wrong, tay=tay, cert=cert, cert_up=cert_up,
                lmax=lmax, Jmax=Jmax, lmin=lmin, Jmin=Jmin, crit=crit, paths=paths)


def uniform_error(r, c):
    return np.abs(evaluate(c, r["grid"]) - r["Jg"]).max()


def checks(r):
    # the model and its symmetry
    assert abs(J(0) - 0.1) < 1e-12 and abs(J(1.7) - J(-1.7)) < 1e-12
    S = np.diag([1, 1, -1])
    assert np.allclose(S @ H0 @ S, H0) and np.allclose(S @ V @ S, -V) and np.allclose(S @ O @ S, O)
    assert (J(1e-3) - 2 * J(0) + J(-1e-3)) / 1e-6 < -0.04                  # lambda = 0 is a local maximum
    assert abs(r["lmax"] - 4.4428) < 1e-3 and abs(r["Jmax"] - 0.99956) < 1e-5
    assert abs(r["lmin"] - 0.866) < 1e-3 and abs(r["Jmin"] - 0.0909) < 1e-4
    assert r["Jg"].max() <= r["Jmax"] + 1e-9 and abs(ALPHA - 4.2926) < 1e-3
    # the polynomial models
    errs = {p: uniform_error(r, r["models"][p]) for p in PS}
    assert errs[4] > 0.1 and 0.01 < errs[6] < 0.05 and errs[10] < 1e-4 and errs[14] < 1e-7
    assert all(errs[p + 1] < errs[p] for p in PS[:-1])
    assert all(errs[p + 1] > 0.99 * errs[p] for p in PS[:-1] if p % 2 == 0)   # odd orders add little
    assert all(uniform_error(r, r["wrong"][p]) > 0.5 for p in r["wrong"])     # the minus sign does not converge
    assert 0.02 < uniform_error(r, r["tay"]) < 0.1
    # the Bessel tail bounds the error of the matrix exponential, uniformly in x
    for p in (6, 10):
        tail = 2 * sum(abs(jv(k, ALPHA)) for k in range(p + 1, 60))
        U = chebyshev(p)
        for x in np.linspace(-1, 1, 21):
            Ux = sum(m * x ** k for k, m in enumerate(U))
            assert np.linalg.norm(Ux - expm(-1j * T * (HS + L * x * V)), 2) <= tail + 1e-12
    # certified maxima and atoms
    for p in PS:
        val, at, st = r["cert"][p]
        assert st == "optimal", (p, st)
        grid_max = evaluate(r["models"][p], r["grid"]).max()
        assert val >= grid_max - 1e-6 and val <= grid_max + 1e-4, (p, val, grid_max)   # a valid, tight bound
        assert abs(val - r["Jmax"]) <= errs[p] + 1e-6                          # within the model error
        if p >= 5:
            assert at is not None and len(at) == 2 and abs(at[0] + at[1]) < 1e-4, (p, at)
            assert abs(evaluate(r["models"][p], at[1]) - val) < 1e-5          # the atoms attain the bound
        if p >= 10:
            assert abs(at[1] - r["lmax"]) < 3e-3 and r["Jmax"] - J(at[1]) < 1e-5
    val, at, st = r["cert_up"]
    assert st == "optimal" and abs(val - r["cert"][10][0]) < 1e-6           # order p + 1: the same bound
    # every critical point of P_10
    lam, d2 = r["crit"]
    assert len(lam) == 5
    assert np.allclose(lam, [-r["lmax"], -r["lmin"], 0, r["lmin"], r["lmax"]], atol=5e-3)
    assert d2[2] < 0 and d2[1] > 0 and d2[3] > 0 and d2[0] < 0 and d2[4] < 0
    # gradient ascent
    assert abs(r["paths"][0.8][-1]) < 1e-3 and abs(r["paths"][1.0][-1] - r["lmax"]) < 1e-3


def clipped(P, xs, ys, style, ylim):
    """Polyline of the parts of a curve that lie inside ylim."""
    out, seg = [], []
    for x, y in zip(xs, ys):
        if ylim[0] <= y <= ylim[1]:
            seg.append(P.P(x, y))
        else:
            if len(seg) > 1:
                out.append(N.polyline(seg, style))
            seg = []
    if len(seg) > 1:
        out.append(N.polyline(seg, style))
    return out


def main():
    r = compute()
    checks(r)
    b = []
    grid = r["grid"]
    gold, red, blue, green = "ndGold!90!ndInk", "ndRed", "ndBlue", "ndGreen"

    # ---- (a) the objective and its polynomial models
    ylim = (-0.25, 1.2)
    pa = N.Plot((-L, L), ylim, 5.0, 3.6, origin=(0.9, 0.9))
    b += pa.axes(xlabel="{\\scriptsize $\\lambda$}", ylabel="{\\scriptsize $\\langle O\\rangle$}",
                 xticks=[(-6, "$-6$"), (-3, "$-3$"), (0, "$0$"), (3, "$3$"), (6, "$6$")],
                 yticks=[(0, "$0$"), (0.5, "$0.5$"), (1, "$1$")])
    b.append(pa.curve(grid, r["Jg"], "line width=2.6pt, ndInk!22"))
    b += clipped(pa, grid, evaluate(r["tay"], grid), "line width=0.8pt, %s, dash pattern=on 1pt off 1.5pt" % green, ylim)
    b += clipped(pa, grid, evaluate(r["models"][4], grid), "line width=0.7pt, %s" % gold, ylim)
    b += clipped(pa, grid, evaluate(r["models"][6], grid), "line width=0.7pt, %s" % red, ylim)
    b += clipped(pa, grid, evaluate(r["models"][10], grid), "line width=0.8pt, %s, dash pattern=on 3pt off 2pt" % blue, ylim)
    b.append("\\node[note, anchor=north, text=%s] (s4) at %s {$p=4$};" % (gold, pa.pt(-1.6, -0.02)))
    b.append("\\draw[pointer] (s4.east) to[bend right=25] %s;" % pa.pt(-0.6, evaluate(r["models"][4], -0.6) - 0.01))
    b.append("\\node[note, anchor=south, text=%s] (s6) at %s {$p=6$};" % (red, pa.pt(-2.6, 0.62)))
    b.append("\\draw[pointer] (s6.south) -- %s;" % pa.pt(-2.25, evaluate(r["models"][6], -2.25)))
    b.append("\\node[note, anchor=south, text=%s] (s10) at %s {$p=10$, on $\\langle O\\rangle$ (grey)};" % (blue, pa.pt(1.0, 1.02)))
    b.append("\\draw[pointer] (s10.south) to[bend right=15] %s;" % pa.pt(3.2, J(3.2)))
    b.append("\\node[note, anchor=north, text=%s] (ty) at %s {Taylor,\\\\ $p=10$};" % (green, pa.pt(4.6, 0.45)))
    b.append("\\draw[pointer] (ty.north east) to[bend right=25] %s;" % pa.pt(5.85, evaluate(r["tay"], 5.85)))
    b.append("\\node[font=\\small, anchor=north] at %s {(a) $\\langle O\\rangle$ and its polynomial models};"
             % N.pt(pa.P(0, ylim[0]) + np.array([0, -0.55])))

    # ---- (b) certified maxima against the order
    pb = N.Plot((3.5, 14.5), (-9, 0), 4.2, 3.6, origin=(7.25, 0.9))
    b += pb.axes(xlabel="{\\scriptsize $p$}", ylabel="{\\scriptsize error}",
                 xticks=[(4, "$4$"), (6, "$6$"), (8, "$8$"), (10, "$10$"), (12, "$12$"), (14, "$14$")],
                 yticks=[(-8, "$10^{-8}$"), (-6, "$10^{-6}$"), (-4, "$10^{-4}$"), (-2, "$10^{-2}$"), (0, "$1$")])
    PE = [p for p in PS if p % 2 == 0]
    errs = [np.log10(uniform_error(r, r["models"][p])) for p in PE]
    b.append(pb.curve(PE, errs, "line width=0.8pt, ndInk!55"))
    for p, e in zip(PE, errs):
        b.append("\\fill[ndInk!55] %s circle (1.1pt);" % pb.pt(p, e))
    gaps = [np.log10(max(abs(r["cert"][p][0] - r["Jmax"]), 1e-12)) for p in PE]
    b.append(pb.curve(PE, gaps, "line width=0.9pt, %s" % blue))
    for p, g in zip(PE, gaps):
        b.append("\\draw[%s, line width=0.8pt, fill=white] %s circle (1.7pt);" % (blue, pb.pt(p, g)))
    b.append("\\node[note, anchor=south west] (ue) at %s {uniform error\\\\ of the model};" % pb.pt(8.6, -2.6))
    b.append("\\draw[pointer] (ue.west) to[bend right=20] %s;" % pb.pt(8.05, errs[PE.index(8)]))
    b.append("\\node[note, anchor=north east, text=%s] (cm) at %s {certified maximum,\\\\ minus the true one};"
             % (blue, pb.pt(10.6, -6.2)))
    b.append("\\draw[pointer] (cm.north) to[bend left=20] %s;" % pb.pt(9.95, gaps[PE.index(10)] - 0.15))
    b.append("\\node[font=\\small, anchor=north] at %s {(b) the certified maximum};"
             % N.pt(pb.P(9, -9) + np.array([0, -0.55])))

    # ---- (c) every extremum, and the trap
    ylim = (0, 1.08)
    pc = N.Plot((-L, L), ylim, 5.0, 3.6, origin=(12.75, 0.9))
    b.append("\\fill[ndRose!55] %s rectangle %s;" % (pc.pt(-r["lmin"], 0), pc.pt(r["lmin"], 1.08)))
    b += pc.axes(xlabel="{\\scriptsize $\\lambda$}", ylabel="{\\scriptsize $\\langle O\\rangle$}",
                 xticks=[(-6, "$-6$"), (-3, "$-3$"), (0, "$0$"), (3, "$3$"), (6, "$6$")],
                 yticks=[(0, "$0$"), (0.5, "$0.5$"), (1, "$1$")])
    b.append(pc.curve(grid, r["Jg"], "ink"))
    lam, d2 = r["crit"]
    for l, s in zip(lam, d2):
        p = pc.P(l, J(l))
        if abs(l) < 1e-6:
            b.append("\\draw[ndRed, line width=1.1pt] (%.3f,%.3f) -- (%.3f,%.3f) (%.3f,%.3f) -- (%.3f,%.3f);"
                     % (p[0] - 0.08, p[1] - 0.08, p[0] + 0.08, p[1] + 0.08, p[0] - 0.08, p[1] + 0.08, p[0] + 0.08, p[1] - 0.08))
        elif s < 0:
            b.append("\\fill[%s] %s circle (1.9pt);" % (blue, N.pt(p)))
            b.append("\\draw[%s, line width=0.6pt] %s circle (3.6pt);" % (blue, N.pt(p)))
        else:
            b.append("\\draw[ndInk, line width=0.8pt, fill=white] %s circle (1.7pt);" % N.pt(p))
    path = r["paths"][0.8][:14]
    for l in path:
        b.append("\\fill[%s] %s circle (0.8pt);" % (gold, pc.pt(l, J(l) + 0.05)))
    b.append("\\node[note, anchor=west, text=%s] (ga) at %s {ascent\\ from $0.8$};" % (gold, pc.pt(1.3, 0.3)))
    b.append("\\draw[pointer] (ga.west) to[bend left=20] %s;" % pc.pt(0.75, J(0.75) + 0.07))
    b.append("\\node[note, anchor=south, text=ndRed] (tr) at %s {the trap, and\\\\ its basin};" % pc.pt(-2.8, 0.42))
    b.append("\\draw[pointer] (tr.south) to[bend right=20] %s;" % pc.pt(-0.15, 0.12))
    b.append("\\node[note, anchor=south, text=%s] (gm) at %s {global maxima:\\\\ the atoms of (b)};" % (blue, pc.pt(0.0, 0.62)))
    b.append("\\draw[pointer] (gm.east) to[bend left=15] %s;" % pc.pt(r["lmax"] - 0.25, r["Jmax"] - 0.04))
    b.append("\\node[font=\\small, anchor=north] at %s {(c) every extremum of $P_{10}$};"
             % N.pt(pc.P(0, 0) + np.array([0, -0.55])))
    N.write("ch12_traps", b)
    return r


if __name__ == "__main__":
    r = main()
    for p in PS:
        val, at, st = r["cert"][p]
        print("p=%2d  uniform error %.2e  certified max %.6f (%s)  atoms %s" % (
            p, uniform_error(r, r["models"][p]), val, st, None if at is None else np.round(at, 4)))
    print("true max %.6f at +-%.4f; trap basin |lambda| < %.4f, minimum %.4f; alpha %.4f"
          % (r["Jmax"], r["lmax"], r["lmin"], r["Jmin"], ALPHA))
    print("Taylor p=10 uniform error %.2e; minus-sign recurrence errors %s" % (
        uniform_error(r, r["tay"]), {p: round(uniform_error(r, c), 3) for p, c in r["wrong"].items()}))
    print("critical points of P_10:", np.round(r["crit"][0], 4))
    print("written figures/ch12_traps.tex")
