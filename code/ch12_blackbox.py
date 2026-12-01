"""ch12_blackbox.py -- derivative-free against gradient-based optimisation.

The task of Figure ch12_parametrise: the driven qubit of Chapter 4,
H = -(omega/2) sigma_z + (u/2) sigma_x with omega = 1, is to perform the
Hadamard gate in the time T = 2.5, judged by the phase-invariant infidelity
1 - |Tr(V^dagger U(T))|^2/4.  The control is piecewise constant on N equal
slices, N = 2, 4, 8, ..., 128, started from u_n ~ N(0, 1).  Three optimisers
(scipy.optimize):
    COBYLA          Powell's derivative-free method, which fits a linear model
                    to N + 1 values of the infidelity and minimises it in a
                    trust region that shrinks from rhobeg = 0.5 to tol = 1e-12;
    BFGS, FD        BFGS with gradients by forward differences;
    BFGS, GRAPE     BFGS with the exact GRAPE gradient (code/ch12_parametrise.py),
                    one forward and one backward sweep per gradient.
The cost is counted in propagations, sweeps through the N slices: one for each
value of the infidelity, two for a value with its GRAPE gradient.  A run
succeeds when the infidelity first falls below 1e-6.

(a) Propagations to success against N, on logarithmic scales: the median of 5
    starts, with the range.  N = 2 slices cannot perform the gate (least
    infidelity 1.1e-2, Figure ch12_parametrise), and no method gets below 1e-3
    there.  For N >= 4 every run succeeds.  COBYLA needs at least the N + 1
    values of its first model, and in fact about N^0.6 propagations (fitted over
    N >= 8): the gate has only three effective directions, which the linear
    models find quickly.  Forward differences need about N^1.14, the GRAPE
    gradient about N^0.17.  At N = 4 differences are the cheaper of the two
    methods that see only values; from N = 8 on COBYLA is, by a factor of 6 at
    N = 128.  GRAPE is cheapest everywhere, by a factor 3.6 over COBYLA at N = 4
    and 10 at N = 128 (one start of the five took 9433 propagations there).
    Since a propagation itself costs N exponentials, the time grows by a further
    factor N.
(b) The infidelity against propagations for N = 32 (one start, run to the end).
(c) COBYLA as the engine of CRAB, on a basis of few random frequencies: with
    two random frequencies (four coefficients of cosines and sines, the
    frequencies 2 pi (j + r_j)/T, r_j uniform in [-1/2, 1/2], 512 time steps),
    three of four random draws stall in a local optimum (at 1.3e-2, 1.3e-2 and
    1.5e-1); dressing the pulse with one new random frequency each time COBYLA
    stops (dCRAB, 300 evaluations at most per frequency) reaches 1e-6 for all
    four draws, after 6 to 19 frequencies and 700 to 2300 evaluations.
Writes figures/ch12_blackbox.tex.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
import needham as N
import ch12_parametrise as P

T = P.T_LONG
THR = 1e-6
NS = [2, 4, 8, 16, 32, 64, 128]
METHODS = ["cobyla", "fd", "grape"]
COL = {"cobyla": "ndGreen", "fd": "ndGold", "grape": "ndBlue", "crab": "ndRed"}
LABEL = {"cobyla": "COBYLA", "fd": "BFGS, differences", "grape": "BFGS, GRAPE gradient"}
MF = 512


class Reached(Exception):
    pass


class Counter:
    """Counts propagations and records the infidelity after each of them."""

    def __init__(self, n, stop):
        self.dt, self.stop, self.props, self.hit, self.trace = T / n, stop, 0, None, []

    def record(self, v):
        self.trace.append((self.props, v))
        if self.hit is None and v < THR:
            self.hit = self.props
            if self.stop:
                raise Reached

    def f(self, u):
        self.props += 1
        v = 1 - P.fid_grad(u, self.dt)[0]
        self.record(v)
        return v

    def fg(self, u):
        self.props += 2
        F, g, _ = P.fid_grad(u, self.dt)
        self.record(1 - F)
        return 1 - F, -g


def run(method, n, seed, stop=True):
    """One start; COBYLA runs to its own end (an exception cannot leave its Fortran callback cleanly)."""
    c = Counter(n, stop and method != "cobyla")
    u0 = np.random.default_rng(seed).normal(size=n)
    try:
        if method == "cobyla":
            minimize(c.f, u0, method="COBYLA", options=dict(rhobeg=0.5, tol=1e-12, maxiter=40000))
        elif method == "fd":
            minimize(c.f, u0, method="BFGS", options=dict(gtol=1e-9, maxiter=10 ** 6))
        else:
            minimize(c.fg, u0, jac=True, method="BFGS", options=dict(gtol=1e-12, maxiter=10 ** 5))
    except Reached:
        pass
    return c


def crab(k, rng, base, budget):
    """COBYLA on k random frequencies added to the pulse base; returns the new pulse and the trace."""
    t = (np.arange(MF) + 0.5) * T / MF
    om = 2 * np.pi * (np.arange(1, k + 1) + rng.uniform(-0.5, 0.5, k)) / T
    B = np.hstack([np.cos(np.outer(t, om)), np.sin(np.outer(t, om))])
    trace = []

    def f(c):
        v = 1 - P.fid_grad(base + B @ np.asarray(c, float), T / MF)[0]
        trace.append(v)
        return v
    r = minimize(f, 0.1 * rng.normal(size=2 * k), method="COBYLA",
                 options=dict(rhobeg=0.5, tol=1e-12, maxiter=budget))
    return base + B @ r.x, trace


def dcrab(seed, budget=300, supers=30):
    base, trace, starts = np.zeros(MF), [], []
    for it in range(supers):
        starts.append(len(trace))
        base, tr = crab(1, np.random.default_rng(100 * seed + it), base, budget)
        trace += tr
        if min(tr) < THR:
            break
    return np.array(trace), starts


def compute():
    res = {"hit": {}, "best": {}}
    for n in NS:
        for m in METHODS:
            cs = [run(m, n, s) for s in range(5)]
            res["hit"][m, n] = [c.hit for c in cs]
            res["best"][m, n] = [min(v for _, v in c.trace) for c in cs]
    res["trace"] = {m: np.array(run(m, 32, 0, stop=False).trace) for m in METHODS}
    res["crab"] = [np.array(crab(2, np.random.default_rng(s), np.zeros(MF), 4000)[1]) for s in range(4)]
    res["dcrab"] = [dcrab(s) for s in range(4)]
    return res


def slope(res, m):
    ns = [n for n in NS if n >= 8]
    return np.polyfit(np.log(ns), np.log([np.median(res["hit"][m, n]) for n in ns]), 1)[0]


def checks(res):
    for m in METHODS:
        assert all(h is None for h in res["hit"][m, 2]) and min(res["best"][m, 2]) > 1e-3
        for n in NS[1:]:
            assert all(h is not None for h in res["hit"][m, n]), (m, n)
    md = {(m, n): np.median(res["hit"][m, n]) for m in METHODS for n in NS[1:]}
    for n in NS[1:]:
        assert md["grape", n] < min(md["cobyla", n], md["fd", n]), n
        assert min(res["hit"]["cobyla", n]) >= n + 1                 # the first linear model needs n + 1 values
        if n >= 8:
            assert md["cobyla", n] < md["fd", n], n
    assert md["fd", 4] < md["cobyla", 4]
    s = {m: slope(res, m) for m in METHODS}
    assert 0.4 < s["cobyla"] < 0.9 and 0.9 < s["fd"] < 1.3 and s["grape"] < 0.3, s
    r = {n: md["cobyla", n] / md["grape", n] for n in (4, 128)}
    assert 2.5 < r[4] < 5 and 6 < r[128] < 15 and 4 < md["fd", 128] / md["cobyla", 128] < 9, r
    final = [min(tr) for tr in res["crab"]]
    assert sum(v > 1e-3 for v in final) == 3 and min(final) < THR, final
    for tr, st in res["dcrab"]:
        assert tr.min() < THR and len(st) <= 30
    for m in METHODS:                                             # the traces end below the threshold
        assert res["trace"][m][:, 1].min() < THR
    return s, r[4], r[128]


def lg(v):
    return np.log10(np.maximum(v, 1e-16))


def thin(x, y, n=240, log=False):
    """At most n points of a staircase curve, evenly spaced in x (or in log x), keeping its corners' values."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    grid = np.logspace(np.log10(x[0]), np.log10(x[-1]), n) if log else np.linspace(x[0], x[-1], n)
    idx = np.unique(np.clip(np.searchsorted(x, grid, side="right") - 1, 0, len(x) - 1))
    return x[idx], y[idx]


def main():
    res = compute()
    s, r4, r128 = checks(res)
    figure(res, s)
    return res, s, r4, r128


def figure(res, s):
    b = []
    # ---- (a) propagations to success against N
    pa = N.Plot((np.log2(2) - 0.3, np.log2(128) + 0.3), (1, 4.6), 4.2, 3.2, origin=(1.0, 0.9))
    b += pa.axes(xlabel="{\\scriptsize $N$}", ylabel="{\\scriptsize propagations to $10^{-6}$}",
                 xticks=[(np.log2(n), "$%d$" % n) for n in NS],
                 yticks=[(v, "$10^{%d}$" % v) for v in (1, 2, 3, 4)])
    for m in METHODS:
        ns = NS[1:]
        med = [np.log10(np.median(res["hit"][m, n])) for n in ns]
        b.append(pa.curve([np.log2(n) for n in ns], med, "line width=0.9pt, %s" % COL[m]))
        for n, v in zip(ns, med):
            lo, hi = np.log10(min(res["hit"][m, n])), np.log10(max(res["hit"][m, n]))
            b.append("\\draw[%s, line width=0.5pt] %s -- %s;" % (COL[m], pa.pt(np.log2(n), lo), pa.pt(np.log2(n), hi)))
            b.append("\\fill[%s] %s circle (1.3pt);" % (COL[m], pa.pt(np.log2(n), v)))
    b.append("\\node[note, anchor=south, text=ndInk] (x) at %s {$\\times$};" % pa.pt(1, 4.25))
    b.append("\\node[note, anchor=west] at %s {$N=2$: the gate\\\\ is out of reach};" % pa.pt(1.25, 4.25))
    n_lab = {"cobyla": (6.1, 2.15), "fd": (5.0, 3.35), "grape": (5.3, 1.25)}
    for m in METHODS:
        b.append("\\node[note, text=%s] at %s {$\\propto N^{%.1f}$};" % (COL[m], pa.pt(*n_lab[m]), s[m]))
    b.append("\\node[font=\\small, anchor=north] at (%.3f,%.3f) {(a) the cost of reaching $10^{-6}$};" % (pa.o[0] + 2.1, 0.0))
    # ---- (b) traces at N = 32
    pb = N.Plot((0, 4.0), (-16, 0), 3.6, 3.2, origin=(6.6, 0.9))
    b += pb.axes(xlabel="{\\scriptsize propagations}", ylabel="{\\scriptsize infidelity}",
                 xticks=[(v, "$10^{%d}$" % v) for v in (0, 1, 2, 3)],
                 yticks=[(v, "$10^{%d}$" % v) for v in (-15, -10, -5, 0)])
    b.append("\\draw[dashedink] %s -- %s;" % (pb.pt(0, -6), pb.pt(4.0, -6)))
    for m in METHODS:
        tr = res["trace"][m]
        xs, ys = thin(tr[:, 0], np.minimum.accumulate(tr[:, 1]), log=True)
        b.append(pb.curve(np.log10(xs), np.clip(lg(ys), -16, 0), "line width=0.8pt, %s" % COL[m]))
    b.append("\\node[note, anchor=west] at %s {$10^{-6}$};" % pb.pt(0.05, -5.3))
    b.append("\\node[font=\\small, anchor=north] at (%.3f,%.3f) {(b) the course of a run, $N=32$};" % (pb.o[0] + 1.8, 0.0))
    # ---- (c) CRAB and dCRAB
    pc = N.Plot((0, 2500), (-9, 0), 3.4, 3.2, origin=(12.85, 0.9))
    b += pc.axes(xlabel="{\\scriptsize evaluations}", ylabel="{\\scriptsize infidelity}",
                 xticks=[(0, "$0$"), (1000, "$1000$"), (2000, "$2000$")],
                 yticks=[(v, "$10^{%d}$" % v) for v in (-8, -6, -4, -2, 0)])
    b.append("\\draw[dashedink] %s -- %s;" % (pc.pt(0, -6), pc.pt(2500, -6)))
    for tr in res["crab"]:
        xs, ys = thin(np.arange(1, len(tr) + 1), np.minimum.accumulate(tr))
        b.append(pc.curve(xs, np.clip(lg(ys), -9, 0), "line width=0.8pt, ndRed"))
    for tr, st in res["dcrab"]:
        xs, ys = thin(np.arange(1, len(tr) + 1), np.minimum.accumulate(tr))
        b.append(pc.curve(xs, np.clip(lg(ys), -9, 0), "line width=0.8pt, ndInk!75"))
    stall = max((tr for tr in res["crab"] if tr.min() > 1e-3), key=len)
    b.append("\\node[note, anchor=west, text=ndRed] at %s {three of four stall};"
             % pc.pt(len(stall) + 40, lg(stall.min())))
    b.append("\\node[note, anchor=west, text=ndInk] at %s {all four\\\\ reach $10^{-6}$};" % pc.pt(1900, -7.2))
    for i, (col, lab) in enumerate((("ndRed", "CRAB"), ("ndInk!75", "dCRAB"))):
        x0 = 14.3 + 1.6 * i
        b.append("\\draw[line width=0.8pt, %s] (%.2f,4.45) -- (%.2f,4.45) node[right, font=\\scriptsize] {%s};"
                 % (col, x0, x0 + 0.4, lab))
    b.append("\\node[font=\\small, anchor=north] at (%.3f,%.3f) {(c) COBYLA in CRAB and dCRAB};" % (pc.o[0] + 1.7, 0.0))
    # ---- the key
    y0 = 4.95
    for i, m in enumerate(METHODS):
        x0 = 3.0 + 4.6 * i
        b.append("\\draw[line width=0.9pt, %s] (%.2f,%.2f) -- (%.2f,%.2f) node[right, font=\\scriptsize] {%s};"
                 % (COL[m], x0, y0, x0 + 0.45, y0, LABEL[m]))
    N.write("ch12_blackbox", b)


if __name__ == "__main__":
    res, s, r4, r128 = main()
    for m in METHODS:
        print("%-6s" % m, " ".join("N=%d:%s" % (n, res["hit"][m, n]) for n in NS))
    print("slopes", {m: round(v, 2) for m, v in s.items()}, "ratio COBYLA/GRAPE at N=4: %.1f, N=128: %.1f" % (r4, r128))
    print("CRAB best", ["%.1e" % tr.min() for tr in res["crab"]])
    print("dCRAB", [(len(st), len(tr), "%.1e" % tr.min()) for tr, st in res["dcrab"]])
    print("written figures/ch12_blackbox.tex")
