"""ch10_wiggles.py -- uniform convergence is not convergence of the velocities.

The plane curves
    gamma_j(t) = (t, sin(2 pi j t)/(2 pi j)),   0 <= t <= 1,
run from (0, 0) to (1, 0) and wiggle about the segment gamma(t) = (t, 0), with
the velocities (1, cos 2 pi j t).  Read as a control problem with
gamma' = u, they are the trajectories of a control whose second component
oscillates ever faster.
  * They converge uniformly: sup_t |gamma_j(t) - gamma(t)| = 1/(2 pi j).
  * Their velocities do not converge: int |gamma_j' - gamma'|^2 dt = 1/2 for
    every j, so that gamma_j does not converge to gamma in H^1.
  * The velocities converge weakly: int cos(2 pi j t) w(t) dt -> 0 for every
    fixed w, like 1/j^2 for w(t) = t(1 - t).
  * The energies E(gamma_j) = (1/2) int |gamma_j'|^2 dt = 3/4 do not converge to
    E(gamma) = 1/2, but E(gamma) <= liminf E(gamma_j): the energy is lower
    semicontinuous, and can only drop in a uniform limit.
(a) The curves for j = 1, 2, 4 and 8, and their limit.
(b) The second component of the velocity for j = 2 and 8: it does not settle
    down, but its averages over any fixed interval tend to 0.
(c) Against j: the uniform distance falls like 1/j, while the energy and the
    mean-square distance of the velocities stay where they are.
Writes figures/ch10_wiggles.tex.
"""
import numpy as np
from scipy.integrate import quad
import needham as N

JS = (1, 2, 4, 8)
COLS = {1: "ndGold!85!ndInk", 2: "ndGreen", 4: "ndBlue!60", 8: "ndBlue"}


def curve(j, t):
    return np.stack([t, np.sin(2 * np.pi * j * t) / (2 * np.pi * j)], 1)


def energy(j):
    return 0.5 * quad(lambda t: 1 + np.cos(2 * np.pi * j * t) ** 2, 0, 1, limit=400)[0]


def checks():
    ts = np.linspace(0, 1, 200001)
    for j in (1, 2, 4, 8, 64):
        g = curve(j, ts)
        assert np.allclose(g[[0, -1]], [[0, 0], [1, 0]], atol=1e-12)            # same end points
        assert abs(np.max(np.abs(g[:, 1])) - 1 / (2 * np.pi * j)) < 1e-9          # uniform distance
        assert abs(energy(j) - 0.75) < 1e-9                                       # energy 3/4
        l2 = quad(lambda t: np.cos(2 * np.pi * j * t) ** 2, 0, 1, limit=400)[0]
        assert abs(l2 - 0.5) < 1e-9                                               # velocities stay apart
        # weak convergence against w(t) = t(1 - t): the integral is -1/(2 pi^2 j^2)
        wk = quad(lambda t: np.cos(2 * np.pi * j * t) * t * (1 - t), 0, 1, limit=400)[0]
        assert abs(wk + 1 / (2 * np.pi ** 2 * j ** 2)) < 1e-9
        # derivative of the curve is the stated velocity
        v = np.gradient(g[:, 1], ts)
        assert np.max(np.abs(v[1:-1] - np.cos(2 * np.pi * j * ts[1:-1]))) < 1e-3
    assert 0.5 < 0.75                                                             # E(limit) < liminf E(gamma_j)


def main():
    checks()
    b = []
    w, h = 4.5, 3.4
    # ---- (a) the curves
    pa = N.Plot((0, 1), (-0.2, 0.2), w, h, origin=(0.5, 0.6))
    b += pa.axes(xlabel="{\\scriptsize $x$}", ylabel="{\\scriptsize $y$}", xticks=[(0, "$0$"), (1, "$1$")],
                 yticks=[(-0.15, "$-0.15$"), (0.15, "$0.15$")], yzero=0)
    ts = np.linspace(0, 1, 801)
    for j in JS:
        g = curve(j, ts)
        b.append(pa.curve(g[:, 0], g[:, 1], "line width=0.9pt, %s" % COLS[j]))
    b.append(pa.curve([0, 1], [0, 0], "line width=1.4pt, ndRed"))
    b.append("\\node[dot] at %s {};" % pa.pt(0, 0))
    b.append("\\node[dot] at %s {};" % pa.pt(1, 0))
    b.append("\\node[font=\\scriptsize, text=%s, anchor=south] at %s {$\\gamma_1$};" % (COLS[1], pa.pt(0.25, 1 / (2 * np.pi) + 0.004)))
    b.append("\\node[font=\\scriptsize, text=%s, anchor=north] at %s {$\\gamma_2$};" % (COLS[2], pa.pt(0.375, -1 / (4 * np.pi) - 0.004)))
    b.append("\\node[note, anchor=north, text=ndRed] (lim) at %s {the limit $\\gamma$,\\\\ a straight segment};" % pa.pt(0.62, -0.115))
    b.append("\\draw[pointer] (lim.north) -- %s;" % pa.pt(0.62, -0.006))
    b.append("\\node[note, anchor=south] at %s {$\\gamma_j(t)=\\big(t,\\tfrac{\\sin2\\pi jt}{2\\pi j}\\big)$, $j=1,2,4,8$};" % pa.pt(0.56, 0.205))
    b.append("\\node[font=\\small, anchor=north] at %s {(a) curves that converge uniformly};" % pa.pt(0.5, -0.27))

    # ---- (b) the second component of the velocity
    pb = N.Plot((0, 1), (-1.25, 1.25), w, h, origin=(6.4, 0.6))
    b += pb.axes(xlabel="{\\scriptsize $t$}", xticks=[(0.5, "$\\tfrac12$"), (1, "$1$")],
                 yticks=[(-1, "$-1$"), (1, "$1$")], yzero=0)
    for j in (2, 8):
        b.append(pb.curve(ts, np.cos(2 * np.pi * j * ts), "line width=0.9pt, %s" % COLS[j]))
    b.append("\\node[font=\\scriptsize, text=%s, anchor=south west] at %s {$j=2$};" % (COLS[2], pb.pt(1.0, 1.0)))
    b.append("\\node[font=\\scriptsize, text=%s, anchor=south] at %s {$j=8$};" % (COLS[8], pb.pt(0.125, 1.0)))
    b.append("\\node[note, anchor=south] at %s {$\\cos 2\\pi jt$ never settles down,\\\\ but its averages tend to $0$};" % pb.pt(0.5, 1.3))
    b.append("\\node[font=\\small, anchor=north] at %s {(b) the vertical velocity};" % pb.pt(0.5, -1.68))

    # ---- (c) what converges and what does not
    jl = np.log2(np.array([1, 2, 4, 8, 16, 32, 64]))
    pc = N.Plot((0, 6), (0, 1.0), w, h, origin=(12.3, 0.6))
    b += pc.axes(xlabel="{\\scriptsize $j$}", xticks=[(0, "$1$"), (2, "$4$"), (4, "$16$"), (6, "$64$")],
                 yticks=[(0.5, "$\\tfrac12$"), (0.75, "$\\tfrac34$")])
    js = 2.0 ** np.linspace(0, 6, 200)
    b.append(pc.curve(np.log2(js), 1 / (2 * np.pi * js), "line width=1.1pt, ndBlue"))
    b.append(pc.curve([0, 6], [0.75, 0.75], "line width=1.1pt, ndGreen"))
    b.append(pc.curve([0, 6], [0.5, 0.5], "line width=1.1pt, ndGold!85!ndInk"))
    for x in jl:
        j = 2 ** x
        b.append("\\node[dot, fill=ndBlue] at %s {};" % pc.pt(x, 1 / (2 * np.pi * j)))
        b.append("\\node[dot, fill=ndGreen] at %s {};" % pc.pt(x, energy(j)))
    b.append("\\node[note, anchor=south, text=ndGreen] at %s {energy $E(\\gamma_j)=\\tfrac34$};" % pc.pt(3, 0.79))
    b.append("\\node[note, anchor=north, text=ndGold!55!ndInk] at %s {$E(\\gamma)=\\tfrac12=\\int_0^1|\\dot\\gamma_j-\\dot\\gamma|^2\\,\\mathrm dt$};" % pc.pt(3, 0.47))
    b.append("\\node[note, anchor=west, text=ndBlue] (ud) at %s {uniform distance\\\\ $1/2\\pi j$};" % pc.pt(2.6, 0.17))
    b.append("\\draw[pointer] (ud.west) to[bend right=15] %s;" % pc.pt(1.1, 1 / (2 * np.pi * 2 ** 1.1) + 0.01))
    b.append("\\node[font=\\small, anchor=north] at %s {(c) what converges, and what does not};" % pc.pt(3, -0.17))
    N.write("ch10_wiggles", b)


if __name__ == "__main__":
    main()
    print("energies", [round(energy(j), 6) for j in JS])
    print("uniform distances", [round(1 / (2 * np.pi * j), 4) for j in JS])
    print("written figures/ch10_wiggles.tex")
