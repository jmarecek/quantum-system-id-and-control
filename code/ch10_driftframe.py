"""ch10_driftframe.py -- the metric and the available directions in the interaction picture of a qubit.

A qubit, U' = (A_d + A_c) U with A = -(i/2) w.sigma, drawn in the coordinates
w = (w_x, w_y, w_z) of the Lie algebra su(2).  The drift A_d = -(i/2) omega n.sigma
has the flow phi_t(U) = exp(t A_d) U, a left translation.  In the interaction
picture a control A_c is seen as exp(-t A_d) A_c exp(t A_d), which in the
coordinates w is the rotation R_t of R^3 about the axis n through the angle
-omega t.  The pulled-back metric tilde g_t therefore has the unit ball R_t^{-1}
(unit ball of g), and the pulled-back distribution tilde D_t is R_t^{-1} D:
the drift turns the ball of the metric and the plane of the available
directions about its own axis.
  (a) The bi-invariant metric, whose unit ball is round: every rotation maps
      it to itself, so that every drift is an isometry (a Killing field), and
      the interaction picture leaves the metric unchanged.
  (b) The penalised metric g_q = w_x^2 + w_y^2 + q w_z^2, q = 4, with the cheap
      plane D (the field in the xy-plane), and the drift -(omega/2) sigma_z of
      the driven qubit.  The rotation about z maps the flattened ball and the
      plane D to themselves: the drift is symmetric, [A_d, D] in D and
      L_X g_q = 0.  Only the labelled direction of the field turns.
  (c) The same metric and plane with a drift along sigma_x.  The drift lies
      in D, but the rotation about x tilts the ball and the plane, shown at
      omega t = 0, pi/8 and pi/4: [sigma_x, sigma_y] = 2 i sigma_z leaves D, and
      tilde g_t, tilde D_t depend on time.
Writes figures/ch10_driftframe.tex.
"""
import numpy as np
from scipy.linalg import expm
from scipy.spatial import ConvexHull
import needham as N

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = np.array([SX, SY, SZ])
Q = 4.0
ANGLES = (0.0, np.pi / 8, np.pi / 4)


def gen(w):
    return -0.5j * np.einsum('k,kij->ij', np.asarray(w, float), PAULI)


def coords(A):
    """w with A = -(i/2) w.sigma."""
    return np.array([np.real(1j * np.trace(A @ P)) for P in PAULI])


def rot(n, a):
    """Rotation of R^3 about the unit vector n through the angle a."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def checks():
    rng = np.random.default_rng(1)
    G = np.diag([1.0, 1.0, Q])
    for n in ([0, 0, 1], [1, 0, 0], [1, 1, 1]):
        n = np.asarray(n, float) / np.linalg.norm(n)
        for t in (0.3, 1.1):
            Ad = gen(n)                                      # omega = 1
            for _ in range(3):
                w = rng.normal(size=3)
                lhs = coords(expm(-t * Ad) @ gen(w) @ expm(t * Ad))
                assert np.allclose(lhs, rot(n, -t) @ w, atol=1e-12)   # conjugation = rotation by -t
            # the bi-invariant metric Tr(X^dag Y) is invariant under every conjugation
            X, Y = gen(rng.normal(size=3)), gen(rng.normal(size=3))
            W = expm(t * Ad)
            assert abs(np.trace((W @ X @ W.conj().T).conj().T @ (W @ Y @ W.conj().T)) - np.trace(X.conj().T @ Y)) < 1e-12
    # g_q is invariant under rotations about z only
    for a in (0.4, 1.3):
        Rz, Rx = rot([0, 0, 1], a), rot([1, 0, 0], a)
        assert np.allclose(Rz.T @ G @ Rz, G)
        assert not np.allclose(Rx.T @ G @ Rx, G)
        # the plane D (normal e_z) is kept by the rotation about z and tilted by the one about x
        assert np.allclose(Rz @ [0, 0, 1], [0, 0, 1])
        assert abs((Rx @ [0, 0, 1])[2] - np.cos(a)) < 1e-12
    # brackets: [sigma_z, D] in D, [sigma_x, sigma_y] = 2i sigma_z leaves D
    for P in (SX, SY):
        c = coords(gen([0, 0, 1]) @ gen(coords(-0.5j * P)) - gen(coords(-0.5j * P)) @ gen([0, 0, 1]))
        assert abs(c[2]) < 1e-12
    assert np.allclose(SX @ SY - SY @ SX, 2j * SZ)


def outline(V, R, axes, n=70):
    u, w = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n // 2))
    pts = np.stack([np.cos(u) * np.sin(w), np.sin(u) * np.sin(w), np.cos(w)], -1).reshape(-1, 3)
    P2 = np.array([V.P(R @ (np.asarray(axes) * p)) for p in pts])
    return [P2[i] for i in ConvexHull(P2).vertices]


def axes3(V, length=1.45):
    b = []
    for e, lab, off in [((length + 0.25, 0, 0), "w_x", (-0.12, -0.12)), ((0, length, 0), "w_y", (0.16, -0.02)), ((0, 0, length), "w_z", (0.0, 0.14))]:
        b.append("\\draw[faint, ->, >=stealth] %s -- %s;" % (V.pt((0, 0, 0)), V.pt(e)))
        b.append("\\node[font=\\scriptsize, text=ndInk!70] at %s {$%s$};" % (N.pt(V.P(e) + np.array(off)), lab))
    return b


def turning_arrow(V, n, radius, height, col):
    """A short arc about the axis n, with an arrow head, showing the sense of the drift."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    a = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    c = np.cross(n, a)
    s = np.linspace(0.3, 1.9, 40)
    pts = [height * n + radius * (np.cos(x) * a + np.sin(x) * c) for x in s]
    return "\\draw[->, >=stealth, line width=0.9pt, %s] %s;" % (col, " -- ".join(V.pt(p) for p in pts))


def ball(V, R, axes, fill, draw):
    poly = outline(V, R, axes)
    path = " -- ".join(N.pt(p) for p in poly)
    return ["\\filldraw[fill=%s, fill opacity=0.45, draw=none] %s -- cycle;" % (fill, path),
            "\\draw[%s] %s -- cycle;" % (draw, path)]


def disc(V, R, fill, draw):
    rim = [R @ np.array([np.cos(a), np.sin(a), 0.0]) for a in np.linspace(0, 2 * np.pi, 181)]
    return ["\\filldraw[fill=%s, fill opacity=0.45, draw=%s, line width=0.9pt] %s -- cycle;" % (fill, draw, " -- ".join(V.pt(p) for p in rim))]


def main():
    checks()
    b = []
    qa = (1, 1, 1 / np.sqrt(Q))
    # ---- (a) the bi-invariant metric
    V = N.View(az=25.0, el=18.0, R=1.35, shift=(2.0, 2.3))
    b += ball(V, np.eye(3), (1, 1, 1), "ndSky!70", "ink")
    b += axes3(V)
    n = np.array([0.5, 0.35, 0.8]) / np.linalg.norm([0.5, 0.35, 0.8])
    b.append("\\draw[ndGold!85!ndInk, line width=0.8pt, dash pattern=on 3pt off 2pt] %s -- %s;" % (V.pt(-1.25 * n), V.pt(1.35 * n)))
    b.append(turning_arrow(V, n, 0.35, 1.2, "ndGold!85!ndInk"))
    b.append("\\node[note, anchor=north] at %s {every drift turns the round\\\\ ball into itself: an isometry};" % N.pt(V.P((0, 0, 0)) + np.array([0.15, -1.45])))
    b.append("\\node[font=\\small, anchor=north] at %s {(a) the bi-invariant metric};" % N.pt(V.P((0, 0, 0)) + np.array([0.15, -2.25])))

    # ---- (b) g_q with the drift along sigma_z: symmetric
    V = N.View(az=25.0, el=18.0, R=1.35, shift=(7.6, 2.3))
    b += ball(V, np.eye(3), qa, "ndSky!80", "line width=0.7pt, ndBlue")
    b += disc(V, np.eye(3), "ndRose", "ndRed")
    b += axes3(V)
    for a, col in zip(ANGLES, ("ndBlue!45", "ndBlue!75", "ndBlue")):
        u = rot([0, 0, 1], a) @ np.array([1.0, 0, 0])
        b.append("\\draw[vec, %s] %s -- %s;" % (col, V.pt((0, 0, 0)), V.pt(u)))
    b.append("\\draw[ndGold!85!ndInk, line width=0.8pt, dash pattern=on 3pt off 2pt] %s -- %s;" % (V.pt((0, 0, -1.0)), V.pt((0, 0, 1.3))))
    b.append(turning_arrow(V, (0, 0, 1), 0.3, 0.95, "ndGold!85!ndInk"))
    b.append("\\node[note, anchor=north] at %s {drift along $\\sigma_z$: the flattened ball\\\\ and the plane $D$ are kept};" % N.pt(V.P((0, 0, 0)) + np.array([0.15, -1.45])))
    b.append("\\node[font=\\small, anchor=north] at %s {(b) $g_q$, a symmetric drift};" % N.pt(V.P((0, 0, 0)) + np.array([0.15, -2.25])))

    # ---- (c) g_q with the drift along sigma_x: not symmetric
    V = N.View(az=25.0, el=18.0, R=1.35, shift=(13.2, 2.3))
    for a, fill, draw in zip(ANGLES, ("ndSky!60", "ndSky!80", "ndBlue!30"), ("line width=0.5pt, ndBlue!50", "line width=0.6pt, ndBlue!75", "line width=0.7pt, ndBlue")):
        b += ball(V, rot([1, 0, 0], -a), qa, fill, draw)
    for a, col in zip(ANGLES, ("ndRed!40", "ndRed!70", "ndRed")):
        rim = [rot([1, 0, 0], -a) @ np.array([np.cos(s), np.sin(s), 0.0]) for s in np.linspace(0, 2 * np.pi, 181)]
        b.append("\\draw[line width=0.9pt, %s] %s -- cycle;" % (col, " -- ".join(V.pt(p) for p in rim)))
    b += axes3(V)
    b.append("\\node[font=\\scriptsize, anchor=west, text=ndRed] at %s {$\\omega t=0,\\ \\frac\\pi8,\\ \\frac\\pi4$};" % N.pt(V.P((0, 1.05, 0.0)) + np.array([0.05, 0.5])))
    b.append("\\draw[ndGold!85!ndInk, line width=0.8pt, dash pattern=on 3pt off 2pt] %s -- %s;" % (V.pt((-1.2, 0, 0)), V.pt((1.55, 0, 0))))
    b.append(turning_arrow(V, (1, 0, 0), 0.3, 1.3, "ndGold!85!ndInk"))
    b.append("\\node[note, anchor=north] at %s {drift along $\\sigma_x$: the ball and\\\\ the plane tilt as time goes on};" % N.pt(V.P((0, 0, 0)) + np.array([0.15, -1.45])))
    b.append("\\node[font=\\small, anchor=north] at %s {(c) $g_q$, a drift that is not};" % N.pt(V.P((0, 0, 0)) + np.array([0.15, -2.25])))
    N.write("ch10_driftframe", b)


if __name__ == "__main__":
    main()
    print("written figures/ch10_driftframe.tex")
