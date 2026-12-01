"""ch10_flows.py -- isometries, homotheties, and the two conditions on a symmetric drift.

Three linear vector fields on the plane, X(x) = B x, with the flows
phi_t(x) = exp(t B) x, the Euclidean metric g, and the distribution D of
horizontal directions, D = span{d/dx}.  For the Euclidean metric the Lie
derivative is (L_X g)_ij = d_i X_j + d_j X_i, that is, L_X g = B + B^T.
  (a) The rotation B = [[0, -1], [1, 0]]: L_X g = 0, a Killing field; its flow
      consists of isometries, and carries a small circle to a circle of the
      same radius.  It does not preserve D: [X, d/dx] = -d/dy, and the flow
      turns horizontal segments.
  (b) The dilation B = I: L_X g = 2 g, so that the flow consists of
      homotheties, phi_t^* g = e^{2t} g; circles grow by e^t, horizontal
      segments stay horizontal.  Both conditions of a symmetric drift hold,
      with mu = 2; this is possible only because the plane is flat and not
      compact.
  (c) The shear B = [[0, 1], [0, 0]]: L_X g = [[0, 1], [1, 0]] is no multiple of
      g, so that circles become ellipses; but horizontal segments stay
      horizontal, and of the same length, since d phi_t (d/dx) = d/dx.
In each panel a small circle and a short horizontal segment at a point p are
carried by the flow to the times shown.
Writes figures/ch10_flows.tex.
"""
import numpy as np
from scipy.linalg import expm
import needham as N

FIELDS = {
    "rotation": np.array([[0.0, -1.0], [1.0, 0.0]]),
    "dilation": np.eye(2),
    "shear": np.array([[0.0, 1.0], [0.0, 0.0]]),
}


def flow(B, t):
    return expm(t * B)


def lie_derivative(B):
    """L_X g for the Euclidean metric and X(x) = B x, computed from the flow by a finite difference."""
    h = 1e-6
    F = lambda t: flow(B, t).T @ flow(B, t)                     # phi_t^* g as a matrix
    return (F(h) - F(-h)) / (2 * h)


def checks():
    LR, LD, LS = (lie_derivative(FIELDS[k]) for k in ("rotation", "dilation", "shear"))
    assert np.allclose(LR, 0, atol=1e-8)                                 # Killing
    assert np.allclose(LD, 2 * np.eye(2), atol=1e-6)                     # homothety, mu = 2
    assert np.allclose(LS, [[0, 1], [1, 0]], atol=1e-6)                  # neither
    for k, B in FIELDS.items():
        assert np.allclose(lie_derivative(B), B + B.T, atol=1e-6)
    for t in (0.4, 1.0, 2.0):
        R, E, S = (flow(FIELDS[k], t) for k in ("rotation", "dilation", "shear"))
        assert np.allclose(R.T @ R, np.eye(2))                           # isometry
        assert np.allclose(E.T @ E, np.exp(2 * t) * np.eye(2))           # homothety with c = e^t
        M = S.T @ S
        assert not np.allclose(M, M[0, 0] * np.eye(2))                   # not a homothety
        # the horizontal direction: turned by the rotation, kept by the dilation and the shear
        e1 = np.array([1.0, 0.0])
        assert abs((R @ e1)[1]) > 0.3
        assert abs((E @ e1)[1]) < 1e-12 and abs((S @ e1)[1]) < 1e-12
        assert np.allclose(S @ e1, e1)
    # brackets with d/dx, by the convention [V, W] = (DW) V - (DV) W of Chapter 2
    e1 = np.array([1.0, 0.0])
    for k, ok in (("rotation", False), ("dilation", True), ("shear", True)):
        br = -FIELDS[k] @ e1                                             # [X, d/dx] = -(DX) e1
        assert (abs(br[1]) < 1e-12) == ok


def panel(B, p, times, origin, lim, notes, title, flowlines):
    """One panel: field arrows, flow lines, circles and segments carried by the flow."""
    (x0, x1), (y0, y1) = lim
    w = 4.3
    h = w * (y1 - y0) / (x1 - x0)
    pl = N.Plot((x0, x1), (y0, y1), w, h, origin=origin)
    b = []
    # field arrows on a grid
    for x in np.linspace(x0 + 0.2, x1 - 0.2, 7):
        for y in np.linspace(y0 + 0.2, y1 - 0.2, 6):
            v = B @ np.array([x, y])
            nv = np.linalg.norm(v)
            if nv < 1e-9:
                continue
            s = 0.16 * min(1.0, nv) / nv
            b.append("\\draw[->, >=stealth, line width=0.4pt, ndInk!30] %s -- %s;" % (pl.pt(x - s * v[0] / 2, y - s * v[1] / 2), pl.pt(x + s * v[0] / 2, y + s * v[1] / 2)))
    for pts in flowlines:
        pts = np.asarray(pts)
        b.append(pl.curve(pts[:, 0], pts[:, 1], "faint"))
    # the path of p
    ts = np.linspace(0, times[-1], 200)
    path = np.array([flow(B, t) @ p for t in ts])
    b.append(pl.curve(path[:, 0], path[:, 1], "dashedink"))
    cols = ["ndBlue!45", "ndBlue!75", "ndBlue"]
    r = 0.17
    for t, col in zip(times, cols):
        F = flow(B, t)
        c = F @ p
        s = np.linspace(0, 2 * np.pi, 120)
        circ = np.array([F @ (p + r * np.array([np.cos(a), np.sin(a)])) for a in s])
        b.append("\\filldraw[fill=ndSky, fill opacity=0.6, draw=%s, line width=0.8pt] %s -- cycle;" % (col, " -- ".join(pl.pt(*q) for q in circ)))
        seg = np.array([F @ (p + d * np.array([1.0, 0.0])) for d in (-0.3, 0.3)])
        b.append("\\draw[line width=1.3pt, ndRed] %s -- %s;" % (pl.pt(*seg[0]), pl.pt(*seg[1])))
        b.append("\\node[circle, fill=ndInk, inner sep=0pt, minimum size=2.4pt] at %s {};" % pl.pt(*c))
    b.append("\\node[font=\\scriptsize, anchor=north] at %s {$p$};" % pl.pt(p[0], p[1] - r - 0.04))
    for (xy, anc, txt) in notes:
        b.append("\\node[note, anchor=%s, fill=white, fill opacity=0.85, text opacity=1, inner sep=1.5pt] at %s {%s};" % (anc, pl.pt(*xy), txt))
    b.append("\\node[font=\\small, anchor=north] at %s {%s};" % (pl.pt((x0 + x1) / 2, y0 - 0.08), title))
    return b


def ray(a, xmax=2.7, ymax=1.85):
    """The end of the ray from the origin at the angle a, where it leaves the box x <= xmax, y <= ymax."""
    d = np.array([np.cos(a), np.sin(a)])
    s = min(xmax / d[0] if d[0] > 1e-9 else np.inf, ymax / d[1] if d[1] > 1e-9 else np.inf)
    return s * d


def main():
    checks()
    b = []
    th = np.linspace(0, 2 * np.pi, 200)
    b += panel(FIELDS["rotation"], np.array([1.1, 0.0]), (0.0, np.pi / 3, 2 * np.pi / 3), (0.4, 0.9),
               ((-1.55, 1.55), (-1.05, 1.75)),
               [((0.0, 1.73), "north", "circles stay circles of\\\\ the same size; $D$ turns")],
               "(a) a rotation: a Killing field",
               [np.c_[rr * np.cos(th), rr * np.sin(th)] for rr in (0.55, 1.1)])
    b += panel(FIELDS["dilation"], np.array([0.42, 0.22]), (0.0, 0.5, 1.0), (5.7, 0.9),
               ((-0.35, 2.75), (-0.5, 1.9)),
               [((1.2, 1.88), "north", "circles grow by $\\ee^t$;\\\\ $D$ is kept")],
               "(b) a dilation: homotheties",
               [np.c_[[0, ray(a)[0]], [0, ray(a)[1]]] for a in (0.0, 0.48, 1.0, 1.5)])
    b += panel(FIELDS["shear"], np.array([-0.85, 0.7]), (0.0, 1.0, 2.0), (11.0, 0.9),
               ((-1.4, 1.7), (-0.3, 2.1)),
               [((0.15, 2.08), "north", "circles become ellipses;\\\\ $D$ is kept")],
               "(c) a shear",
               [np.c_[np.linspace(-1.4, 1.7, 2), [y, y]] for y in (0.0, 0.7, 1.4)])
    N.write("ch10_flows", b)


if __name__ == "__main__":
    main()
    for k, B in FIELDS.items():
        print(k, "L_X g =", np.round(lie_derivative(B), 6).tolist())
    print("written figures/ch10_flows.tex")
