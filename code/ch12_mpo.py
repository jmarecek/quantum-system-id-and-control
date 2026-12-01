"""ch12_mpo.py -- scaling up with matrix product operators.

After Balada Gaggioli and Marecek (Control_Technical4): the controlled Ising
chain of N qubits,
    H(t) = J sum_i Z_i Z_{i+1} + u(t) sum_i X_i,    J = 1,  u(t) = 1 - t + t^2,
over T = 1/(2N), so that the first Magnus term Omega = -i int_0^T H dt has
norm below one (0.60 for N = 8).  The two Hamiltonians are matrix product
operators (MPOs) of bond dimension 3 (H_ZZ) and 2 (H_X), with the tensors of
the paper; operators are added by the direct sum of their tensors (bonds add)
and multiplied by their Kronecker product (bonds multiply), without any
compression, as in the paper.

The propagator U(T) is approximated in two ways.
  Magnus-Chebyshev:  U ~ J_0(1) I + 2 sum_{k=1}^p J_k(1) T_k(Omega), with
      T_0 = I, T_1 = Omega and T_{k+1} = 2 Omega T_k + T_{k-1}.  For an
      anti-Hermitian Omega, ||Omega|| <= 1, the plus sign is the right one
      (these are i^k T_k(Omega/i)); with the textbook minus sign the series
      does not converge to exp(Omega) (infidelity 0.70 at p = 6).  Collected
      in powers of Omega, whose MPO has bond 3 + 2 = 5, the MPO of the
      approximation has bond 1 + 5 + ... + 5^p.
  Trotter: K steps exp(-i dt u(j dt) H_X) exp(-i dt H_odd) exp(-i dt H_even),
      dt = T/K, the first-order splitting of the paper; one step has bond 2
      on every bond of the chain (the paper counts 4 = 2 x 2), so K steps
      have 2^K.
The bond dimensions were checked by building the MPOs (N = 6, p <= 3, K <= 4)
and contracting them, against the dense matrices.  The reference U(T) is
computed densely by the fourth-order Magnus method with 100 steps (agreeing
with 200 steps to 1e-12), and the infidelity is 1 - |Tr U^dagger V|^2/d^2.

(a) The bond dimension of the MPO of U(T) against the order p or the number
    of steps K, as constructed.  For comparison: the exact U(T) of N = 8, cut
    in the middle, has operator Schmidt coefficients that fall so fast that 4
    of them reproduce it to 1e-12 (Frobenius, relative, squared), and no
    operator on 8 qubits needs more than 4^4 = 256 there.
(b) The infidelity against the bond dimension, for N = 8.  Magnus-Chebyshev
    levels off at the error of the first Magnus term, 2.0e-8; for this smooth
    control, first-order Trotter is the more accurate below bond dimension
    10^4 (with bond 2 it reaches 2.2e-4, which Magnus-Chebyshev needs 781 for).
    The Magnus route matters not as an integrator but because it makes U(T)
    a polynomial in the coefficients of the control, which QCPOP needs.
(c) The polynomial of QCPOP in the logarithmic form of the paper,
    F(x) = ||Omega^(2)(T, x) - i Theta||_F^2,  u(t, x) = x_1 + x_2 t + x_3 t^2,
    T = pi/4, Theta = -(pi/4) sum Z_i Z_{i+1} (the paper's target), where
    Omega^(2) = B_0 + sum_k x_k B_k with B_0 = -i J T H_ZZ,
    B_k = -i (T^k/k) H_X - (J/2) c_k [H_ZZ, H_X], c_k = (1/k - 1) T^{k+1}/(k+1)
    (the second Magnus term, checked against quadrature for N = 3).  Its
    coefficients are Frobenius inner products of three MPOs, of bonds 3, 2
    and 12, contracted along the chain; per qubit dimension they are
    <H_ZZ,H_ZZ> = N - 1, <H_X,H_X> = N, <C,C> = 8(N - 1), the rest 0.  It is
    a quadratic in three unknowns for every N.  The time to form it densely
    and by MPO contraction, on this machine; the two agree to 1e-12 for
    N <= 11, beyond which the dense matrices (4^N numbers each) no longer pay.
Writes figures/ch12_mpo.tex.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.linalg import expm
from scipy.special import jv

import needham as N
import ch07_tn_networks as TN

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SZ = np.diag([1.0, -1.0]).astype(complex)
J = 1.0
NQ = 8
T8 = 1 / (2 * NQ)
PS = [1, 2, 3, 4, 5, 6]
KS = list(range(1, 16))
N_DENSE = [4, 5, 6, 7, 8, 9, 10, 11]
N_MPO = [4, 5, 6, 7, 8, 9, 10, 11, 16, 32, 64, 128, 256, 512, 1024]


def u_of(t):
    return 1 - t + t ** 2


# ---- MPOs: tensors W[k] of shape (left bond, out, in, right bond), as in ch07_tn_networks
def mpo_zz(n, J=1.0):
    W = np.zeros((3, 2, 2, 3), complex)
    W[0, :, :, 0], W[1, :, :, 0], W[2, :, :, 1], W[2, :, :, 2] = I2, SZ, J * SZ, I2
    return [W[2:3]] + [W] * (n - 2) + [W[:, :, :, 0:1]]


def mpo_x(n, c=1.0):
    W = np.zeros((2, 2, 2, 2), complex)
    W[0, :, :, 0], W[1, :, :, 0], W[1, :, :, 1] = I2, c * SX, I2
    return [W[1:2]] + [W] * (n - 2) + [W[:, :, :, 0:1]]


def mpo_id(n):
    return [I2.reshape(1, 2, 2, 1)] * n


def mpo_scale(A, a):
    return [A[0] * a] + list(A[1:])


def mpo_sum(A, B):
    out = []
    for k, (a, b) in enumerate(zip(A, B)):
        if k == 0:
            out.append(np.concatenate([a, b], axis=3))
        elif k == len(A) - 1:
            out.append(np.concatenate([a, b], axis=0))
        else:
            W = np.zeros((a.shape[0] + b.shape[0], 2, 2, a.shape[3] + b.shape[3]), complex)
            W[:a.shape[0], :, :, :a.shape[3]] = a
            W[a.shape[0]:, :, :, a.shape[3]:] = b
            out.append(W)
    return out


def mpo_prod(A, B):
    """The MPO of the operator product A B."""
    out = []
    for a, b in zip(A, B):
        W = np.einsum("aijb,cjkd->acikbd", a, b)
        out.append(W.reshape(a.shape[0] * b.shape[0], 2, 2, a.shape[3] * b.shape[3]))
    return out


def bond(A):
    return max(W.shape[3] for W in A[:-1])


def inner(A, B):
    """<A, B> / 2^n = Tr(A^dagger B) / 2^n, contracted site by site."""
    E = np.ones((1, 1), complex)
    for a, b in zip(A, B):
        E = np.einsum("ab,aijc,bijd->cd", E, a.conj(), b) / 2
    return E[0, 0]


# ---- dense matrices
def site(op, k, n):
    out = np.array([[1.0]], complex)
    for j in range(n):
        out = np.kron(out, op if j == k else I2)
    return out


def dense_H(n):
    HZ = sum(site(SZ, k, n) @ site(SZ, k + 1, n) for k in range(n - 1))
    HX = sum(site(SX, k, n) for k in range(n))
    return HZ, HX


def infid(U, V):
    return 1 - abs(np.trace(U.conj().T @ V)) ** 2 / U.shape[0] ** 2


def exact_U(n, T, K=100):
    """Fourth-order Magnus (two Gauss points) with K steps."""
    HZ, HX = dense_H(n)
    U, dt, g = np.eye(2 ** n, dtype=complex), T / K, np.sqrt(3) / 6
    for j in range(K):
        H1, H2 = J * HZ + u_of((j + 0.5 - g) * dt) * HX, J * HZ + u_of((j + 0.5 + g) * dt) * HX
        Heff = (H1 + H2) / 2 - 1j * np.sqrt(3) / 12 * dt * (H2 @ H1 - H1 @ H2)
        w, V = np.linalg.eigh(Heff)
        U = (V * np.exp(-1j * dt * w)) @ V.conj().T @ U
    return U


def cheb_power_coeffs(p):
    """Coefficients a_j with J_0(1) + 2 sum_k J_k(1) T_k(x) = sum_j a_j x^j, T_{k+1} = 2x T_k + T_{k-1}."""
    Tk = [np.array([1.0]), np.array([0.0, 1.0])]
    for k in range(1, p):
        nxt = np.zeros(k + 2)
        nxt[1:] += 2 * Tk[k]
        nxt[:len(Tk[k - 1])] += Tk[k - 1]
        Tk.append(nxt)
    a = np.zeros(p + 1)
    a[0] = jv(0, 1)
    for k in range(1, p + 1):
        a[:len(Tk[k])] += 2 * jv(k, 1) * Tk[k]
    return a


def cheb_dense(Om, p, sign=+1):
    Tm = [np.eye(Om.shape[0], dtype=complex), Om.copy()]
    for k in range(1, p):
        Tm.append(2 * Om @ Tm[k] + sign * Tm[k - 1])
    return jv(0, 1) * Tm[0] + 2 * sum(jv(k, 1) * Tm[k] for k in range(1, p + 1))


def omega1(n, T):
    cu = T - T ** 2 / 2 + T ** 3 / 3                     # int_0^T u
    return [-1j * J * T, -1j * cu]


def mc_mpo(n, T, p):
    """The MPO of sum_j a_j Omega^j, Omega = -i(J T H_ZZ + cu H_X), bond 5 (sum of 3 and 2)."""
    a, b = omega1(n, T)
    Om = mpo_sum(mpo_scale(mpo_zz(n), a), mpo_scale(mpo_x(n), b))
    coeff = cheb_power_coeffs(p)
    out, power = mpo_scale(mpo_id(n), coeff[0]), mpo_id(n)
    for j in range(1, p + 1):
        power = mpo_prod(Om, power)
        out = mpo_sum(out, mpo_scale(power, coeff[j]))
    return out


def zz_gate_mpo(n, theta, parity):
    """exp(-i theta sum Z_i Z_{i+1}) over the bonds (i, i+1) with i = parity mod 2: bond 2 on those bonds."""
    out = []
    for k in range(n):
        left = k >= 1 and (k - 1) % 2 == parity           # bond (k-1, k) carries a gate
        right = k <= n - 2 and k % 2 == parity             # bond (k, k+1) carries a gate
        if right:
            W = np.zeros((1, 2, 2, 2), complex)
            W[0, :, :, 0], W[0, :, :, 1] = np.cos(theta) * I2, -1j * np.sin(theta) * SZ
        elif left:
            W = np.zeros((2, 2, 2, 1), complex)
            W[0, :, :, 0], W[1, :, :, 0] = I2, SZ
        else:
            W = I2.reshape(1, 2, 2, 1)
        out.append(W)
    return out


def trotter_mpo(n, T, K):
    dt = T / K
    out = mpo_id(n)
    for j in range(1, K + 1):
        rx = expm(-1j * dt * u_of(dt * j) * SX)
        step = mpo_prod([rx.reshape(1, 2, 2, 1)] * n, mpo_prod(zz_gate_mpo(n, dt * J, 0), zz_gate_mpo(n, dt * J, 1)))
        out = mpo_prod(step, out)
    return out


def trotter_dense(n, T, K):
    HZ, HX = dense_H(n)
    Hodd = sum(site(SZ, k, n) @ site(SZ, k + 1, n) for k in range(0, n - 1, 2))
    Hev = HZ - Hodd
    dt, U = T / K, np.eye(2 ** n, dtype=complex)
    zz = np.exp(-1j * dt * J * np.diag(Hodd)) * np.exp(-1j * dt * J * np.diag(Hev))
    for j in range(1, K + 1):
        rx = expm(-1j * dt * u_of(dt * j) * SX)
        X = np.array([[1.0]], complex)
        for _ in range(n):
            X = np.kron(X, rx)
        U = X @ (zz[:, None] * U)
    return U


def schmidt(U, n):
    d = 2 ** (n // 2)
    R = U.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d * d, d * d)
    sv = np.linalg.svd(R, compute_uv=False)
    tail = np.cumsum((sv ** 2)[::-1])[::-1] / np.sum(sv ** 2)      # tail[k] = sum_{i >= k} s_i^2 / sum
    return sv, tail


# ---- (c) the polynomial of QCPOP in the logarithmic form
def gram_mpo(n):
    HZ, HX = mpo_zz(n), mpo_x(n)
    C = mpo_sum(mpo_prod(HZ, HX), mpo_scale(mpo_prod(HX, HZ), -1))
    ops = [HZ, HX, C]
    return np.array([[inner(a, b) for b in ops] for a in ops]), bond(C)


def gram_dense(n):
    HZ, HX = dense_H(n)
    C = HZ @ HX - HX @ HZ
    ops = [HZ, HX, C]
    return np.array([[np.vdot(a, b) / 2 ** n for b in ops] for a in ops])


def qcpop_poly(G, T=np.pi / 4, Jc=J):
    """The 10 coefficients (constant, x_k, x_j x_k) of F(x) / 2^n from the Gram matrix of (H_ZZ, H_X, C)."""
    ck = [(1 / k - 1) * T ** (k + 1) / (k + 1) for k in (1, 2, 3)]
    # each operator as coefficients on (H_ZZ, H_X, C): M0 = B0 - i Theta, B_k
    M0 = np.array([-1j * Jc * T + 1j * np.pi / 4, 0, 0])
    Bk = [np.array([0, -1j * T ** k / k, -Jc / 2 * ck[k - 1]]) for k in (1, 2, 3)]
    ip = lambda a, b: np.real(a.conj() @ G @ b)
    const = ip(M0, M0)
    lin = [2 * ip(Bk[k], M0) for k in range(3)]
    quad = {(j, k): (1 if j == k else 2) * ip(Bk[j], Bk[k]) for j in range(3) for k in range(j, 3)}
    return const, lin, quad


def check_magnus2():
    """The second Magnus term for u = t^{k-1} against a quadrature, N = 3."""
    HZ, HX = dense_H(3)
    C = HZ @ HX - HX @ HZ
    T = 0.3
    for k in (1, 2, 3):
        u = lambda t: t ** (k - 1)
        s = np.linspace(0, T, 801)                         # int_0^T dt1 int_0^t1 dt2 (u(t2) - u(t1))
        inner_ = [np.trapz(u(np.linspace(0, t1, 401)) - u(t1), np.linspace(0, t1, 401)) for t1 in s]
        tot = np.trapz(inner_, s)
        Om2 = -(J / 2) * tot * C
        ck = (1 / k - 1) * T ** (k + 1) / (k + 1)
        assert np.abs(Om2 - (-(J / 2) * ck * C)).max() < 1e-6 * max(1, np.abs(Om2).max()), k


def compute():
    res = {}
    # builders and bond counts, checked on N = 6
    n = 6
    HZ, HX = dense_H(n)
    assert np.allclose(TN.mpo_dense(mpo_zz(n)), HZ) and np.allclose(TN.mpo_dense(mpo_x(n)), HX)
    a, b = omega1(n, 1 / (2 * n))
    Om6 = a * HZ + b * HX
    for p in (1, 2, 3):
        M = mc_mpo(n, 1 / (2 * n), p)
        assert bond(M) == sum(5 ** j for j in range(p + 1)), (p, bond(M))
        assert np.allclose(TN.mpo_dense(M), cheb_dense(Om6, p))
    for K in (1, 2, 3, 4):
        M = trotter_mpo(n, 1 / (2 * n), K)
        assert bond(M) == 2 ** K, (K, bond(M))
        assert np.allclose(TN.mpo_dense(M), trotter_dense(n, 1 / (2 * n), K))
    check_magnus2()
    # (a), (b) on N = 8
    U = exact_U(NQ, T8, 100)
    res["ref"] = infid(U, exact_U(NQ, T8, 200))
    a, b = omega1(NQ, T8)
    HZ, HX = dense_H(NQ)
    Om = a * HZ + b * HX
    res["norm"] = np.linalg.norm(Om, 2)
    res["floor"] = infid(U, expm(Om))
    res["mc"] = [(sum(5 ** j for j in range(p + 1)), infid(U, cheb_dense(Om, p))) for p in PS]
    res["minus"] = infid(U, cheb_dense(Om, 6, sign=-1))
    res["plus_vs_exp"] = np.abs(cheb_dense(Om, 6) - expm(Om)).max()
    res["tr"] = [(2 ** K, infid(U, trotter_dense(NQ, T8, K))) for K in KS]
    res["sv"], res["tail"] = schmidt(U, NQ)
    # (c) the QCPOP polynomial
    td, tm, gd, gm, bc = {}, {}, {}, {}, None
    for n in N_DENSE:
        t0 = time.perf_counter()
        gd[n] = gram_dense(n)
        td[n] = time.perf_counter() - t0
    for n in N_MPO:
        best = np.inf
        for _ in range(3):
            t0 = time.perf_counter()
            gm[n], bc = gram_mpo(n)
            best = min(best, time.perf_counter() - t0)
        tm[n] = best
    res.update(td=td, tm=tm, gd=gd, gm=gm, bondC=bc)
    return res


def checks(res):
    assert res["ref"] < 1e-12
    assert 0.55 < res["norm"] < 0.65
    assert 1e-8 < res["floor"] < 3e-8
    assert res["minus"] > 0.5 and res["plus_vs_exp"] < 1e-5          # the sign of the recurrence
    mc, tr = res["mc"], res["tr"]
    assert all(np.diff([v for _, v in mc]) < 0) and all(np.diff([v for _, v in tr]) < 0)
    assert abs(tr[0][1] - 2.2e-4) < 0.1e-4 and mc[3][0] == 781 and abs(mc[3][1] - 1.7e-4) < 0.1e-4
    # Trotter is the more accurate below bond dimension 1e4 ...
    trb = np.array(tr)
    for bd, v in mc:
        if bd < 1e4:
            assert np.interp(np.log(bd), np.log(trb[:, 0]), np.log(trb[:, 1])) < np.log(v), bd
    # ... and Magnus-Chebyshev, levelling off at the Magnus error, beyond
    assert np.log(mc[-1][1]) < np.interp(np.log(mc[-1][0]), np.log(trb[:, 0]), np.log(trb[:, 1]))
    assert res["tail"][4] < 1e-12 and res["tail"][2] > 1e-10            # 4 Schmidt terms suffice
    for n, G in res["gm"].items():
        assert np.allclose(G, np.diag([n - 1, n, 8 * (n - 1)]), atol=1e-9 * n), n
    for n in N_DENSE:
        assert np.abs(res["gd"][n] - res["gm"][n]).max() < 1e-12 * n
    const, lin, quad = qcpop_poly(res["gm"][8])
    assert abs(const) < 1e-12 and max(abs(np.array(lin))) < 1e-12 and len(quad) == 6
    assert res["bondC"] == 12
    assert res["td"][11] > 100 * res["tm"][11] and res["td"][11] > 4 * res["td"][10]
    assert res["tm"][1024] < 5.0
    return True


def figure(res):
    b = []
    cm, ct = "ndRed", "ndBlue"
    # (a) bond dimension against the order
    pa = N.Plot((0.5, 8.5), (0, 5), 3.8, 3.2, origin=(1.0, 1.0))
    b += pa.axes(xlabel="{\\scriptsize $p$, $K$}", ylabel="{\\scriptsize bond dimension}",
                 xticks=[(k, "$%d$" % k) for k in (1, 2, 4, 6, 8)],
                 yticks=[(0, "$1$"), (2, "$10^2$"), (4, "$10^4$")])
    mcp = [(p, np.log10(bd)) for p, (bd, _) in zip(PS, res["mc"]) if np.log10(bd) <= 5]
    b.append(pa.curve([q[0] for q in mcp], [q[1] for q in mcp], "line width=0.9pt, %s" % cm))
    for x, y in mcp:
        b.append("\\fill[%s] %s circle (1.2pt);" % (cm, pa.pt(x, y)))
    ks = [k for k in KS if k <= 8]
    b.append(pa.curve(ks, [k * np.log10(2) for k in ks], "line width=0.9pt, %s" % ct))
    for k in ks:
        b.append("\\fill[%s] %s circle (1.2pt);" % (ct, pa.pt(k, k * np.log10(2))))
    b.append("\\draw[faint, dash pattern=on 2pt off 1.5pt] %s -- %s;" % (pa.pt(0.5, np.log10(256)), pa.pt(8.5, np.log10(256))))
    b.append("\\node[note, anchor=south east] at %s {$4^{N/2}=256$};" % pa.pt(8.5, np.log10(256) + 0.03))
    b.append("\\draw[line width=0.8pt, ndGreen, dash pattern=on 3pt off 1.5pt] %s -- %s;" % (pa.pt(0.5, np.log10(4)), pa.pt(8.5, np.log10(4))))
    b.append("\\node[note, text=ndGreen, anchor=north east] at %s {exact $U(T)$ needs $4$};" % pa.pt(8.5, np.log10(4) - 0.04))
    b.append("\\node[note, text=%s, anchor=west] at %s {Magnus--Chebyshev, $p$};" % (cm, pa.pt(0.6, 4.78)))
    b.append("\\node[note, text=%s, anchor=west] at %s {Trotter, $2^K$};" % (ct, pa.pt(5.2, 1.22)))
    b.append("\\node[font=\\small, anchor=north] at %s {(a) the bond dimension, $N=8$};" % N.pt(pa.P(4.5, 0) + np.array([0, -0.6])))
    # (b) infidelity against bond dimension
    pb = N.Plot((0, 5), (-9, 0), 3.8, 3.2, origin=(6.7, 1.0))
    b += pb.axes(xlabel="{\\scriptsize bond}", ylabel="{\\scriptsize infidelity}",
                 xticks=[(0, "$1$"), (2, "$10^2$"), (4, "$10^4$")],
                 yticks=[(-8, "$10^{-8}$"), (-4, "$10^{-4}$"), (0, "$1$")])
    lf = np.log10(res["floor"])
    b.append("\\draw[dashedink] %s -- %s;" % (pb.pt(0, lf), pb.pt(5, lf)))
    b.append("\\node[note, anchor=north east] at %s {first Magnus term};" % pb.pt(4.45, lf - 0.1))
    for data, col in ((res["mc"], cm), (res["tr"], ct)):
        xs = [np.log10(bd) for bd, _ in data if np.log10(bd) <= 5]
        ys = [np.log10(v) for bd, v in data if np.log10(bd) <= 5]
        b.append(pb.curve(xs, ys, "line width=0.9pt, %s" % col))
        for x, y in zip(xs, ys):
            b.append("\\fill[%s] %s circle (1.2pt);" % (col, pb.pt(x, y)))
    b.append("\\node[note, text=%s, anchor=west] at %s {Magnus--Chebyshev};" % (cm, pb.pt(1.2, -0.7)))
    b.append("\\node[note, text=%s, anchor=north] at %s {Trotter};" % (ct, pb.pt(2.0, -6.0)))
    b.append("\\node[font=\\small, anchor=north] at %s {(b) accuracy against bond};" % N.pt(pb.P(2.5, -9) + np.array([0, -0.6])))
    # (c) forming the QCPOP polynomial
    pc = N.Plot((2, 10.2), (-4, 2), 3.8, 3.2, origin=(12.25, 1.0))
    b += pc.axes(xlabel="{\\scriptsize $N$}", ylabel="{\\scriptsize seconds}",
                 xticks=[(2, "$4$"), (4, "$16$"), (6, "$64$"), (8, "$256$"), (10, "$1024$")],
                 yticks=[(-4, "$10^{-4}$"), (-2, "$10^{-2}$"), (0, "$1$"), (2, "$10^2$")])
    xd = [np.log2(n) for n in N_DENSE]
    yd = [np.log10(res["td"][n]) for n in N_DENSE]
    xm = [np.log2(n) for n in N_MPO]
    ym = [np.log10(res["tm"][n]) for n in N_MPO]
    b.append(pc.curve(xd, yd, "line width=0.9pt, ndInk"))
    b.append(pc.curve(xm, ym, "line width=0.9pt, ndGold!80!ndInk"))
    for x, y in zip(xd, yd):
        b.append("\\fill[ndInk] %s circle (1.1pt);" % pc.pt(x, y))
    for x, y in zip(xm, ym):
        b.append("\\fill[ndGold!80!ndInk] %s circle (1.1pt);" % pc.pt(x, y))
    b.append("\\node[note, anchor=west] at %s {dense, $4^N$\\\\ numbers each};" % pc.pt(3.6, -0.62))
    b.append("\\node[note, text=ndGold!70!ndInk, anchor=north] at %s {MPO contraction};" % pc.pt(7.0, -2.15))
    b.append("\\node[note, anchor=south] at %s {a quadratic in $x_1,x_2,x_3$\\\\ for every $N$};" % pc.pt(7.0, 1.0))
    b.append("\\node[font=\\small, anchor=north] at %s {(c) forming the QCPOP polynomial};" % N.pt(pc.P(6.1, -4) + np.array([0, -0.6])))
    N.write("ch12_mpo", b)


def main():
    t0 = time.perf_counter()
    res = compute()
    checks(res)
    figure(res)
    print("reference 100 vs 200 steps: %.1e;  ||Omega|| = %.3f;  first Magnus term alone: %.2e" % (res["ref"], res["norm"], res["floor"]))
    print("Chebyshev with the minus sign, p = 6: infidelity %.2f; plus sign vs exp(Omega): %.1e" % (res["minus"], res["plus_vs_exp"]))
    print("Magnus-Chebyshev (bond, infidelity):", ", ".join("(%d, %.2e)" % q for q in res["mc"]))
    print("Trotter (bond, infidelity):", ", ".join("(%d, %.2e)" % q for q in res["tr"]))
    print("exact U, operator Schmidt tail after 1, 2, 4 terms: %.1e %.1e %.1e" % (res["tail"][1], res["tail"][2], res["tail"][4]))
    print("Gram / 2^N for N = 1024 (H_ZZ, H_X, C):", np.round(np.diag(res["gm"][1024]).real, 6), "bond of C:", res["bondC"])
    print("times dense:", {n: round(v, 4) for n, v in res["td"].items()})
    print("times MPO:  ", {n: round(v, 4) for n, v in res["tm"].items()})
    print("total %.0f s; written figures/ch12_mpo.tex" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
