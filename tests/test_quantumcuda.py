"""Tests of the Python module against an independent NumPy simulator.

Run from the repository root after building the module:

    PYTHONPATH=python python -m pytest python/tests -q

Every check compares QuantumCuda with dense matrices built here from first
principles (Kronecker products, explicit controlled gates, Kraus sums,
eigendecompositions), so the two sides share no code.
"""
import math

import numpy as np
import pytest

import quantumcuda as qc

RNG = np.random.default_rng(1234)
TOL = 1e-10

# ---------------------------------------------------------------- reference
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
S = np.diag([1, 1j])
T = np.diag([1, np.exp(1j * math.pi / 4)])
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def kron_all(mats):
    out = np.array([[1.0 + 0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def pauli_matrix(s):
    return kron_all([PAULI[c] for c in s])


def full_op(U, targets, controls, n):
    """2^n x 2^n matrix of U on `targets` (targets[0] = most significant bit of U),
    applied when all `controls` are 1. Qubit 0 is the most significant bit."""
    N = 1 << n
    k = len(targets)
    M = np.zeros((N, N), dtype=complex)
    for i in range(N):
        bits = [(i >> (n - 1 - q)) & 1 for q in range(n)]
        if not all(bits[c] for c in controls):
            M[i, i] = 1
            continue
        sub = 0
        for t in targets:
            sub = (sub << 1) | bits[t]
        for j in range(1 << k):
            nb = list(bits)
            for m, t in enumerate(targets):
                nb[t] = (j >> (k - 1 - m)) & 1
            idx = 0
            for b in nb:
                idx = (idx << 1) | b
            M[idx, i] += U[j, sub]
    return M


def rot(P, theta):
    return math.cos(theta / 2) * np.eye(P.shape[0]) - 1j * math.sin(theta / 2) * P


def random_unitary(d):
    A = RNG.normal(size=(d, d)) + 1j * RNG.normal(size=(d, d))
    Q, R = np.linalg.qr(A)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def random_state(n, batch):
    psi = RNG.normal(size=(batch, 1 << n)) + 1j * RNG.normal(size=(batch, 1 << n))
    return psi / np.linalg.norm(psi, axis=1, keepdims=True)


def random_hamiltonian(n, terms=6):
    Hq = qc.PauliHamiltonian(n)
    M = np.zeros((1 << n, 1 << n), dtype=complex)
    for _ in range(terms):
        s = "".join(RNG.choice(list("IXYZ"), size=n))
        c = RNG.normal()
        Hq.add_term(s, c)
        M += c * pauli_matrix(s)
    return Hq, M


def expm_hermitian(Hm, t):
    w, V = np.linalg.eigh(Hm)
    return (V * np.exp(-1j * t * w)) @ V.conj().T


def sqrtm_psd(A):
    w, V = np.linalg.eigh(A)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T


def ptrace(rho, keep, n):
    """Reduced density matrix of the qubits `keep`, in that order."""
    r = rho.reshape([2] * (2 * n))
    rest = [q for q in range(n) if q not in keep]
    perm = list(keep) + rest + [n + q for q in keep] + [n + q for q in rest]
    r = r.transpose(perm)
    dk, dr = 1 << len(keep), 1 << len(rest)
    r = r.reshape(dk, dr, dk, dr)
    return np.einsum("ajbj->ab", r)


# A circuit description run by both sides: each entry is (name, args...);
# angles are floats or ("w", i, scale, shift) / ("x", i, scale, shift).
def angle(spec, w, x):
    if isinstance(spec, tuple):
        src, i, sc, sh = spec
        return sc * (w[i] if src == "w" else x[i]) + sh
    return spec


def param(spec):
    if isinstance(spec, tuple):
        src, i, sc, sh = spec
        return qc.weight(i, sc, sh) if src == "w" else qc.input(i, sc, sh)
    return spec


ROT_AXES = {"rx": X, "ry": Y, "rz": Z}


def build(n, ops):
    c = qc.Circuit(n)
    for op in ops:
        name = op[0]
        if name in ("h", "x", "y", "z", "s", "t"):
            getattr(c, name)(op[1])
        elif name in ("cx", "cy", "cz"):
            getattr(c, name)(op[1], op[2])
        elif name == "ccx":
            c.ccx(op[1], op[2], op[3])
        elif name == "swap":
            c.swap(op[1], op[2])
        elif name in ("rx", "ry", "rz"):
            getattr(c, name)(op[1], param(op[2]))
        elif name in ("crx", "cry", "crz"):
            getattr(c, name)(op[1], op[2], param(op[3]))
        elif name in ("rxx", "ryy", "rzz"):
            getattr(c, name)(op[1], op[2], param(op[3]))
        elif name == "pauli":
            c.pauli_rotation(op[1], param(op[2]))
        elif name == "gate":
            c.gate(op[1], op[2], op[3])
        elif name == "kraus":
            c.kraus(op[1], op[2])
        else:
            raise ValueError(name)
    return c


def ref_ops(n, ops, w, x):
    """List of dense unitaries / Kraus sets for one sample."""
    out = []
    for op in ops:
        name = op[0]
        if name in ("h", "x", "y", "z", "s", "t"):
            U = {"h": H, "x": X, "y": Y, "z": Z, "s": S, "t": T}[name]
            out.append(full_op(U, [op[1]], [], n))
        elif name in ("cx", "cy", "cz"):
            out.append(full_op({"cx": X, "cy": Y, "cz": Z}[name], [op[2]], [op[1]], n))
        elif name == "ccx":
            out.append(full_op(X, [op[3]], [op[1], op[2]], n))
        elif name == "swap":
            SW = np.eye(4)[[0, 2, 1, 3]].astype(complex)
            out.append(full_op(SW, [op[1], op[2]], [], n))
        elif name in ("rx", "ry", "rz"):
            out.append(full_op(rot(ROT_AXES[name], angle(op[2], w, x)), [op[1]], [], n))
        elif name in ("crx", "cry", "crz"):
            out.append(full_op(rot(ROT_AXES["r" + name[2]], angle(op[3], w, x)), [op[2]], [op[1]], n))
        elif name in ("rxx", "ryy", "rzz"):
            s = ["I"] * n
            s[op[1]] = s[op[2]] = name[1].upper()
            out.append(rot(pauli_matrix("".join(s)), angle(op[3], w, x)))
        elif name == "pauli":
            out.append(rot(pauli_matrix(op[1]), angle(op[2], w, x)))
        elif name == "gate":
            out.append(full_op(op[1], op[2], op[3], n))
        elif name == "kraus":
            out.append([full_op(K, op[2], [], n) for K in op[1]])
    return out


def ref_state(n, ops, w, x):
    psi = np.zeros(1 << n, dtype=complex)
    psi[0] = 1
    for U in ref_ops(n, ops, w, x):
        psi = U @ psi
    return psi


def ref_rho(n, ops, w, x):
    rho = np.zeros((1 << n, 1 << n), dtype=complex)
    rho[0, 0] = 1
    for U in ref_ops(n, ops, w, x):
        if isinstance(U, list):
            rho = sum(K @ rho @ K.conj().T for K in U)
        else:
            rho = U @ rho @ U.conj().T
    return rho


def ref_values(n, ops, obs, W, Xs, density=False):
    """(batch, k) expectation values; W is (nw,) or (B, nw), Xs (B, nx)."""
    B = Xs.shape[0]
    out = np.zeros((B, len(obs)))
    for b in range(B):
        w = W if W.ndim == 1 else W[b]
        if density:
            rho = ref_rho(n, ops, w, Xs[b])
            out[b] = [np.real(np.trace(rho @ O)) for O in obs]
        else:
            psi = ref_state(n, ops, w, Xs[b])
            out[b] = [np.real(psi.conj() @ O @ psi) for O in obs]
    return out


N_Q = 4
CIRCUIT = [
    ("h", 0), ("h", 2),
    ("ry", 0, ("x", 0, 1.0, 0.0)), ("ry", 1, ("x", 1, 0.7, 0.1)), ("rx", 2, ("x", 2, 1.0, 0.0)), ("rz", 3, ("x", 3, 2.0, -0.3)),
    ("ry", 0, ("w", 0, 1.0, 0.0)), ("rz", 0, ("w", 1, 1.0, 0.0)), ("rx", 1, ("w", 2, 1.0, 0.0)),
    ("cx", 0, 1), ("cz", 1, 2), ("cy", 2, 3),
    ("crx", 3, 0, ("w", 3, 1.0, 0.0)), ("cry", 1, 3, ("w", 4, 0.5, 0.2)), ("crz", 0, 2, ("w", 5, 1.0, 0.0)),
    ("rxx", 0, 3, ("w", 6, 1.0, 0.0)), ("ryy", 1, 2, ("w", 7, 1.0, 0.0)), ("rzz", 2, 3, ("w", 0, -1.0, 0.0)),
    ("pauli", "XYZI", ("w", 8, 1.0, 0.0)), ("pauli", "ZIIX", ("x", 0, 1.0, 0.5)),
    ("ccx", 0, 1, 3), ("swap", 0, 2), ("t", 1), ("s", 3),
    ("gate", None, [1, 3], []),
    ("ry", 3, 0.37), ("rx", 0, ("w", 9, 1.0, 0.0)),
]
NW, NX = 10, 4


def circuit_ops():
    ops = list(CIRCUIT)
    U = np.random.default_rng(7).normal(size=(4, 4)) + 1j * np.random.default_rng(8).normal(size=(4, 4))
    U = np.linalg.qr(U)[0]
    ops[ops.index(("gate", None, [1, 3], []))] = ("gate", U, [1, 3], [])
    return ops


# ---------------------------------------------------------------- state tests
def test_backend_and_types():
    assert "backend" in qc.backend_info()
    assert qc.real_dtype == np.float64


def test_roundtrip_and_gates():
    n, B = 4, 3
    s = qc.QuantumState(n, batch=B)
    psi = random_state(n, B)
    s.from_numpy(psi)
    assert np.abs(s.to_numpy() - psi).max() < TOL
    U = random_unitary(4)
    s.apply_gate(U, [2, 0], [3])
    M = full_op(U, [2, 0], [3], n)
    ref = psi @ M.T
    assert np.abs(s.to_numpy() - ref).max() < TOL
    # one unitary per batch entry
    Us = np.stack([random_unitary(2) for _ in range(B)])
    s.apply_gate(Us, [1])
    ref = np.stack([full_op(Us[b], [1], [], n) @ ref[b] for b in range(B)])
    assert np.abs(s.to_numpy() - ref).max() < TOL
    # per-sample Pauli rotation exp(-i theta P)
    th = RNG.normal(size=B)
    s.apply_pauli_rotation("XZIY", th)
    P = pauli_matrix("XZIY")
    ref = np.stack([rot(P, 2 * th[b]) @ ref[b] for b in range(B)])
    assert np.abs(s.to_numpy() - ref).max() < TOL
    assert np.abs(s.norms() - 1).max() < TOL


def test_expectations_and_measurements():
    n, B = 4, 5
    s = qc.QuantumState(n, batch=B)
    psi = random_state(n, B)
    s.from_numpy(psi)
    Hq, Hm = random_hamiltonian(n)
    ev = s.expectation(Hq)
    ref = np.real(np.einsum("bi,ij,bj->b", psi.conj(), Hm, psi))
    assert np.abs(ev - ref).max() < TOL
    paulis = ["ZIII", "XXYY", "IZZI", "YIIX"]
    E = s.expectations(paulis)
    refE = np.stack([np.real(np.einsum("bi,ij,bj->b", psi.conj(), pauli_matrix(p), psi)) for p in paulis], axis=1)
    assert E.shape == (B, 4) and np.abs(E - refE).max() < TOL
    Ez = s.expectation_z()
    refZ = np.stack([np.real(np.einsum("bi,ij,bj->b", psi.conj(), full_op(Z, [q], [], n), psi)) for q in range(n)], axis=1)
    assert np.abs(Ez - refZ).max() < TOL
    # marginals of qubits [2, 0] (2 = most significant)
    mp = s.marginal_probabilities([2, 0])
    p = np.abs(psi) ** 2
    refm = np.zeros((B, 4))
    for i in range(1 << n):
        b2, b0 = (i >> (n - 1 - 2)) & 1, (i >> (n - 1)) & 1
        refm[:, b2 * 2 + b0] += p[:, i]
    assert np.abs(mp - refm).max() < TOL
    # sampling: frequencies within 5 standard errors
    shots = 20000
    smp = s.sample(shots, [2, 0], seed=11)
    assert smp.shape == (B, shots)
    for b in range(B):
        freq = np.bincount(smp[b], minlength=4) / shots
        se = np.sqrt(refm[b] * (1 - refm[b]) / shots) + 1e-12
        assert np.all(np.abs(freq - refm[b]) <= 5 * se + 1e-9)
    cnt = s.counts(1000, [1], seed=3)
    assert len(cnt) == B and all(sum(c.values()) == 1000 for c in cnt)
    # projective measurement collapses each state onto its outcome
    s2 = s.copy()
    out = s2.measure([1, 3], seed=5)
    after = s2.to_numpy()
    for b in range(B):
        mask = np.array([(((i >> (n - 2)) & 1) * 2 + ((i >> 0) & 1)) == out[b] for i in range(1 << n)])
        proj = np.where(mask, psi[b], 0)
        proj /= np.linalg.norm(proj)
        assert abs(abs(np.vdot(proj, after[b])) - 1) < 1e-9
    # post-selection probabilities
    s3 = s.copy()
    pr = s3.project([0], [1])
    assert np.abs(pr - p[:, 8:].sum(axis=1)).max() < TOL   # qubit 0 = 1: indices 8..15


def test_density_matrices_and_evolution():
    n, B = 3, 2
    psi = random_state(n, B)
    rho = np.einsum("bi,bj->bij", psi, psi.conj())
    s = qc.QuantumState(n, density_matrix=True, batch=B)
    s.from_numpy(rho)
    assert np.abs(s.to_numpy() - rho).max() < TOL
    U = random_unitary(4)
    s.apply_gate(U, [0, 2])
    M = full_op(U, [0, 2], [], n)
    rho = np.einsum("ij,bjk,lk->bil", M, rho, M.conj())
    assert np.abs(s.to_numpy() - rho).max() < TOL
    Hq, Hm = random_hamiltonian(n, 5)
    s.evolve_hamiltonian(Hq, 0.7)
    E = expm_hermitian(Hm, 0.7)
    rho = np.einsum("ij,bjk,lk->bil", E, rho, E.conj())
    assert np.abs(s.to_numpy() - rho).max() < 1e-9
    assert np.abs(s.expectation(Hq) - np.real(np.einsum("bij,ji->b", rho, Hm))).max() < 1e-9
    # the same evolution on state vectors
    v = qc.QuantumState(n, batch=B)
    v.from_numpy(psi)
    v.evolve_hamiltonian(Hq, 0.7)
    assert np.abs(v.to_numpy() - psi @ E.T).max() < 1e-9


def test_state_tools():
    n, B = 4, 3
    a, b = random_state(n, B), random_state(n, B)
    A, Bs = qc.QuantumState(n, batch=B), qc.QuantumState(n, batch=B)
    A.from_numpy(a)
    Bs.from_numpy(b)
    ov = np.einsum("bi,bi->b", a.conj(), b)
    assert np.abs(A.overlap(Bs) - ov).max() < TOL
    assert np.abs(A.fidelity(Bs) - np.abs(ov) ** 2).max() < TOL
    G = qc.QuantumState.gram_matrix(A, Bs)
    assert np.abs(G - a.conj() @ b.T).max() < TOL
    assert np.abs(qc.QuantumState.kernel_matrix(A, Bs) - np.abs(a.conj() @ b.T) ** 2).max() < TOL
    keep = [3, 1]
    rho_a = np.einsum("bi,bj->bij", a, a.conj())
    red = A.reduced_density_matrices(keep)
    ref = np.stack([ptrace(rho_a[k], keep, n) for k in range(B)])
    assert np.abs(red - ref).max() < TOL
    pt = A.partial_trace(keep)
    assert pt.is_density_matrix and np.abs(pt.to_numpy() - ref).max() < TOL
    # entropies of the reduced states
    w = np.stack([np.linalg.eigvalsh(r) for r in ref])
    wc = np.clip(w, 1e-300, None)
    vn = -np.sum(np.where(w > 1e-14, w * np.log2(wc), 0), axis=1)
    assert np.abs(pt.von_neumann_entropy() - vn).max() < 1e-9
    assert np.abs(A.entanglement_entropy([3, 1]) - vn).max() < 1e-9
    r3 = np.log2(np.sum(np.clip(w, 0, None) ** 3, axis=1)) / (1 - 3)
    assert np.abs(pt.renyi_entropy(3) - r3).max() < 1e-9
    assert np.abs(pt.purity() - np.sum(w ** 2, axis=1)).max() < 1e-9
    # mixed states: Uhlmann fidelity and trace distance
    rb = np.einsum("bi,bj->bij", b, b.conj())
    s1 = qc.QuantumState(2, density_matrix=True, batch=B)
    s2 = qc.QuantumState(2, density_matrix=True, batch=B)
    r1 = np.stack([ptrace(rho_a[k], [0, 2], n) for k in range(B)])
    r2 = np.stack([ptrace(rb[k], [0, 2], n) for k in range(B)])
    s1.from_numpy(r1)
    s2.from_numpy(r2)
    F = np.array([np.real(np.trace(sqrtm_psd(sqrtm_psd(r1[k]) @ r2[k] @ sqrtm_psd(r1[k])))) ** 2 for k in range(B)])
    assert np.abs(s1.fidelity(s2) - F).max() < 1e-8
    D = np.array([0.5 * np.sum(np.abs(np.linalg.eigvalsh(r1[k] - r2[k]))) for k in range(B)])
    assert np.abs(s1.trace_distance(s2) - D).max() < 1e-9


# ---------------------------------------------------------------- circuits
def test_circuit_forward():
    ops = circuit_ops()
    c = build(N_Q, ops)
    assert c.num_weights == NW and c.num_inputs == NX
    B = 6
    Xs = RNG.uniform(-math.pi, math.pi, size=(B, NX))
    obs_s = ["ZIII", "IXIY", "ZZZZ"]
    Hq, Hm = random_hamiltonian(N_Q)
    obs = obs_s + [Hq]
    mats = [pauli_matrix(p) for p in obs_s] + [Hm]
    # shared weights
    W = RNG.uniform(-math.pi, math.pi, size=NW)
    v = c.forward(obs, weights=W, inputs=Xs)
    assert v.shape == (B, 4)
    assert np.abs(v - ref_values(N_Q, ops, mats, W, Xs)).max() < TOL
    # one weight row per sample
    Wb = RNG.uniform(-math.pi, math.pi, size=(B, NW))
    v = c.forward(obs, weights=Wb, inputs=Xs)
    assert np.abs(v - ref_values(N_Q, ops, mats, Wb, Xs)).max() < TOL
    # run() on an explicit state, then read the amplitudes
    s = qc.QuantumState(N_Q, batch=B)
    c.run(s, weights=W, inputs=Xs)
    ref = np.stack([ref_state(N_Q, ops, W, Xs[b]) for b in range(B)])
    assert np.abs(s.to_numpy() - ref).max() < TOL
    # density matrices give the same values
    vd = c.forward(obs, weights=W, inputs=Xs, density_matrix=True)
    assert np.abs(vd - ref_values(N_Q, ops, mats, W, Xs)).max() < TOL


def finite_diff(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        g[i] = (f(xp) - f(xm)) / (2 * h)
    return g


def test_circuit_gradients():
    ops = circuit_ops()
    c = build(N_Q, ops)
    B = 4
    Xs = RNG.uniform(-math.pi, math.pi, size=(B, NX))
    W = RNG.uniform(-math.pi, math.pi, size=NW)
    obs_s = ["ZIII", "IXYI", "ZZII"]
    mats = [pauli_matrix(p) for p in obs_s]
    up = RNG.normal(size=(B, 3))

    def L_w(w):
        return np.sum(up * ref_values(N_Q, ops, mats, w, Xs))

    def L_x(x):
        return np.sum(up * ref_values(N_Q, ops, mats, W, x))

    gw_ref = finite_diff(L_w, W)
    gx_ref = finite_diff(L_x, Xs)
    g = c.vjp(obs_s, up, weights=W, inputs=Xs)
    assert np.abs(g.values - ref_values(N_Q, ops, mats, W, Xs)).max() < TOL
    assert np.abs(g.sum_weights() - gw_ref).max() < 1e-7
    assert np.abs(g.d_weights.sum(axis=0) - gw_ref).max() < 1e-7
    assert np.abs(g.d_inputs - gx_ref).max() < 1e-7
    ps = c.parameter_shift(obs_s, up, weights=W, inputs=Xs)
    assert np.abs(ps.sum_weights() - gw_ref).max() < 1e-7
    assert np.abs(ps.d_inputs - gx_ref).max() < 1e-7
    # value_and_grad of one Hamiltonian
    Hq, Hm = random_hamiltonian(N_Q)
    vg = c.value_and_grad(Hq, weights=W, inputs=Xs)
    gw = finite_diff(lambda w: np.sum(ref_values(N_Q, ops, [Hm], w, Xs)), W)
    assert np.abs(vg.sum_weights() - gw).max() < 1e-7


def test_noise_channels():
    n = 3
    p, gamma = 0.2, 0.3
    K_dep = [math.sqrt(1 - 3 * p / 4) * I2, math.sqrt(p / 4) * X, math.sqrt(p / 4) * Y, math.sqrt(p / 4) * Z]
    K_ad = [np.array([[1, 0], [0, math.sqrt(1 - gamma)]], dtype=complex), np.array([[0, math.sqrt(gamma)], [0, 0]], dtype=complex)]
    base = [("h", 0), ("ry", 1, ("w", 0, 1.0, 0.0)), ("cx", 0, 2), ("rx", 2, ("x", 0, 1.0, 0.0))]
    c = build(n, base)
    c.depolarizing(1, p)
    c.amplitude_damping(2, gamma)
    c.cx(1, 0)
    ref_spec = base + [("kraus", K_dep, [1]), ("kraus", K_ad, [2]), ("cx", 1, 0)]
    W = np.array([0.8])
    Xs = RNG.uniform(-2, 2, size=(3, 1))
    obs = ["ZII", "IZI", "IIZ", "XXI"]
    mats = [pauli_matrix(o) for o in obs]
    ref = ref_values(n, ref_spec, mats, W, Xs, density=True)
    v = c.forward(obs, weights=W, inputs=Xs, density_matrix=True)
    assert np.abs(v - ref).max() < TOL
    # parameter shift works on density matrices
    up = np.ones((3, len(obs)))
    ps = c.parameter_shift(obs, up, weights=W, inputs=Xs, density_matrix=True)
    gref = finite_diff(lambda w: np.sum(ref_values(n, ref_spec, mats, w, Xs, density=True)), W)
    assert np.abs(ps.sum_weights() - gref).max() < 1e-7
    # state-vector trajectories average to the density-matrix result
    R = 4000
    Xr = np.repeat(Xs[:1], R, axis=0)
    c.set_seed(99)
    vt = c.forward(obs, weights=W, inputs=Xr)
    mean, se = vt.mean(axis=0), vt.std(axis=0) / math.sqrt(R) + 1e-12
    assert np.all(np.abs(mean - ref[0]) <= 5 * se + 1e-9)
    # adjoint differentiation refuses noisy circuits
    with pytest.raises(Exception):
        c.vjp(obs, up, weights=W, inputs=Xs)


def test_memory_stats():
    qc.trim_memory()
    qc.reset_peak_memory()
    base = sum(d["in_use"] for d in qc.memory_stats())
    s = qc.QuantumState(16, batch=2)  # 2 MiB
    stats = qc.memory_stats()
    assert {"device", "in_use", "peak", "cached", "buffers", "allocations", "cache_hits"} <= set(stats[0])
    assert sum(d["in_use"] for d in stats) >= base + 2 * 2**16 * 16
    assert all(d["peak"] >= d["in_use"] for d in stats)
    psi = s.to_numpy()
    assert psi.shape == (2, 2**16) and np.all(psi[:, 0] == 1) and np.count_nonzero(psi) == 2
    del s
    qc.trim_memory()
    assert all(d["cached"] == 0 for d in qc.memory_stats())


# ---------------------------------------------------------------- PyTorch
# Only the tests below need PyTorch; without it they are skipped and the rest still run.
try:
    import torch
except ImportError:
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="PyTorch is not installed")


def small_layer_circuit(n=3):
    c = qc.Circuit(n).angle_encoding(list(range(n)), "Y")
    k = 0
    for _ in range(2):
        for q in range(n):
            c.ry(q, qc.weight(k)).rz(q, qc.weight(k + 1))
            k += 2
        for q in range(n - 1):
            c.cx(q, q + 1)
    return c


@needs_torch
def test_torch_layer_gradients():
    from quantumcuda.nn import QuantumFunction, QuantumLayer

    c = small_layer_circuit()
    obs = ["ZII", "IZI", "XXZ"]
    layer = QuantumLayer(c, obs).double()
    x = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    out = layer(x)
    assert out.shape == (5, 3)
    # values against the NumPy reference
    ops = []
    for q in range(3):
        ops.append(("ry", q, ("x", q, 1.0, 0.0)))
    k = 0
    for _ in range(2):
        for q in range(3):
            ops += [("ry", q, ("w", k, 1.0, 0.0)), ("rz", q, ("w", k + 1, 1.0, 0.0))]
            k += 2
        for q in range(2):
            ops.append(("cx", q, q + 1))
    ref = ref_values(3, ops, [pauli_matrix(o) for o in obs], layer.weight.detach().numpy(), x.detach().numpy())
    assert np.abs(out.detach().numpy() - ref).max() < TOL
    # torch's finite-difference check of the adjoint backward, for inputs and weights
    w = layer.weight.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda a, b: QuantumFunction.apply(a, b, c, obs, "adjoint", False), (x, w), eps=1e-6, atol=1e-7)
    assert torch.autograd.gradcheck(lambda a, b: QuantumFunction.apply(a, b, c, obs, "parameter_shift", False), (x, w), eps=1e-6, atol=1e-7)
    # per-sample weights
    wb = torch.rand(5, c.num_weights, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: QuantumFunction.apply(a, b, c, obs, "adjoint", False), (x, wb), eps=1e-6, atol=1e-7)


@needs_torch
def test_torch_layer_trains():
    from quantumcuda.nn import QuantumLayer

    torch.manual_seed(0)
    c = small_layer_circuit()
    layer = QuantumLayer(c, ["ZII"])
    x = torch.rand(32, 3) * math.pi
    y = torch.cos(x[:, :1]) * 0.5
    opt = torch.optim.Adam(layer.parameters(), lr=0.1)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = torch.mean((layer(x) - y) ** 2)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.2 * first


@needs_torch
def test_torch_layer_init_dtype():
    from quantumcuda.nn import QuantumLayer

    c = small_layer_circuit()
    w64 = torch.rand(c.num_weights, dtype=torch.float64)
    assert QuantumLayer(c, ["ZII"], init=w64).weight.dtype == torch.float64
    assert QuantumLayer(c, ["ZII"], init=np.zeros(c.num_weights)).weight.dtype == torch.get_default_dtype()
    assert QuantumLayer(c, ["ZII"]).weight.dtype == torch.get_default_dtype()


@needs_torch
def test_training_example():
    """examples/python/train_pqc.py trains the two-moons classifier."""
    import importlib.util
    import os
    import sys

    path = os.path.join(os.path.dirname(__file__), "..", "examples", "python", "train_pqc.py")
    spec = importlib.util.spec_from_file_location("train_pqc_example", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old_argv, old_dtype = sys.argv, torch.get_default_dtype()
    try:
        sys.argv = ["train_pqc.py", "--epochs", "25"]
        assert mod.main() == 0
    finally:
        sys.argv = old_argv
        torch.set_default_dtype(old_dtype)
