"""Runnable versions of the Python code in TUTORIAL.md, section 16.

    python examples/python/tutorial_python.py

Every block checks its result against a value worked out by hand and the
script prints "All checks passed" at the end.
"""

import math

import numpy as np

import quantumcuda as qc

failures = 0


def check(what, err, tol=1e-10):
    global failures
    ok = err <= tol
    failures += not ok
    print(f"  {what:<64} {'ok' if ok else 'FAILED'} (error {err:.1e})")


print(qc.backend_info())

# --- states and NumPy ---------------------------------------------------------
print("\n--- states and NumPy")
psi = qc.QuantumState(3, batch=4)                      # four copies of |000>
t = np.array([0.0, 0.5, 1.0, 1.5])
psi.apply_pauli_rotation("YII", t)                     # exp(-i t_b Y_0), one angle per state
X = np.array([[0, 1], [1, 0]], dtype=complex)
psi.apply_gate(X, targets=[1], controls=[0])           # CNOT 0 -> 1
amps = psi.to_numpy()                                  # (4, 8) complex amplitudes
check("to_numpy(): amplitude of |110> = sin t", np.abs(amps[:, 6] - np.sin(t)).max())

E = psi.expectations(["ZII", "ZZI", "XXI"])            # (4, 3), one pass
check("expectations(): <Z0> = cos 2t, <X0 X1> = sin 2t",
      max(np.abs(E[:, 0] - np.cos(2 * t)).max(), np.abs(E[:, 2] - np.sin(2 * t)).max()))
check("expectation_z(): (batch, qubits)", np.abs(psi.expectation_z()[:, 1] - np.cos(2 * t)).max())

shots = psi.sample(2000, qubits=[0], seed=7)           # (4, 2000) outcomes of qubit 0
check("sample(): frequency of 1 ~ sin^2 t", np.abs(shots.mean(axis=1) - np.sin(t) ** 2).max(), 0.04)
hist = psi.counts(1000, seed=7)                        # list of {basis index: count}
check("counts(): only |000> and |110>", float(any(k not in (0, 6) for h in hist for k in h)), 0)

H = qc.PauliHamiltonian(3, [("ZZI", 1.0), ("XII", 0.5)])
check("PauliHamiltonian: <H> = 1 + 0.5 <X0> = 1", np.abs(psi.expectation(H) - 1.0).max())

# --- comparing states -------------------------------------------------------------
print("\n--- comparing states")
zero = qc.QuantumState(3)
check("fidelity with |000> = cos^2 t", np.abs(psi.fidelity(zero) - np.cos(t) ** 2).max())
K = qc.QuantumState.kernel_matrix(psi, psi)            # (4, 4)
check("kernel_matrix = cos^2(t_i - t_j)", np.abs(K - np.cos(t[:, None] - t[None, :]) ** 2).max())
check("entanglement entropy of qubit 0 for t = 1.0",
      np.abs(psi.entanglement_entropy([0])[2] - (-(np.cos(1.0) ** 2) * math.log2(np.cos(1.0) ** 2)
                                                 - (np.sin(1.0) ** 2) * math.log2(np.sin(1.0) ** 2))), 1e-8)
rho = psi.reduced_density_matrices([0, 1])             # (4, 4, 4) NumPy density matrices
check("reduced_density_matrices: trace 1", np.abs(np.trace(rho, axis1=1, axis2=2) - 1).max())

# --- circuits -------------------------------------------------------------------
print("\n--- circuits")
c = qc.Circuit(2)
c.ry(0, qc.input(0)).ry(0, qc.weight(0)).ry(1, qc.weight(1)).cx(0, 1)
w = np.array([0.3, -0.8])
x = np.array([[0.0], [0.5], [1.0]])                    # (batch, num_inputs)
vals = c.forward(["ZI", "IZ"], weights=w, inputs=x)    # (3, 2); starts from |00> with batch 3
a = x[:, 0] + w[0]
check("forward(): <Z0> = cos(x + w0), <Z1> = cos(x + w0) cos w1",
      max(np.abs(vals[:, 0] - np.cos(a)).max(), np.abs(vals[:, 1] - np.cos(a) * np.cos(w[1])).max()))

g = c.value_and_grad("IZ", weights=w, inputs=x)
check("value_and_grad(): d/dw0, d/dw1, d/dx",
      max(np.abs(g.d_weights[:, 0] + np.sin(a) * np.cos(w[1])).max(),
          np.abs(g.d_weights[:, 1] + np.cos(a) * np.sin(w[1])).max(),
          np.abs(g.d_inputs[:, 0] + np.sin(a) * np.cos(w[1])).max()))

up = np.array([[1.0, 2.0]] * 3)                        # dL/d<O_k>_b
gv = c.vjp(["ZI", "IZ"], up, weights=w, inputs=x)
gp = c.parameter_shift(["ZI", "IZ"], up, weights=w, inputs=x)
check("vjp() = parameter_shift()", np.abs(gv.sum_weights() - gp.sum_weights()).max(), 1e-12)

state = qc.QuantumState(2, batch=3)
c.run(state, weights=w, inputs=x)                      # in place
check("run() then expectations() = forward()", np.abs(state.expectations(["ZI", "IZ"]) - vals).max())

# --- noise ----------------------------------------------------------------------
print("\n--- noise")
nc = qc.Circuit(1).ry(0, qc.weight(0)).amplitude_damping(0, 0.3)
exact = 1 - 2 * 0.7 * math.sin(0.55) ** 2
zd = nc.forward(["Z"], weights=[1.1], density_matrix=True)          # exact
nc.set_seed(5)
zt = nc.forward(["Z"], weights=[1.1], init=qc.QuantumState(1, batch=20000))   # trajectories
check("density matrix <Z> exact", abs(zd[0, 0] - exact))
check("20000 trajectories ~ exact", abs(zt.mean() - exact), 0.03)
gn = nc.parameter_shift(["Z"], [[1.0]], weights=[1.1], density_matrix=True)
check("parameter shift through the channel", abs(gn.d_weights[0, 0] + 0.7 * math.sin(1.1)))

# --- PyTorch ----------------------------------------------------------------------
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    print("\n--- PyTorch")
    from quantumcuda.nn import QuantumLayer

    torch.set_default_dtype(torch.float64)
    circ = qc.Circuit(3).angle_encoding([0, 1, 2])
    for q in range(3):
        circ.ry(q, qc.weight(q))
    circ.cx(0, 1).cx(1, 2)
    layer = QuantumLayer(circ, ["ZII", "IZI", "IIZ"])
    model = torch.nn.Sequential(layer, torch.nn.Linear(3, 1))
    xb = torch.rand(8, 3, requires_grad=True)
    out = model(xb)                                    # (8, 1)
    out.sum().backward()                               # adjoint backward through the circuit
    check("QuantumLayer output shape and gradients", float(out.shape != (8, 1) or layer.weight.grad is None
                                                           or xb.grad is None), 0)
    print(" ", layer)

print("\nAll checks passed" if failures == 0 else f"\n{failures} CHECKS FAILED")
raise SystemExit(failures != 0)
