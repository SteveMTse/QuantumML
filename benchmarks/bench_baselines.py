"""Qiskit Aer and PennyLane Lightning baselines for the paper.

Same circuit, parameters and observable as paper_bench.cu:
  hardware-efficient ansatz, L layers of RY(q), RZ(q) on every qubit then CNOT(q, q+1),
  theta_k = pi sin(1.234 k + 0.5),  H = sum Z_i Z_{i+1} + 0.7 sum X_i.
Output lines have the format of paper_bench.cu:
  <experiment> n=<n> B=<B> L=<L> t=<s1>,<s2>,...
plus "energy n=<n> e=<value>" and, with --state-dir, state_n<n>.txt in
QuantumCuda's qubit order (qubit 0 = most significant bit).

  qiskit    : qiskit_aer.primitives.EstimatorV2, exact expectation values
              (default_precision 0), a batch is one PUB with a parameter array;
              "grad" is the parameter-shift rule evaluated as ONE batched PUB of
              2P parameter sets (Aer has no adjoint method).
  pennylane : lightning.qubit, diff_method="adjoint", a batch uses parameter
              broadcasting; "grad" is qml.grad (adjoint).
"""
import argparse
import math
import os
import sys
import time

import numpy as np


def params(n, L):
    k = np.arange(2 * n * L)
    return np.pi * np.sin(1.234 * k + 0.5)


def batch_weights(p, B):
    w = np.tile(p, (B, 1))
    w[:, 0] += 1e-3 * np.arange(B)
    return w


def samples(f, reps):
    for _ in range(3):
        f()
    t = []
    for _ in range(reps):
        a = time.perf_counter()
        f()
        t.append(time.perf_counter() - a)
    return t


def emit(exp, n, B, L, t):
    print(f"{exp} n={n} B={B} L={L} t=" + ",".join(f"{x:.9g}" for x in t), flush=True)


# --------------------------------------------------------------------------- Qiskit
class QiskitBench:
    name = "qiskit"

    def __init__(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit import ParameterVector
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_aer.primitives import EstimatorV2

        self.QuantumCircuit, self.ParameterVector, self.SparsePauliOp = QuantumCircuit, ParameterVector, SparsePauliOp
        self.est = EstimatorV2(options={"default_precision": 0.0, "backend_options": {"method": "statevector"}})

    def circuit(self, n, L):
        th = self.ParameterVector("t", 2 * n * L)
        c = self.QuantumCircuit(n)
        for l in range(L):
            for q in range(n):
                c.ry(th[(l * n + q) * 2], q)
                c.rz(th[(l * n + q) * 2 + 1], q)
            for q in range(n - 1):
                c.cx(q, q + 1)
        return c

    def hamiltonian(self, n):
        terms = [("ZZ", [i, i + 1], 1.0) for i in range(n - 1)] + [("X", [i], 0.7) for i in range(n)]
        return self.SparsePauliOp.from_sparse_list(terms, num_qubits=n)

    def setup(self, n, L):
        c, H = self.circuit(n, L), self.hamiltonian(n)
        self.c, self.H = c, H
        return lambda w: np.asarray(self.est.run([(c, H, w)]).result()[0].data.evs)

    def grad_fn(self, n, L):
        f = self.setup(n, L)

        def g(p):
            P = len(p)
            shifts = np.tile(p, (2 * P, 1))
            shifts[np.arange(P), np.arange(P)] += np.pi / 2
            shifts[P + np.arange(P), np.arange(P)] -= np.pi / 2
            ev = f(shifts)
            return 0.5 * (ev[:P] - ev[P:])
        return g

    def state(self, n, L, p):
        from qiskit.quantum_info import Statevector
        c = self.circuit(n, L).assign_parameters(p)
        v = np.asarray(Statevector(c).data)
        # Qiskit: qubit 0 = least significant bit -> reverse to QuantumCuda order
        return v.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)


# --------------------------------------------------------------------------- PennyLane
class PennyLaneBench:
    name = "pennylane"

    def __init__(self):
        import pennylane as qml
        from pennylane import numpy as pnp
        self.qml, self.pnp = qml, pnp

    def hamiltonian(self, n):
        qml = self.qml
        coeffs = [1.0] * (n - 1) + [0.7] * n
        ops = [qml.PauliZ(i) @ qml.PauliZ(i + 1) for i in range(n - 1)] + [qml.PauliX(i) for i in range(n)]
        return qml.Hamiltonian(coeffs, ops)

    def qnode(self, n, L, measure, diff="adjoint"):
        qml = self.qml
        dev = qml.device("lightning.qubit", wires=n)

        @qml.qnode(dev, diff_method=diff)
        def f(w):
            for l in range(L):
                for q in range(n):
                    qml.RY(w[..., (l * n + q) * 2], wires=q)
                    qml.RZ(w[..., (l * n + q) * 2 + 1], wires=q)
                for q in range(n - 1):
                    qml.CNOT(wires=[q, q + 1])
            return measure()
        return f

    def setup(self, n, L):
        H = self.hamiltonian(n)
        f = self.qnode(n, L, lambda: self.qml.expval(H))
        return lambda w: np.asarray(f(w))

    def grad_fn(self, n, L):
        H = self.hamiltonian(n)
        f = self.qnode(n, L, lambda: self.qml.expval(H))
        g = self.qml.grad(f)
        return lambda p: np.asarray(g(self.pnp.array(p, requires_grad=True)))

    def state(self, n, L, p):
        f = self.qnode(n, L, lambda: self.qml.state(), diff=None)
        return np.asarray(f(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("framework", choices=["qiskit", "pennylane"])
    ap.add_argument("--nmin", type=int, default=10)
    ap.add_argument("--nmax", type=int, default=15)
    ap.add_argument("--exp", default="single,batch,depth,grad,energy")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--state-dir")
    a = ap.parse_args()
    want = set(a.exp.split(","))
    fw = QiskitBench() if a.framework == "qiskit" else PennyLaneBench()
    print(f"[{fw.name}] python {sys.version.split()[0]}", flush=True)
    sizes = range(a.nmin, a.nmax + 1)

    if "single" in want:
        for n in sizes:
            f, p = fw.setup(n, 10), params(n, 10)
            emit("single", n, 1, 10, samples(lambda: f(p), a.reps))
    if "batch" in want:
        for n in (12, 15):
            f, p = fw.setup(n, 10), params(n, 10)
            for B in (1, 4, 16, 64, 256, 1024):
                w = batch_weights(p, B)
                reps = a.reps if B <= 256 else max(3, a.reps // 4)
                emit("batch", n, B, 10, samples(lambda: f(w), reps))
    if "depth" in want:
        n = 12
        for L in (1, 2, 4, 8, 16, 32, 64):
            f, p = fw.setup(n, L), params(n, L)
            emit("depth", n, 1, L, samples(lambda: f(p), a.reps))
    if "grad" in want:
        for n in sizes:
            g, p = fw.grad_fn(n, 10), params(n, 10)
            emit("grad", n, 1, 10, samples(lambda: g(p), max(3, a.reps // 4)))
    if "energy" in want:
        for n in sizes:
            f, p = fw.setup(n, 10), params(n, 10)
            print(f"energy n={n} e={float(np.ravel(f(p))[0]):.17g}", flush=True)
    if a.state_dir:
        os.makedirs(a.state_dir, exist_ok=True)
        for n in sizes:
            v = fw.state(n, 10, params(n, 10))
            np.savetxt(os.path.join(a.state_dir, f"state_n{n}.txt"), np.c_[v.real, v.imag], fmt="%.17g")
    if "gradcheck" in want:
        # gradient values for cross-checking against QuantumCuda (n = nmin only)
        n = a.nmin
        g = fw.grad_fn(n, 10)(params(n, 10))
        print(f"gradient n={n} g=" + ",".join(f"{x:.17g}" for x in g), flush=True)


if __name__ == "__main__":
    main()
