#!/usr/bin/env python3
"""Independent reference for bench_pqc.cu.

Re-implements the same PQC (RY, RZ on every qubit, CNOT ladder, L layers) and
the transverse-field Ising observable in NumPy, then

  1. compares the energy, the full parameter-shift gradient and the final
     state vector with the values written by `bench_pqc --dump FILE`, and
  2. times NumPy (vectorized over the batch) and, if installed, Qiskit Aer
     on the same circuit, for a baseline.

Usage:  ./bench_pqc --dump pqc.txt && python3 bench_pqc_reference.py pqc.txt
"""
import math
import sys
import time

import numpy as np


def params(n, layers):
    return np.array([math.pi * math.sin(1.234 * k + 0.5) for k in range(2 * n * layers)])


def rz_ry(theta, phi):
    """RZ(phi) @ RY(theta), batched: theta, phi of shape (B,) -> (B, 2, 2)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    em, ep = np.exp(-0.5j * phi), np.exp(0.5j * phi)
    return np.stack([np.stack([em * c, -em * s], -1), np.stack([ep * s, ep * c], -1)], -2)


def run_circuit(P, n, layers):
    """P: (B, num_params). Returns states of shape (B, 2, ..., 2); axis 1+q is
    qubit q, so qubit 0 is the most significant bit (as in QuantumCuda)."""
    B = P.shape[0]
    psi = np.zeros((B,) + (2,) * n, dtype=complex)
    psi[(slice(None),) + (0,) * n] = 1
    for l in range(layers):
        for q in range(n):
            k = (l * n + q) * 2
            U = rz_ry(P[:, k], P[:, k + 1])
            v = np.moveaxis(psi, 1 + q, 1).reshape(B, 2, -1)
            v = U @ v
            psi = np.moveaxis(v.reshape((B, 2) + (2,) * (n - 1)), 1, 1 + q)
        for q in range(n - 1):  # CNOT q -> q+1
            sl = [slice(None)] * (n + 1)
            sl[1 + q] = 1
            sub = psi[tuple(sl)]
            psi[tuple(sl)] = np.flip(sub, axis=1 + q).copy()  # target axis shifts down by one
    return psi


def energy(psi, n):
    """<H>, H = sum_i Z_i Z_{i+1} + 0.7 sum_i X_i, per batch entry."""
    B = psi.shape[0]
    prob = np.abs(psi) ** 2
    z = np.array([1.0, -1.0])
    E = np.zeros(B)
    for i in range(n - 1):
        shape = [1] * (n + 1)
        shape[1 + i] = 2
        zi = z.reshape(shape)
        shape = [1] * (n + 1)
        shape[2 + i] = 2
        zj = z.reshape(shape)
        E += (prob * zi * zj).reshape(B, -1).sum(1)
    for i in range(n):
        E += 0.7 * np.real((np.conj(psi) * np.flip(psi, axis=1 + i)).reshape(B, -1).sum(1))
    return E


def shifted(p):
    S = np.repeat(p[None, :], 2 * len(p), axis=0)
    for k in range(len(p)):
        S[2 * k, k] += math.pi / 2
        S[2 * k + 1, k] -= math.pi / 2
    return S


def median_time(f, reps=5):
    f()
    t = []
    for _ in range(reps):
        a = time.perf_counter()
        f()
        t.append(time.perf_counter() - a)
    return sorted(t)[len(t) // 2]


def read_dump(path):
    d = {}
    with open(path) as f:
        for line in f:
            key, *vals = line.split()
            d[key] = np.array([float(v) for v in vals])
    return d


def main():
    dump = read_dump(sys.argv[1]) if len(sys.argv) > 1 else None
    n = int(dump["qubits"][0]) if dump else 10
    layers = int(dump["layers"][0]) if dump else 10
    p = params(n, layers)
    S = shifted(p)
    print(f"NumPy reference: {n} qubits, {layers} layers, {len(p)} parameters")

    psi = run_circuit(p[None, :], n, layers)
    E = energy(psi, n)[0]
    g = (lambda e: (e[0::2] - e[1::2]) / 2)(energy(run_circuit(S, n, layers), n))
    print(f"  <H> = {E:.15f}")

    failures = 0
    if dump:
        def check(name, err, tol):
            nonlocal failures
            ok = err <= tol
            failures += not ok
            print(f"  [{' ok ' if ok else 'FAIL'}] {name:<40} max |diff| = {err:.2e} (tol {tol:.0e})")

        check("energy vs QuantumCuda", abs(E - dump["energy"][0]), 1e-12)
        check("parameter-shift gradient vs QuantumCuda", np.max(np.abs(g - dump["gradient"])), 1e-12)
        st = dump["state"][0::2] + 1j * dump["state"][1::2]
        check("final state vector vs QuantumCuda", np.max(np.abs(psi.reshape(-1) - st)), 1e-12)

    print("\nTimings (median):")
    t1 = median_time(lambda: energy(run_circuit(p[None, :], n, layers), n))
    print(f"  NumPy   forward + <H>, 1 circuit                {t1 * 1e3:9.2f} ms")
    tg = median_time(lambda: energy(run_circuit(S, n, layers), n), reps=3)
    print(f"  NumPy   gradient, {len(S)} circuits as one batch      {tg * 1e3:9.2f} ms")

    try:
        from qiskit import QuantumCircuit
        from qiskit.circuit import ParameterVector
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_aer.primitives import EstimatorV2
    except ImportError:
        print("  (Qiskit Aer not installed: pip install qiskit qiskit-aer for an extra baseline)")
        return failures

    th = ParameterVector("t", len(p))
    qc = QuantumCircuit(n)
    for l in range(layers):
        for q in range(n):
            k = (l * n + q) * 2
            qc.ry(th[k], q)
            qc.rz(th[k + 1], q)
        for q in range(n - 1):
            qc.cx(q, q + 1)
    H = SparsePauliOp.from_sparse_list(
        [("ZZ", [i, i + 1], 1.0) for i in range(n - 1)] + [("X", [i], 0.7) for i in range(n)], num_qubits=n)
    est = EstimatorV2(options={"default_precision": 0.0, "backend_options": {"method": "statevector"}})
    run = lambda vals: est.run([(qc, H, vals)]).result()[0].data.evs
    Ea = float(run(p))
    if dump:
        check("Qiskit Aer energy vs QuantumCuda", abs(Ea - dump["energy"][0]), 1e-10)
    ta = median_time(lambda: run(p))
    print(f"  Aer     forward + <H>, 1 circuit                {ta * 1e3:9.2f} ms")
    tag = median_time(lambda: run(S), reps=3)
    print(f"  Aer     gradient, {len(S)} circuits (one Estimator call) {tag * 1e3:9.2f} ms")
    return failures


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
