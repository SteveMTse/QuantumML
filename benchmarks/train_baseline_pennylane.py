"""PennyLane (lightning.qubit, adjoint) port of train_pqc.cu, for timing.

Same model and schedule as train_pqc: two-moons data (300 train, 200 test,
noise 0.1, same rescaling), L = 3 layers of [RY(1.5 x_{q mod 2}) on every qubit,
trainable RY and RZ on every qubit, ring of CZ], p = sigmoid(a <Z_0> + b),
binary cross-entropy, Adam (lr 0.05), mini-batches of 32, 40 epochs, accuracy
on the train and test sets after epochs 1, 5, 10, ..., 40 (inside the timed
region, as in train_pqc). The data set is drawn with NumPy instead of
std::mt19937_64, so individual points differ; the timing does not depend on them.

  python train_baseline_pennylane.py --qubits 12 --seed 0
"""
import argparse
import time

import numpy as onp
import pennylane as qml
from pennylane import numpy as np


def make_moons(n, noise, rng):
    t = rng.uniform(0, onp.pi, n)
    lab = rng.integers(0, 2, n)
    x0 = onp.where(lab == 0, onp.cos(t), 1 - onp.cos(t)) + rng.normal(0, noise, n)
    x1 = onp.where(lab == 0, onp.sin(t), 0.5 - onp.sin(t)) + rng.normal(0, noise, n)
    return onp.c_[(x0 - 0.5) / 1.5, (x1 - 0.25) / 0.75], lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    o = ap.parse_args()
    n, L = o.qubits, o.layers
    rng = onp.random.default_rng(o.seed)
    Xtr, ytr = make_moons(300, 0.1, rng)
    Xte, yte = make_moons(200, 0.1, rng)

    dev = qml.device("lightning.qubit", wires=n)

    @qml.qnode(dev, diff_method="adjoint")
    def circuit(w, X):
        k = 0
        for _ in range(L):
            for q in range(n):
                qml.RY(1.5 * X[:, q % 2], wires=q)
            for q in range(n):
                qml.RY(w[k], wires=q)
                qml.RZ(w[k + 1], wires=q)
                k += 2
            for q in range(n):
                qml.CZ(wires=[q, (q + 1) % n])
        return qml.expval(qml.PauliZ(0))

    def sigmoid(t):
        return 1 / (1 + np.exp(-t))

    def loss(w, a, b, X, y):
        p = sigmoid(a * circuit(w, X) + b)
        return -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))

    def accuracy(w, a, b, X, y):
        p = sigmoid(a * onp.asarray(circuit(w, X)) + b)
        return float(onp.mean((p > 0.5) == (y == 1)))

    w = np.array(rng.normal(0, 0.1, 2 * n * L), requires_grad=True)
    a = np.array(2.0, requires_grad=True)
    b = np.array(0.0, requires_grad=True)
    opt = qml.AdamOptimizer(stepsize=o.lr)
    order = onp.arange(len(ytr))
    print(f"model: {n} qubits, {L} layers, {2 * n * L} circuit weights + 2 classical", flush=True)
    print(f"\n{'epoch':>6} {'loss':>10} {'train acc':>10} {'test acc':>10}", flush=True)
    t0 = time.perf_counter()
    for epoch in range(1, o.epochs + 1):
        rng.shuffle(order)
        tot, nb = 0.0, 0
        for s in range(0, len(ytr), o.batch):
            idx = order[s:s + o.batch]
            X = np.array(Xtr[idx], requires_grad=False)
            y = np.array(ytr[idx], requires_grad=False)
            (w, a, b, _, _), lv = opt.step_and_cost(loss, w, a, b, X, y)
            tot += float(lv)
            nb += 1
        if epoch == 1 or epoch % 5 == 0 or epoch == o.epochs:
            print(f"{epoch:6d} {tot / nb:10.4f} {accuracy(w, a, b, Xtr, ytr):10.3f} {accuracy(w, a, b, Xte, yte):10.3f}", flush=True)
    secs = time.perf_counter() - t0
    print(f"\ntrained in {secs:.2f} s ({o.epochs} epochs); test accuracy {100 * accuracy(w, a, b, Xte, yte):.1f}%", flush=True)


if __name__ == "__main__":
    main()
