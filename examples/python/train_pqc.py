"""Train a parameterized quantum circuit (PQC) classifier with PyTorch.

The same task as ``train_pqc.cu`` in the repository root: the "two moons" data
set, a 4-qubit circuit that re-uploads the two input features before every
layer, and the class probability ``sigmoid(a * <Z_0> + b)``. Here the circuit
is a ``torch.nn.Module`` (``quantumcuda.nn.QuantumLayer``), the classical head
is a ``torch.nn.Linear(1, 1)``, and PyTorch's autograd, loss and optimizer do
the rest: the backward pass of the quantum layer is one adjoint sweep
(``Circuit.vjp``) for the whole mini-batch.

Run from the repository root after building the module (see TUTORIAL.md):

    python examples/python/train_pqc.py
    python examples/python/train_pqc.py --noise 0.02   # noisy circuit

Options: --qubits --layers --epochs --batch --lr --seed --noise. With
``--noise p`` every layer ends with a depolarizing channel of strength p on
every qubit; the layer then simulates density matrices and differentiates with
the parameter-shift rule.
"""

import argparse
import math
import time

import numpy as np
import torch

import quantumcuda as qc
from quantumcuda.nn import QuantumLayer


# ------------------------------------------------------------------ 1. data
def make_moons(n, noise, rng):
    """Two interleaved half circles with Gaussian noise, scaled to about [-1, 1]^2."""
    t = rng.uniform(0.0, math.pi, n)
    y = rng.integers(0, 2, n)
    x0 = np.where(y == 0, np.cos(t), 1.0 - np.cos(t))
    x1 = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    x = np.stack([x0, x1], axis=1) + noise * rng.normal(size=(n, 2))
    x = (x - np.array([0.5, 0.25])) / np.array([1.5, 0.75])
    return torch.tensor(x), torch.tensor(y, dtype=torch.float64)


# ------------------------------------------------------------------ 2. circuit
def make_circuit(qubits, layers, noise=0.0):
    """Data re-uploading: RY(1.5 x_{q mod 2}) on every qubit, then trainable RY
    and RZ on every qubit, then a ring of CZ gates; repeated ``layers`` times."""
    c = qc.Circuit(qubits)
    k = 0
    for _ in range(layers):
        for q in range(qubits):
            c.ry(q, qc.input(q % 2, 1.5))
        for q in range(qubits):
            c.ry(q, qc.weight(k))
            c.rz(q, qc.weight(k + 1))
            k += 2
        for q in range(qubits):
            c.cz(q, (q + 1) % qubits)
        if noise > 0:
            for q in range(qubits):
                c.depolarizing(q, noise)
    return c


# ------------------------------------------------------------------ 3. model
class Classifier(torch.nn.Module):
    """logit = a * <Z_0> + b, with <Z_0> from the quantum layer."""

    def __init__(self, circuit, density_matrix=False):
        super().__init__()
        n = circuit.num_qubits
        init = 0.1 * torch.randn(circuit.num_weights, dtype=torch.float64)   # start near the identity
        self.quantum = QuantumLayer(circuit, ["Z" + "I" * (n - 1)], density_matrix=density_matrix, init=init)
        self.head = torch.nn.Linear(1, 1, dtype=torch.float64)
        with torch.no_grad():
            self.head.weight.fill_(2.0)
            self.head.bias.zero_()

    def forward(self, x):
        return self.head(self.quantum(x)).squeeze(1)   # logits, shape (batch,)


def accuracy(model, x, y):
    with torch.no_grad():
        return ((model(x) > 0).double() == y).double().mean().item()


# ------------------------------------------------------------------ 4. gradient check
def check_gradient(model, x, y):
    """The layer's gradient of the loss against an independent method: the
    parameter-shift rule for the adjoint layer, central finite differences of
    the loss for the parameter-shift (noisy) layer."""
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.zero_grad()
    loss_fn(model(x), y).backward()
    g = model.quantum.weight.grad.clone()
    model.zero_grad()
    w = model.quantum.weight
    method = model.quantum.diff_method
    if method == "adjoint":
        model.quantum.diff_method = "parameter_shift"
        loss_fn(model(x), y).backward()
        ref, other = w.grad.clone(), "parameter shift"
        model.quantum.diff_method = method
        model.zero_grad()
    else:
        ref, other, h = g.clone(), "finite differences", 1e-5
        with torch.no_grad():
            for k in range(len(w)):
                w[k] += h
                up = loss_fn(model(x), y).item()
                w[k] -= 2 * h
                down = loss_fn(model(x), y).item()
                w[k] += h
                ref[k] = (up - down) / (2 * h)
    err = (g - ref).abs().max().item()
    print(f"gradient check on {len(y)} samples: {method} vs {other}, max difference {err:.1e}")
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.0, help="depolarizing strength per qubit and layer")
    args = ap.parse_args()

    print(qc.backend_info())
    # The simulator computes in double precision; make torch's parameters
    # (the Linear head, the optimizer state) double too.
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    x_train, y_train = make_moons(300, 0.1, rng)
    x_test, y_test = make_moons(200, 0.1, rng)

    circuit = make_circuit(args.qubits, args.layers, args.noise)
    model = Classifier(circuit, density_matrix=args.noise > 0)
    print(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params} trainable parameters, {len(x_train)} training and {len(x_test)} test points")

    err = check_gradient(model, x_train[:16], y_train[:16])

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train), batch_size=args.batch, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    t0 = time.perf_counter()
    print(f"\n{'epoch':>6} {'loss':>10} {'train acc':>10} {'test acc':>10}")
    for epoch in range(1, args.epochs + 1):
        total, batches = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()          # the quantum layer runs one adjoint sweep here
            opt.step()
            total += loss.item()
            batches += 1
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"{epoch:6d} {total / batches:10.4f} {accuracy(model, x_train, y_train):10.3f} "
                  f"{accuracy(model, x_test, y_test):10.3f}")
    secs = time.perf_counter() - t0
    acc = accuracy(model, x_test, y_test)
    print(f"\ntrained in {secs:.2f} s; test accuracy {100 * acc:.1f}%")

    # the trained model is an ordinary state_dict: save it and load it back
    state = model.state_dict()
    clone = Classifier(make_circuit(args.qubits, args.layers, args.noise), density_matrix=args.noise > 0)
    clone.load_state_dict(state)
    assert torch.allclose(clone(x_test), model(x_test))

    tol = 1e-6 if qc.real_dtype() == np.float64 else 2e-2
    ok = err < tol and acc >= 0.85
    print("OK" if ok else "FAILED (gradient check or accuracy below 85%)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
