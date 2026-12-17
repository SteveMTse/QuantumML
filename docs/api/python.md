<!-- {% raw %} -->
# Python API reference

Package `quantumcuda` (install: see [INSTALL.md](../INSTALL.md)). Every entry
below has a runnable example. All examples assume

```python
import numpy as np
import quantumcuda as qc
```

and every example in this file is executed by `tests/run_doc_examples.py` before
each release.

**Conventions** (identical to the C++ API)

* Qubit 0 is the **most significant** bit of a basis index: for 3 qubits,
  index 4 = `0b100` is |100⟩ (qubit 0 in |1⟩).
* Character *q* of a Pauli string acts on qubit *q*: `"ZIX"` = Z on qubit 0, X on qubit 2.
* A `QuantumState` holds a **batch** of *B* states. State vectors are NumPy
  arrays of shape `(B, 2**n)`, density matrices `(B, 2**n, 2**n)`.
* Circuit rotations are `R_P(θ) = exp(-i θ/2 P)`. `QuantumState.apply_pauli_rotation`
  applies `exp(-i θ P)` (no factor 1/2).
* Weights are `(num_weights,)` when shared by the batch or `(B, num_weights)` per
  sample; inputs are `(B, num_inputs)`.
* Real arrays use `qc.real_dtype` (float64, or float32 in a single-precision build).

Contents

* [Module functions and constants](#module-functions-and-constants)
* [PauliHamiltonian](#paulihamiltonian)
* [QuantumState](#quantumstate): [properties](#properties), [loading and saving](#loading-and-saving), [operations](#operations), [measurements](#measurements), [comparing states](#comparing-states-and-quantum-information)
* [Param, weight, input](#param-weight-and-input)
* [Circuit](#circuit): [building](#building-a-circuit), [gates](#fixed-gates), [rotations](#parameterized-rotations), [encoding](#data-encoding), [noise](#noise-channels), [execution](#execution), [gradients](#gradients)
* [Gradient](#gradient)
* [quantumcuda.nn (PyTorch)](#quantumcudann-pytorch)

---

## Module functions and constants

### `qc.backend_info() -> str`
Which backend runs the simulation (CUDA GPUs or CPU threads) and the precision.

```python
info = qc.backend_info()
print(info)                      # e.g. "CUDA backend, 2 GPU(s), double precision"
assert "backend" in info
```

### `qc.__version__`
The package version.

```python
print(qc.__version__)            # "0.2.1"
assert qc.__version__.startswith("0.2")
```

### `qc.real_dtype`, `qc.complex_dtype`
NumPy dtypes used by this build: `float64`/`complex128` (double precision) or
`float32`/`complex64` (single-precision build).

```python
psi = qc.QuantumState(2).to_numpy()
assert psi.dtype == qc.complex_dtype
assert qc.QuantumState(2).norms().dtype == qc.real_dtype
```

### `qc.memory_stats() -> list[dict]`
Memory used by QuantumCuda's own buffers, one dict per device (`"cpu"` or a GPU
id) with keys `in_use`, `peak`, `cached`, `buffers`, `allocations`, `cache_hits` (bytes / counts).

```python
s = qc.QuantumState(16, batch=4)          # 4 x 2^16 amplitudes
for d in qc.memory_stats():
    print(d["device"], d["in_use"], d["peak"])
assert all({"device", "in_use", "peak"} <= set(d) for d in qc.memory_stats())
```

### `qc.reset_peak_memory()`
Restart the `peak` figures of `memory_stats()` from the current use.

```python
big = qc.QuantumState(18)
del big
qc.reset_peak_memory()
assert all(d["peak"] == d["in_use"] for d in qc.memory_stats())
```

### `qc.trim_memory()`
Return cached memory (CPU cache and GPU memory pools) to the system.

```python
tmp = qc.QuantumState(18, batch=2)
del tmp
qc.trim_memory()
```

---

## PauliHamiltonian

A weighted sum of Pauli strings, `H = Σ_k c_k P_k`. Coefficients may be complex.

### `qc.PauliHamiltonian(num_qubits=0, terms=None)`
`terms` is a list of `(pauli_string, coefficient)`. With `num_qubits=0` the
length of the first string sets the number of qubits.

```python
# transverse-field Ising chain on 3 qubits
H = qc.PauliHamiltonian(3, [("ZZI", 1.0), ("IZZ", 1.0), ("XII", 0.5), ("IXI", 0.5), ("IIX", 0.5)])
assert H.num_qubits == 3 and len(H) == 5
```

### `PauliHamiltonian.add_term(pauli, coef=1) -> PauliHamiltonian`
Append one term; returns the Hamiltonian, so calls chain.

```python
H = qc.PauliHamiltonian().add_term("ZZ", 1.0).add_term("XI", 0.3).add_term("IX", 0.3)
assert H.num_qubits == 2 and len(H) == 3
```

### `PauliHamiltonian.num_qubits`
Number of qubits (read-only).

```python
assert qc.PauliHamiltonian(4).num_qubits == 4
```

### `len(PauliHamiltonian)`
Number of terms.

```python
assert len(qc.PauliHamiltonian(2, [("ZZ", 1), ("XX", 1)])) == 2
```

### `PauliHamiltonian.terms`
The terms as a list of `(pauli_string, complex_coefficient)`.

```python
H = qc.PauliHamiltonian(2, [("ZZ", 1.0), ("XY", 0.5j)])
assert H.terms == [("ZZ", 1 + 0j), ("XY", 0.5j)]
```

### `PauliHamiltonian.to_matrix() -> ndarray`
Dense `2**n x 2**n` matrix (small *n* only).

```python
Z = qc.PauliHamiltonian(1, [("Z", 1.0)]).to_matrix()
assert np.allclose(Z, np.diag([1, -1]))
ZX = qc.PauliHamiltonian(2, [("ZX", 1.0)]).to_matrix()
assert np.allclose(ZX, np.kron(np.diag([1, -1]), [[0, 1], [1, 0]]))   # qubit 0 = left factor
```

### `repr(PauliHamiltonian)`

```python
print(qc.PauliHamiltonian(2, [("ZZ", 1.0), ("XI", 0.5)]))   # PauliHamiltonian(1*ZZ + 0.5*XI)
```

---

## QuantumState

A batch of *n*-qubit state vectors or density matrices, initialised to |0…0⟩.
With several GPUs the batch is split over them automatically.

### `qc.QuantumState(num_qubits, density_matrix=False, batch=1, distribute=-1)`
`distribute`: -1 automatic (a single large state vector, from 26 qubits, is split
over several GPUs), 0 never, 1 whenever possible.

```python
psi = qc.QuantumState(3)                              # one state vector |000>
rho = qc.QuantumState(2, density_matrix=True)          # one density matrix |00><00|
many = qc.QuantumState(10, batch=256)                  # 256 independent states
assert psi.to_numpy()[0, 0] == 1
assert rho.to_numpy().shape == (1, 4, 4)
assert many.batch == 256
```

### Properties

#### `QuantumState.num_qubits`, `QuantumState.dim`, `QuantumState.batch`
Number of qubits, dimension `2**n`, and number of states in the batch.

```python
s = qc.QuantumState(5, batch=3)
assert (s.num_qubits, s.dim, s.batch) == (5, 32, 3)
```

#### `QuantumState.is_state_vector`, `QuantumState.is_density_matrix`

```python
assert qc.QuantumState(2).is_state_vector
assert qc.QuantumState(2, density_matrix=True).is_density_matrix
```

#### `QuantumState.is_distributed`
True when one state vector is split over several GPUs.

```python
assert not qc.QuantumState(10).is_distributed            # small states are never split
```

#### `repr(QuantumState)`

```python
print(qc.QuantumState(4, batch=2))   # QuantumState(num_qubits=4, state vectors, batch=2)
```

### Loading and saving

#### `QuantumState.to_numpy() -> ndarray`
Amplitudes `(batch, 2**n)`, or density matrices `(batch, 2**n, 2**n)`.

```python
a = qc.QuantumState(2, batch=2).to_numpy()
assert a.shape == (2, 4) and np.allclose(a[:, 0], 1)
```

#### `QuantumState.from_numpy(array)`
Load amplitudes or density matrices (same shapes as `to_numpy`; a 1-D array
for batch 1). The data are **not** normalised.

```python
bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
s = qc.QuantumState(2)
s.from_numpy(bell)
assert np.allclose(s.to_numpy()[0], bell)

r = qc.QuantumState(1, density_matrix=True)
r.from_numpy(np.eye(2) / 2)                 # maximally mixed qubit
assert np.isclose(r.purity()[0], 0.5)
```

#### `QuantumState.copy()`, `copy.copy(s)`, `copy.deepcopy(s)`
Independent deep copy.

```python
import copy
s = qc.QuantumState(1)
t = s.copy(); u = copy.deepcopy(s)
t.apply_gate(np.array([[0, 1], [1, 0]]), [0])            # X on the copy only
assert np.isclose(abs(s.amplitude(0, 0)), 1) and np.isclose(abs(t.amplitude(0, 1)), 1)
assert np.isclose(abs(u.amplitude(0, 0)), 1)
```

#### `QuantumState.reset()`
Set every batch entry back to |0…0⟩.

```python
s = qc.QuantumState(2, batch=3)
s.apply_gate(np.array([[0, 1], [1, 0]]), [1])
s.reset()
assert np.allclose(s.to_numpy()[:, 0], 1)
```

### Operations

#### `QuantumState.apply_gate(U, targets, controls=[])`
Apply a `2**k x 2**k` unitary (k ≤ 5) to `targets`, optionally controlled.
`targets[0]` is the most significant bit of `U`. Pass a `(batch, 2**k, 2**k)`
array to apply a different matrix to each batch entry.

```python
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]])
s = qc.QuantumState(2)
s.apply_gate(H, [0])
s.apply_gate(X, [1], controls=[0])          # CNOT: Bell state (|00> + |11>)/sqrt(2)
assert np.allclose(s.to_numpy()[0], [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)])

# a different gate per batch entry: identity on entry 0, X on entry 1
b = qc.QuantumState(1, batch=2)
b.apply_gate(np.stack([np.eye(2), X]), [0])
assert np.allclose(b.to_numpy(), [[1, 0], [0, 1]])
```

#### `QuantumState.apply_pauli_rotation(pauli, theta)`
`exp(-i θ P)` for an *n*-character Pauli string; `theta` is a number or one angle
per batch entry. Note: no factor 1/2 (unlike `Circuit.rx`).

```python
s = qc.QuantumState(1)
s.apply_pauli_rotation("X", np.pi / 2)                  # exp(-i pi/2 X) = -i X
assert np.allclose(s.to_numpy()[0], [0, -1j])

b = qc.QuantumState(1, batch=2)
b.apply_pauli_rotation("Y", [0.0, np.pi / 4])           # one angle per entry
assert np.allclose(b.probabilities(1), [0.5, 0.5])
```

#### `QuantumState.evolve_hamiltonian(H, t)`
`exp(-i t H)|ψ⟩` without forming the matrix exponential.

```python
H = qc.PauliHamiltonian(1, [("X", 1.0)])
s = qc.QuantumState(1)
s.evolve_hamiltonian(H, np.pi / 4)                       # exp(-i pi/4 X)|0>
assert np.allclose(s.probabilities(), [0.5, 0.5])
```

#### `QuantumState.norms() -> ndarray`
Norm of every state vector, or trace of every density matrix, shape `(batch,)`.

```python
s = qc.QuantumState(3, batch=4)
assert np.allclose(s.norms(), 1)
```

#### `QuantumState.probabilities(b=0) -> ndarray`
All `2**n` basis-state probabilities of batch entry `b`.

```python
s = qc.QuantumState(2)
s.apply_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [1])
assert np.allclose(s.probabilities(), [0.5, 0.5, 0, 0])
```

#### `QuantumState.amplitude(b, index) -> complex`
One amplitude of batch entry `b`.

```python
s = qc.QuantumState(3)
assert s.amplitude(0, 0) == 1 and s.amplitude(0, 5) == 0
```

### Measurements

All measurement methods work on the whole batch in one pass.

#### `QuantumState.expectation(observable) -> ndarray`
`⟨O⟩` for every batch entry; `O` is a Pauli string or a `PauliHamiltonian`.

```python
s = qc.QuantumState(2)
assert np.allclose(s.expectation("ZI"), 1)
H = qc.PauliHamiltonian(2, [("ZZ", 1.0), ("XI", 0.5)])
assert np.allclose(s.expectation(H), 1.0)
```

#### `QuantumState.expectations(observables) -> ndarray`
`(batch, k)` expectation values of *k* observables in one pass.

```python
s = qc.QuantumState(2, batch=3)
v = s.expectations(["ZI", "IZ", "XX"])
assert v.shape == (3, 3) and np.allclose(v, [[1, 1, 0]] * 3)
```

#### `QuantumState.expectation_z() -> ndarray`
`(batch, n)`: ⟨Z_q⟩ of every qubit.

```python
s = qc.QuantumState(3)
s.apply_gate(np.array([[0, 1], [1, 0]]), [2])           # flip qubit 2
assert np.allclose(s.expectation_z(), [[1, 1, -1]])
```

#### `QuantumState.marginal_probabilities(qubits) -> ndarray`
`(batch, 2**m)`: the distribution of the listed qubits (`qubits[0]` is the most significant bit).

```python
s = qc.QuantumState(3)
s.apply_gate(np.array([[0, 1], [1, 0]]), [2])           # |001>
assert np.allclose(s.marginal_probabilities([2]), [[0, 1]])
assert np.allclose(s.marginal_probabilities([2, 0]), [[0, 0, 1, 0]])   # qubit 2 is now the high bit
```

#### `QuantumState.sample(shots, qubits=[], seed=None) -> ndarray`
`(batch, shots)` measurement outcomes (basis-state indices over all qubits or
the listed ones). The state is unchanged. A fixed `seed` reproduces the samples exactly.

```python
s = qc.QuantumState(2)
s.apply_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
x = s.sample(1000, seed=7)
assert x.shape == (1, 1000) and set(np.unique(x)) <= {0, 2}
assert np.array_equal(x, s.sample(1000, seed=7))         # reproducible
```

#### `QuantumState.counts(shots, qubits=[], seed=None) -> list[dict]`
One `{outcome: count}` dict per batch entry.

```python
s = qc.QuantumState(1)
s.apply_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
c = s.counts(10000, seed=1)[0]
assert sum(c.values()) == 10000 and abs(c[0] - 5000) < 300
```

#### `QuantumState.measure(qubits, seed=None) -> ndarray`
Projective measurement of the listed qubits: one outcome per batch entry; the
states collapse and are renormalised.

```python
s = qc.QuantumState(2)
s.apply_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
s.apply_gate(np.array([[0, 1], [1, 0]]), [1], controls=[0])   # Bell state
m = s.measure([0], seed=3)[0]
assert np.allclose(s.expectation_z()[0], [1 - 2 * m] * 2)       # qubit 1 follows qubit 0
```

#### `QuantumState.project(qubits, outcomes) -> ndarray`
Post-select the listed qubits on the given outcome (one value, or one per batch
entry); renormalises and returns the probability of the outcome.

```python
s = qc.QuantumState(2)
s.apply_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
p = s.project([0], [1])
assert np.allclose(p, 0.5) and np.allclose(s.to_numpy()[0], [0, 0, 1, 0])
```

### Comparing states and quantum information

Pairwise methods work per batch entry; a state with batch 1 is broadcast against
a batched one. Entropies use base-2 logarithms unless `base` is given.

#### `QuantumState.overlap(other) -> ndarray`
`⟨ψ|φ⟩` (state vectors), `tr(ρσ)` (density matrices) or `⟨ψ|ρ|ψ⟩` (mixed).

```python
a = qc.QuantumState(1); b = qc.QuantumState(1)
b.apply_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
assert np.allclose(a.overlap(b), 1 / np.sqrt(2))
```

#### `QuantumState.fidelity(other) -> ndarray`
`|⟨ψ|φ⟩|²`, `⟨ψ|ρ|ψ⟩`, or the Uhlmann fidelity of two density matrices.

```python
a = qc.QuantumState(1); b = qc.QuantumState(1)
b.apply_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
assert np.allclose(a.fidelity(b), 0.5)
```

#### `QuantumState.trace_distance(other) -> ndarray`
`½‖ρ − σ‖₁`.

```python
a = qc.QuantumState(1); b = qc.QuantumState(1)
b.apply_gate(np.array([[0, 1], [1, 0]]), [0])           # orthogonal states
assert np.allclose(a.trace_distance(b), 1)
```

#### `qc.QuantumState.gram_matrix(A, B) -> ndarray` (static)
`G[i, j] = ⟨a_i|b_j⟩` (or `tr(a_i b_j)`) for all pairs of two batches, in one matrix product.

```python
A = qc.QuantumState(1, batch=2); B = qc.QuantumState(1, batch=3)
A.apply_gate(np.stack([np.eye(2), [[0, 1], [1, 0]]]), [0])  # A = {|0>, |1>}
G = qc.QuantumState.gram_matrix(A, B)                       # B = three copies of |0>
assert G.shape == (2, 3) and np.allclose(G, [[1, 1, 1], [0, 0, 0]])
```

#### `qc.QuantumState.kernel_matrix(A, B) -> ndarray` (static)
Quantum kernel `K[i, j] = |⟨a_i|b_j⟩|²` (or `tr(a_i b_j)`), e.g. for kernel SVMs.

```python
x = np.array([[0.1], [0.5], [2.0]])
enc = qc.Circuit(1).angle_encoding([0])
S = qc.QuantumState(1, batch=3)
enc.run(S, inputs=x)
K = qc.QuantumState.kernel_matrix(S, S)
assert np.allclose(np.diag(K), 1) and np.allclose(K, K.T)
assert np.isclose(K[0, 1], np.cos((0.5 - 0.1) / 2) ** 2)
```

#### `QuantumState.partial_trace(keep) -> QuantumState`
Density matrices of the kept qubits (in the order given) as a new state.

```python
s = qc.QuantumState(2)
s.apply_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
s.apply_gate(np.array([[0, 1], [1, 0]]), [1], controls=[0])   # Bell state
r = s.partial_trace([0])
assert r.is_density_matrix and np.allclose(r.to_numpy()[0], np.eye(2) / 2)
```

#### `QuantumState.reduced_density_matrices(keep) -> ndarray`
The same reduced states as a NumPy array `(batch, 2**k, 2**k)`.

```python
s = qc.QuantumState(3, batch=2)
rho = s.reduced_density_matrices([1, 2])
assert rho.shape == (2, 4, 4) and np.allclose(rho[:, 0, 0], 1)
```

#### `QuantumState.density_matrices() -> ndarray`
`(batch, 2**n, 2**n)`; `|ψ⟩⟨ψ|` for state vectors.

```python
s = qc.QuantumState(1)
s.apply_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
assert np.allclose(s.density_matrices()[0], np.full((2, 2), 0.5))
```

#### `QuantumState.purity() -> ndarray`
`tr(ρ²)`.

```python
r = qc.QuantumState(1, density_matrix=True)
assert np.allclose(r.purity(), 1)
r.from_numpy(np.eye(2) / 2)
assert np.allclose(r.purity(), 0.5)
```

#### `QuantumState.von_neumann_entropy(base=2) -> ndarray`
`−tr(ρ log ρ)`.

```python
r = qc.QuantumState(2, density_matrix=True)
r.from_numpy(np.eye(4) / 4)
assert np.allclose(r.von_neumann_entropy(), 2)            # 2 bits
assert np.allclose(r.von_neumann_entropy(base=np.e), 2 * np.log(2))
```

#### `QuantumState.renyi_entropy(alpha, base=2) -> ndarray`
`log(tr ρ^α) / (1 − α)`; α = 1 gives the von Neumann entropy.

```python
r = qc.QuantumState(1, density_matrix=True)
r.from_numpy(np.diag([0.75, 0.25]))
assert np.allclose(r.renyi_entropy(2), -np.log2(0.75**2 + 0.25**2))
```

#### `QuantumState.entanglement_entropy(subsystem, alpha=1, base=2) -> ndarray`
Entropy of the reduced state of `subsystem` (entanglement entropy for pure states).

```python
s = qc.QuantumState(2)
s.apply_gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
s.apply_gate(np.array([[0, 1], [1, 0]]), [1], controls=[0])   # Bell state: 1 ebit
assert np.allclose(s.entanglement_entropy([0]), 1)
```

---

## Param, weight and input

A rotation angle is `θ = scale · value + shift`, where *value* is a trainable
weight, an input feature (one per batch entry) or 0 (a fixed angle).

### `qc.weight(i, scale=1, shift=0) -> Param`, `qc.Param.weight(...)`
Trainable angle `scale · weights[i] + shift`.

```python
c = qc.Circuit(1).ry(0, qc.weight(0))
v = c.forward("Z", weights=[np.pi])
assert np.allclose(v, -1)
```

### `qc.input(i, scale=1, shift=0) -> Param`, `qc.Param.input(...)`
Data angle `scale · inputs[b, i] + shift`, one value per batch entry.

```python
c = qc.Circuit(1).ry(0, qc.input(0, scale=2.0))
v = c.forward("Z", inputs=np.array([[0.0], [np.pi / 4]]))   # angles 0 and pi/2
assert np.allclose(v[:, 0], [1, 0], atol=1e-12)
```

### `qc.Param(angle)`
A fixed angle. Plain numbers convert automatically.

```python
c1 = qc.Circuit(1).rx(0, qc.Param(np.pi))
c2 = qc.Circuit(1).rx(0, np.pi)                  # same thing
assert np.allclose(c1.forward("Z"), c2.forward("Z")) and np.allclose(c1.forward("Z"), -1)
print(qc.Param(0.5), qc.weight(2, scale=0.5))    # Param(0.5) weight(2, scale=0.5, shift=0)
```

---

## Circuit

A parameterized circuit of gates, rotations (fixed, weight or input angles) and
noise channels. Builder methods return the circuit, so calls chain. A circuit
is compiled once and then runs a whole batch per call.

### Building a circuit

#### `qc.Circuit(num_qubits)`, `qc.Circuit(other)`

```python
c = qc.Circuit(3).h(0).cx(0, 1).cx(1, 2)          # GHZ state
d = qc.Circuit(c)                                 # independent copy
d.x(0)
assert len(c) == 3 and len(d) == 4
```

#### `Circuit.num_qubits`, `len(Circuit)`

```python
c = qc.Circuit(4).h(0).h(1)
assert c.num_qubits == 4 and len(c) == 2
```

#### `Circuit.num_weights`, `Circuit.num_inputs` (read / write)
Inferred from the largest index used; assign to declare more.

```python
c = qc.Circuit(2).ry(0, qc.weight(3)).rx(1, qc.input(1))
assert (c.num_weights, c.num_inputs) == (4, 2)
c.num_weights = 10                                # reserve extra weights
assert c.num_weights == 10
```

#### `Circuit.num_parameterized`
Number of rotation operations (with a weight, input or fixed angle); fixed gates
such as `h` or `cx` are not counted.

```python
c = qc.Circuit(2).ry(0, qc.weight(0)).rz(1, 0.3).rx(1, qc.input(0)).cx(0, 1)
assert c.num_parameterized == 3
```

#### `Circuit.append(other) -> Circuit`
Append all operations of another circuit on the same qubits.

```python
enc = qc.Circuit(2).angle_encoding([0, 1])
ans = qc.Circuit(2).ry(0, qc.weight(0)).cx(0, 1)
model = qc.Circuit(2).append(enc).append(ans)
assert len(model) == 4 and model.num_inputs == 2 and model.num_weights == 1
```

#### `Circuit.has_noise()`

```python
assert not qc.Circuit(1).h(0).has_noise()
assert qc.Circuit(1).depolarizing(0, 0.1).has_noise()
```

#### `Circuit.set_seed(seed)`
Seed of the random draws of noisy state-vector runs (quantum trajectories).

```python
c = qc.Circuit(1).h(0).depolarizing(0, 0.5)
c.set_seed(1); a = c.forward("X", init=qc.QuantumState(1, batch=64))
c.set_seed(1); b = c.forward("X", init=qc.QuantumState(1, batch=64))
assert np.array_equal(a, b)
```

#### `repr(Circuit)`

```python
print(qc.Circuit(2).ry(0, qc.weight(0)).cx(0, 1))   # Circuit(num_qubits=2, ops=2, weights=1, inputs=0)
```

### Fixed gates

Each method appends one gate and returns the circuit.

| Method | Gate |
|---|---|
| `h(q)` | Hadamard |
| `x(q)`, `y(q)`, `z(q)` | Pauli X, Y, Z |
| `s(q)`, `sdg(q)` | S = diag(1, i) and its inverse |
| `t(q)`, `tdg(q)` | T = diag(1, e^{iπ/4}) and its inverse |
| `cx(control, target)`, `cy(...)`, `cz(...)` | controlled X, Y, Z |
| `ccx(c1, c2, target)` | Toffoli |
| `swap(a, b)` | SWAP |
| `gate(U, targets, controls=[])` | any unitary (k ≤ 5 target qubits) |

#### `Circuit.h(q)`, `x`, `y`, `z`

```python
s = qc.QuantumState(1)
qc.Circuit(1).h(0).run(s)
assert np.allclose(s.probabilities(), [0.5, 0.5])
s = qc.QuantumState(3)
qc.Circuit(3).x(0).y(1).z(2).run(s)                     # |110> up to phase
assert np.allclose(s.probabilities()[6], 1)
```

#### `Circuit.s(q)`, `sdg(q)`, `t(q)`, `tdg(q)`

```python
s = qc.QuantumState(1)
qc.Circuit(1).h(0).s(0).run(s)                          # (|0> + i|1>)/sqrt(2)
assert np.allclose(s.to_numpy()[0], np.array([1, 1j]) / np.sqrt(2))
s = qc.QuantumState(1)
qc.Circuit(1).h(0).t(0).t(0).sdg(0).h(0).run(s)         # T T = S, so S Sdg = I
assert np.allclose(s.probabilities(), [1, 0])
s = qc.QuantumState(1)
qc.Circuit(1).h(0).t(0).tdg(0).h(0).run(s)
assert np.allclose(s.probabilities(), [1, 0])
```

#### `Circuit.cx(control, target)`, `cy`, `cz`

```python
s = qc.QuantumState(2)
qc.Circuit(2).h(0).cx(0, 1).run(s)                     # Bell state
assert np.allclose(s.probabilities(), [0.5, 0, 0, 0.5])
s = qc.QuantumState(2)
qc.Circuit(2).x(0).cy(0, 1).run(s)
assert np.allclose(s.to_numpy()[0], [0, 0, 0, 1j])      # Y|0> = i|1>
s = qc.QuantumState(2)
qc.Circuit(2).x(0).x(1).cz(0, 1).run(s)
assert np.allclose(s.to_numpy()[0], [0, 0, 0, -1])
```

#### `Circuit.ccx(c1, c2, target)`

```python
s = qc.QuantumState(3)
qc.Circuit(3).x(0).x(1).ccx(0, 1, 2).run(s)
assert np.allclose(s.probabilities()[7], 1)
```

#### `Circuit.swap(a, b)`

```python
s = qc.QuantumState(2)
qc.Circuit(2).x(0).swap(0, 1).run(s)                   # |10> -> |01>
assert np.allclose(s.probabilities(), [0, 1, 0, 0])
```

#### `Circuit.gate(U, targets, controls=[])`
Any `2**k x 2**k` unitary; `targets[0]` is the most significant bit of `U`.

```python
iswap = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])
s = qc.QuantumState(2)
qc.Circuit(2).x(0).gate(iswap, [0, 1]).run(s)
assert np.allclose(s.to_numpy()[0], [0, 1j, 0, 0])
```

### Parameterized rotations

`R_P(θ) = exp(-i θ/2 P)`. Every angle argument accepts a number, `qc.weight(i, ...)` or `qc.input(i, ...)`.

#### `Circuit.rx(q, theta)`, `ry(q, theta)`, `rz(q, theta)`

```python
c = qc.Circuit(1).rx(0, qc.weight(0))
assert np.allclose(c.forward("Z", weights=[np.pi / 3]), np.cos(np.pi / 3))
c = qc.Circuit(1).ry(0, 0.4)
assert np.allclose(c.forward("X"), np.sin(0.4))
c = qc.Circuit(1).h(0).rz(0, qc.weight(0))
assert np.allclose(c.forward("X", weights=[0.7]), np.cos(0.7))
```

#### `Circuit.crx(control, target, theta)`, `cry`, `crz`
Controlled rotations.

```python
c = qc.Circuit(2).x(0).cry(0, 1, qc.weight(0))       # control on: rotate
assert np.allclose(c.forward("IZ", weights=[np.pi]), -1)
c = qc.Circuit(2).crx(0, 1, np.pi)                    # control off: nothing happens
assert np.allclose(c.forward("IZ"), 1)
c = qc.Circuit(2).x(0).h(1).crz(0, 1, np.pi / 2)
assert np.allclose(c.forward("IX"), 0, atol=1e-12)
```

#### `Circuit.rot(q, phi, theta, omega)`
General single-qubit gate `RZ(ω) RY(θ) RZ(φ)`.

```python
c = qc.Circuit(1).rot(0, 0.3, qc.weight(0), 0.9)
assert np.allclose(c.forward("Z", weights=[1.1]), np.cos(1.1))
```

#### `Circuit.rxx(a, b, theta)`, `ryy`, `rzz`
Two-qubit Pauli rotations `exp(-i θ/2 P⊗P)`.

```python
c = qc.Circuit(2).rxx(0, 1, qc.weight(0))
assert np.allclose(c.forward("ZZ", weights=[0.5]), 1)            # ZZ commutes with XX
assert np.allclose(c.forward("ZI", weights=[0.5]), np.cos(0.5))
c = qc.Circuit(2).ryy(0, 1, np.pi / 2)
assert np.allclose(c.forward("ZI"), 0, atol=1e-12)
c = qc.Circuit(2).h(0).h(1).rzz(0, 1, 0.8)
assert np.allclose(c.forward("XI"), np.cos(0.8))
```

#### `Circuit.pauli_rotation(pauli, theta)`
`exp(-i θ/2 P)` for an *n*-character Pauli string.

```python
c = qc.Circuit(3).pauli_rotation("XYZ", qc.weight(0))
assert np.allclose(c.forward("ZII", weights=[np.pi]), -1)
```

### Data encoding

#### `Circuit.angle_encoding(qubits, axis="Y", first_input=0, scale=1)`
A rotation about `axis` on each listed qubit with angle `scale · inputs[b, first_input + k]`.

```python
c = qc.Circuit(2).angle_encoding([0, 1], axis="X", scale=np.pi)
v = c.forward(["ZI", "IZ"], inputs=np.array([[0.0, 1.0], [0.5, 0.5]]))
assert np.allclose(v, [[1, -1], [0, 0]], atol=1e-12)
```

### Noise channels

On density matrices a channel is applied exactly. On state vectors each batch
entry draws one Kraus operator (quantum trajectories), so averages over a large
batch converge to the density-matrix result.

#### `Circuit.depolarizing(q, p)`
`ρ → (1 − p) ρ + p I/2`.

```python
c = qc.Circuit(1).depolarizing(0, 0.2)
assert np.allclose(c.forward("Z", density_matrix=True), 0.8)
```

#### `Circuit.bit_flip(q, p)`, `Circuit.phase_flip(q, p)`

```python
assert np.allclose(qc.Circuit(1).bit_flip(0, 0.1).forward("Z", density_matrix=True), 0.8)
assert np.allclose(qc.Circuit(1).h(0).phase_flip(0, 0.1).forward("X", density_matrix=True), 0.8)
```

#### `Circuit.amplitude_damping(q, gamma)`, `Circuit.phase_damping(q, lam)`

```python
c = qc.Circuit(1).x(0).amplitude_damping(0, 0.3)     # |1> decays to |0> with probability 0.3
assert np.allclose(c.forward("Z", density_matrix=True), -0.4)
c = qc.Circuit(1).h(0).phase_damping(0, 0.36)          # coherence shrinks by sqrt(1 - 0.36)
assert np.allclose(c.forward("X", density_matrix=True), 0.8)
```

#### `Circuit.kraus(operators, targets)`
Any channel given by its Kraus operators.

```python
p = 0.25
K = [np.sqrt(1 - p) * np.eye(2), np.sqrt(p) * np.array([[0, 1], [1, 0]])]   # bit flip
c = qc.Circuit(1).kraus(K, [0])
assert np.allclose(c.forward("Z", density_matrix=True), 1 - 2 * p)
# trajectories on a batch of state vectors approach the same value
c.set_seed(0)
z = c.forward("Z", init=qc.QuantumState(1, batch=20000))
assert abs(z.mean() - (1 - 2 * p)) < 0.03
```

### Execution

#### `Circuit.run(state, weights=None, inputs=None)`
Apply the circuit to `state` in place (all batch entries at once).

```python
s = qc.QuantumState(2, batch=4)
c = qc.Circuit(2).angle_encoding([0]).cx(0, 1)
c.run(s, inputs=np.linspace(0, np.pi, 4)[:, None])
assert np.allclose(s.expectation("ZZ"), 1)              # the two qubits always agree
```

#### `Circuit.forward(observables, weights=None, inputs=None, init=None, density_matrix=False) -> ndarray`
`(batch, k)` expectation values of *k* observables. Without `init` the circuit
starts from |0…0⟩ with the batch implied by `inputs` (or per-sample `weights`).

```python
c = qc.Circuit(2).angle_encoding([0, 1]).ry(0, qc.weight(0)).cx(0, 1)
x = np.random.default_rng(0).random((8, 2))
v = c.forward(["ZI", "IZ"], weights=[0.3], inputs=x)
assert v.shape == (8, 2)

# per-sample weights: one row per batch entry
w = np.array([[0.0], [np.pi]])
assert np.allclose(qc.Circuit(1).ry(0, qc.weight(0)).forward("Z", weights=w)[:, 0], [1, -1])

# a given initial state
init = qc.QuantumState(1); init.from_numpy(np.array([0, 1]))
assert np.allclose(qc.Circuit(1).forward("Z", init=init), -1)
```

### Gradients

#### `Circuit.value_and_grad(H, weights=None, inputs=None, init=None) -> Gradient`
`⟨H⟩` and its exact gradient with respect to every weight and input, by adjoint
differentiation (one forward pass and one backward sweep, for any number of
parameters). Noise-free state vectors.

```python
c = qc.Circuit(1).ry(0, qc.weight(0))
g = c.value_and_grad("Z", weights=[0.4])
assert np.allclose(g.values, np.cos(0.4))
assert np.allclose(g.d_weights, -np.sin(0.4))
```

#### `Circuit.vjp(observables, upstream, weights=None, inputs=None, init=None) -> Gradient`
Vector–Jacobian product: gradients of `Σ_{b,k} upstream[b, k] ⟨O_k⟩_b`, the
backward pass of a layer inside a larger model. Also returns the values.

```python
c = qc.Circuit(2).angle_encoding([0, 1]).ry(0, qc.weight(0)).cx(0, 1)
x = np.array([[0.1, 0.2], [0.3, 0.4]])
up = np.array([[1.0, 0.0], [0.0, 2.0]])               # dL/d<O_k>_b
g = c.vjp(["ZI", "IZ"], up, weights=[0.5], inputs=x)
assert g.values.shape == (2, 2) and g.d_inputs.shape == (2, 2)
# check one entry against finite differences
eps = 1e-6
L = lambda w: np.sum(up * c.forward(["ZI", "IZ"], weights=[w], inputs=x))
assert np.isclose(g.sum_weights()[0], (L(0.5 + eps) - L(0.5 - eps)) / (2 * eps), atol=1e-6)
```

#### `Circuit.parameter_shift(observables, upstream, weights=None, inputs=None, init=None, density_matrix=False) -> Gradient`
The same product by the parameter-shift rule. Slower (2–4 circuits per
rotation) but works with noise channels and density matrices.

```python
c = qc.Circuit(1).ry(0, qc.weight(0)).depolarizing(0, 0.1)
g = c.parameter_shift(["Z"], [[1.0]], weights=[0.4], density_matrix=True)
assert np.allclose(g.d_weights, -0.9 * np.sin(0.4))
```

---

## Gradient

Returned by `value_and_grad`, `vjp` and `parameter_shift`.

| Attribute | Shape | Meaning |
|---|---|---|
| `batch` | int | batch size |
| `values` | `(batch, k)` | expectation values |
| `d_weights` | `(batch, num_weights)` | per-sample gradient w.r.t. the weights |
| `d_inputs` | `(batch, num_inputs)` | gradient w.r.t. the inputs |

### `Gradient.sum_weights() -> ndarray`
Gradient with respect to weights shared by the batch: `d_weights.sum(axis=0)`.

```python
c = qc.Circuit(1).angle_encoding([0]).ry(0, qc.weight(0))
g = c.value_and_grad("Z", weights=[0.2], inputs=np.array([[0.0], [0.5], [1.0]]))
assert g.batch == 3 and g.values.shape == (3, 1)
assert np.allclose(g.sum_weights(), g.d_weights.sum(axis=0))
assert np.allclose(g.d_inputs[:, 0], g.d_weights[:, 0])   # both angles add up
```

---

## quantumcuda.nn (PyTorch)

Needs `pip install torch`. Imported on demand: `from quantumcuda.nn import QuantumLayer`.

### `QuantumLayer(circuit, observables, diff_method="best", density_matrix=False, init=None)`
A circuit as a `torch.nn.Module`. Its `input(i)` angles read column *i* of the
layer input; its `weight(j)` angles are the trainable `layer.weight`. The
forward pass returns `(batch, len(observables))`; the backward pass is one
adjoint vector–Jacobian product (`"best"` switches to parameter shift for noise
or density matrices).

```python
import torch
from quantumcuda.nn import QuantumLayer

circ = qc.Circuit(4).angle_encoding([0, 1, 2, 3])
for q in range(4):
    circ.ry(q, qc.weight(q))
for q in range(3):
    circ.cx(q, q + 1)
layer = QuantumLayer(circ, ["ZIII", "IIIZ"])
print(layer)                                  # QuantumLayer(qubits=4, weights=4, inputs=4, outputs=2, diff_method=adjoint)
out = layer(torch.rand(16, 4))
assert out.shape == (16, 2) and layer.num_outputs == 2
out.sum().backward()
assert layer.weight.grad.shape == (4,)
```

### Training a hybrid model

```python
import torch
from quantumcuda.nn import QuantumLayer

torch.manual_seed(0)
circ = qc.Circuit(2).angle_encoding([0, 1])
circ.ry(0, qc.weight(0)).ry(1, qc.weight(1)).cx(0, 1)
model = torch.nn.Sequential(QuantumLayer(circ, ["ZI", "IZ"], init=torch.zeros(2)), torch.nn.Linear(2, 1))
X = torch.rand(64, 2) * np.pi
y = (X.sum(1, keepdim=True) > np.pi).float()
opt = torch.optim.Adam(model.parameters(), lr=0.1)
loss_fn = torch.nn.BCEWithLogitsLoss()
first = loss_fn(model(X), y).item()
for _ in range(60):
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()
assert loss.item() < first
```

### `QuantumLayer` with noise (parameter shift on density matrices)

```python
import torch
from quantumcuda.nn import QuantumLayer

circ = qc.Circuit(1).ry(0, qc.weight(0)).depolarizing(0, 0.1)
layer = QuantumLayer(circ, "Z", density_matrix=True, init=torch.tensor([0.4], dtype=torch.float64))
assert layer.diff_method == "parameter_shift"
out = layer()
out.sum().backward()
assert torch.allclose(layer.weight.grad, torch.tensor([-0.9 * np.sin(0.4)], dtype=torch.float64))
```

### `QuantumFunction.apply(inputs, weights, circuit, observables, diff_method="adjoint", density_matrix=False)`
The underlying `torch.autograd.Function`, for custom layers.

```python
import torch
from quantumcuda.nn import QuantumFunction

circ = qc.Circuit(1).ry(0, qc.weight(0))
w = torch.tensor([0.4], dtype=torch.float64, requires_grad=True)
z = QuantumFunction.apply(None, w, circ, ["Z"])
z.sum().backward()
assert torch.allclose(w.grad, torch.tensor([-np.sin(0.4)], dtype=torch.float64))
```
<!-- {% endraw %} -->
