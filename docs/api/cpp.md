<!-- {% raw %} -->
# QuantumCuda C++ API reference

QuantumCuda is a **header-only C++17 quantum circuit simulator** for GPUs. It runs on CUDA (NVIDIA), HIP (AMD), Metal (Apple), and multithreaded CPU. This page lists every public class, method, and free function. Each one has a short example.

**Conventions used on this page**

* **Precision.** `dtype` is `double`. In the `-float` SDK, or when built with `-DFLOAT_COMPLEX`, it is `float`. `cuDtype` is the matching complex type, with fields `.x` (real) and `.y` (imaginary).
* **Qubit order.** Qubit 0 is the **most significant bit** of a basis index. In 2 qubits, `|10>` is index 2. In a Pauli string, character `q` acts on qubit `q`, so `"ZI"` is Z on qubit 0.
* **Batched results.** Results come back as flat row-major `[batch x k]` vectors.
* **Rotation angles.** `Circuit` rotations are `exp(-i θ/2 P)`, as in Qiskit and PennyLane. `QuantumState::apply_pauli_rotation` is `exp(-i θ P)`.
* **Matrix layout.** Matrices are column-major. `Matrix::operator*` is **element-wise**. The matrix product is `operator&` or `Matrix::gemm`.

Every example below is the body of a function. They are compiled and run by `tests/run_doc_examples.py --cpp-only --sdk <SDK folder>`. The harness includes `quantum_state.hpp`, `circuit.hpp`, and `random_quantum.hpp`. It also defines two helpers: `CHECK(cond)` throws if `cond` is false, and `near(a, b, tol)` tests `|a-b| <= tol`.

## Contents

* [Program skeleton and build](#program-skeleton-and-build)
* [Global helpers](#global-helpers): `initialize`, `quit`, `ONE`, `ZERO`, `PI`, the `cx*` complex functions
* [PauliHamiltonian](#paulihamiltonian)
* [QuantumState](#quantumstate): properties, operations, measurements, host I/O, comparison and quantum information, dense API
* [Circuit](#circuit): `Param`, gates, rotations, encoding, noise, execution, gradients, `Gradient`
* [Matrix](#matrix): shape, filling, element access, batches, algebra, operators, matrix functions, reductions
* [Runtime and memory (namespace qc)](#runtime-and-memory-namespace-qc)
* [Random states (random_quantum.hpp)](#random-states-random_quantumhpp)
* [Environment variables](#environment-variables)

---

## Program skeleton and build

```cpp
#include "quantum_state.hpp"
#include "circuit.hpp"

int main() {
    initialize();                       // pick the backend (all GPUs or the CPU pool) and print it
    Circuit c(2);
    c.h(0).cx(0, 1);                    // Bell state
    PauliHamiltonian zz(2);
    zz.add_term("ZZ", 1.0);
    auto v = c.forward(QuantumState(2), { zz });
    std::cout << "<ZZ> = " << v[0] << "\n";   // 1
    quit();                             // wait for outstanding GPU work
}
```

Build it with the SDK. CUDA needs cuBLAS and cuSOLVER. Add `--extended-lambda` if you pass lambdas to `qc::launch_for`.

```sh
# CMake (SDK folder on CMAKE_PREFIX_PATH)
#   find_package(QuantumCuda REQUIRED)
#   target_link_libraries(app PRIVATE QuantumCuda::QuantumCuda)
nvcc -std=c++17 -O2 -arch=native --extended-lambda -I <SDK>/include/quantumcuda app.cu -lcublas -lcusolver -o app
# CPU only (any C++17 compiler, no GPU toolkit needed)
g++ -std=c++17 -O3 -pthread -I <SDK>/include/quantumcuda -x c++ app.cu -o app
cl /std:c++17 /O2 /EHsc /bigobj /TP /I <SDK>\include\quantumcuda app.cu
# single precision: add -DFLOAT_COMPLEX
```

---

## Global helpers

### `initialize()` / `quit()`
`initialize()` selects the backend and prints its configuration. Call it once at start-up. `quit()` waits for all GPUs to finish. Both appear in the [skeleton](#program-skeleton-and-build) above. The library also starts on first use, so `initialize()` is optional.

### `ONE`, `ZERO`, `PI`, `dtype`, `cuDtype`
```cpp
cuDtype a = ONE, b = ZERO;              // 1+0i and 0+0i
CHECK(a.x == 1 && a.y == 0 && b.x == 0);
dtype half_turn = PI;                   // 3.14159...
CHECK(near(std::cos(half_turn), -1.0, 1e-12));
```

### Complex arithmetic: `cxMake`, `cxAdd`, `cxSub`, `cxMul`, `cxDiv`, `cxConj`, `cxScale`, `cxAbs`, `cxAbs2`, `cxExp`, `cxIPow`, `cxIsZero`
All of these are `QC_HD`, so you can call them in host code and in device code.
```cpp
cuDtype z = cxMake(3, 4);                         // 3+4i
CHECK(near(cxAbs(z), 5) && near(cxAbs2(z), 25));
cuDtype w = cxMul(z, cxConj(z));                  // |z|^2 = 25
CHECK(near(w.x, 25) && near(w.y, 0));
CHECK(near(cxAdd(z, ONE).x, 4) && near(cxSub(z, ONE).x, 2));
CHECK(near(cxDiv(z, z).x, 1) && near(cxScale(z, 2).y, 8));
cuDtype e = cxExp(cxMake(0, PI));                 // e^{i pi} = -1
CHECK(near(e.x, -1, 1e-12) && near(e.y, 0, 1e-12));
CHECK(near(cxIPow(3).y, -1));                     // i^3 = -i
CHECK(cxIsZero(ZERO) && !cxIsZero(ONE));
cuDtype s = z + z * ONE - ZERO;                   // host operators + - * / on cuDtype
CHECK(near(s.x, 6));
```

---

## PauliHamiltonian

A weighted sum of Pauli strings, `H = Σ_k c_k P_k`. It is never formed as a dense matrix. You can use it as an observable or as a generator of time evolution.

### `PauliHamiltonian(int num_qubits)`, `add_term`, `num_qubits`, `size`
```cpp
PauliHamiltonian H(3);
H.add_term("ZZI", 1.0);                 // real coefficient
H.add_term("IXX", cxMake(0.5, 0));      // complex coefficient
H.add_term("XIZ", -0.25);
CHECK(H.num_qubits() == 3 && H.size() == 3);
```

### `string(k)`, `coef(k)`
```cpp
PauliHamiltonian H(2);
H.add_term("XY", 0.7);
CHECK(H.string(0) == "XY");
CHECK(near(H.coef(0).x, 0.7) && near(H.coef(0).y, 0));
```

### `norm_bound()`
This returns `Σ|c_k|`, an upper bound on the spectral norm.
```cpp
PauliHamiltonian H(2);
H.add_term("ZI", 1.0);
H.add_term("IX", -2.0);
CHECK(near(H.norm_bound(), 3.0, 1e-6));
```

### `to_matrix()`
This builds the dense `2^n x 2^n` matrix. Use it for small n only.
```cpp
PauliHamiltonian H(1);
H.add_term("X", 1.0);
Matrix M = H.to_matrix();               // [[0,1],[1,0]]
CHECK(M.rows() == 2 && near(M.at(0, 1).x, 1) && near(M.at(0, 0).x, 0));
```

### `terms(shift, conj_h)`
This returns the internal compiled term list (`QsTerm`): flip masks, phase masks, and coefficients. Use it when you write a custom kernel.
```cpp
PauliHamiltonian H(2);
H.add_term("XZ", 1.0);
H.add_term("ZZ", 2.0);
auto t = H.terms();
CHECK(t.size() == 2);
```

---

## QuantumState

`QuantumState` holds a batch of `n`-qubit states. Each entry is either a state vector (`2^n` amplitudes) or a density matrix (`2^n x 2^n`). Batch entries are sharded across all GPUs. A single large state vector (26 or more qubits by default) is split across GPUs.

### Constructor `QuantumState(int n, bool isStateVector = true, int batch = 1, int distribute = -1)`
`distribute` sets how a single state is split across GPUs. Use `-1` for automatic, `0` for never, and `1` for whenever possible. The new state is `|0…0>` in every batch entry. The copy constructor makes a deep copy, and move is cheap.
```cpp
QuantumState psi(3);                    // |000>
QuantumState rho(2, false);             // density matrix |00><00|
QuantumState batch(4, true, 16);        // 16 independent 4-qubit states
QuantumState copy(psi);                 // deep copy
CHECK(near(copy.amplitude(0, 0).x, 1));
```

### Properties: `num_qubits()`, `dim()`, `batch()`, `is_state_vector()`, `is_distributed()`
```cpp
QuantumState s(5, true, 3);
CHECK(s.num_qubits() == 5 && s.dim() == 32 && s.batch() == 3);
CHECK(s.is_state_vector() && !s.is_distributed());
QuantumState r(2, false);
CHECK(!r.is_state_vector());
```

### `apply_gate(const Matrix& U, targets, controls = {})`
This applies a `2^k x 2^k` unitary to `k` target qubits, with optional control qubits. It never forms the full `2^n` operator.
```cpp
QuantumState s(2);
s.apply_gate(Matrix::pauli("X"), { 0 });          // |10>
s.apply_gate(Matrix::pauli("X"), { 1 }, { 0 });   // CNOT 0->1: |11>
CHECK(near(s.amplitude(0, 3).x, 1, 1e-6));
```

### `apply_pauli_rotation(pauli, theta)` and the per-batch form `apply_pauli_rotation(pauli, thetas)`
These apply `exp(-i θ P)`. Note that there is **no factor 1/2** here.
```cpp
QuantumState s(1);
s.apply_pauli_rotation("X", PI / 2);              // exp(-i pi/2 X)|0> = -i|1>
CHECK(near(s.amplitude(0, 1).y, -1, 1e-6));

QuantumState b(1, true, 2);
b.apply_pauli_rotation("Y", std::vector<dtype>{ 0, PI / 4 }); // one angle per batch entry
auto z = b.expectation("Z");                      // cos(2*theta)
CHECK(near(z[0], 1, 1e-6) && near(z[1], 0, 1e-6));
```

### `evolve_hamiltonian(const PauliHamiltonian& H, dtype t)`
This applies `exp(-i t H)` with a matrix-free Taylor series.
```cpp
PauliHamiltonian H(1);
H.add_term("X", 1.0);
QuantumState s(1);
s.evolve_hamiltonian(H, PI / 2);                  // |0> -> -i|1>
CHECK(near(s.probabilities()[1], 1, 1e-6));
```

### `norms()`, `probabilities(b = 0)`, `amplitude(b, index)`
`norms()` returns one norm per batch entry. `probabilities(b)` returns all `2^n` probabilities of entry `b`. `amplitude(b, i)` returns `<i|ψ_b>`. For a density matrix it returns `ρ_b(i,i)`.
```cpp
Circuit c(2);
c.h(0);
QuantumState s(2);
c.run(s);                                         // (|00> + |10>)/sqrt2
CHECK(near(s.norms()[0], 1, 1e-6));
auto p = s.probabilities();
CHECK(near(p[0], 0.5, 1e-6) && near(p[2], 0.5, 1e-6));
CHECK(near(s.amplitude(0, 2).x, std::sqrt(0.5), 1e-6));
```

### Measurements

All batched measurements make one pass over the state.

#### `expectation(pauli)` / `expectation(H)`
Both return one value per batch entry.
```cpp
QuantumState s(2);
s.apply_gate(Matrix::pauli("X"), { 0 });          // |10>
CHECK(near(s.expectation("ZI")[0], -1, 1e-6));
CHECK(near(s.expectation("IZ")[0], 1, 1e-6));
PauliHamiltonian H(2);
H.add_term("ZI", 2.0);
H.add_term("IZ", 0.5);
CHECK(near(s.expectation(H)[0], -1.5, 1e-6));
```

#### `expectations(paulis)` / `expectations(observables)`
Both return a row-major `[batch x k]` vector.
```cpp
QuantumState s(2, true, 2);
s.apply_pauli_rotation("XI", std::vector<dtype>{ 0, PI / 2 });  // entry 1 -> |10> (up to phase)
auto v = s.expectations(std::vector<std::string>{ "ZI", "IZ" });
CHECK(v.size() == 4);
CHECK(near(v[0], 1, 1e-6) && near(v[2], -1, 1e-6) && near(v[3], 1, 1e-6));
PauliHamiltonian a(2), b(2);
a.add_term("ZZ", 1.0);
b.add_term("XX", 1.0);
auto w = s.expectations(std::vector<PauliHamiltonian>{ a, b });
CHECK(w.size() == 4 && near(w[0], 1, 1e-6));
```

#### `expectation_z()`
This returns `<Z_q>` for every qubit, as a `[batch x n]` vector.
```cpp
QuantumState s(3);
s.apply_gate(Matrix::pauli("X"), { 1 });          // |010>
auto z = s.expectation_z();
CHECK(near(z[0], 1, 1e-6) && near(z[1], -1, 1e-6) && near(z[2], 1, 1e-6));
```

#### `marginal_probabilities(qubits)`
This returns a `[batch x 2^m]` vector. `qubits[0]` is the most significant bit.
```cpp
QuantumState s(3);
s.apply_gate(Matrix::pauli("X"), { 2 });          // |001>
auto m = s.marginal_probabilities({ 2, 0 });      // index = 2*q2 + q0
CHECK(m.size() == 4 && near(m[2], 1, 1e-6));
```

#### `sample(shots, qubits = {}, seed = RANDOM_SEED)` and `counts(...)`
`sample` returns `[batch x shots]` basis indices, sorted within each batch entry. `counts` returns one histogram (`std::map`) per batch entry. A fixed seed makes the results reproducible. `QuantumState::RANDOM_SEED` draws a fresh seed.
```cpp
Circuit c(2);
c.h(0).cx(0, 1);
QuantumState s(2);
c.run(s);                                         // Bell state
auto shots = s.sample(1000, {}, 7);
CHECK(shots.size() == 1000);
for (auto x : shots) CHECK(x == 0 || x == 3);     // only |00> and |11>
auto hist = s.counts(1000, {}, 7)[0];
CHECK(hist[0] + hist[3] == 1000 && hist[0] > 400 && hist[3] > 400);
CHECK(s.sample(10, {}, 7) == s.sample(10, {}, 7)); // reproducible
```

#### `measure(qubits, seed = RANDOM_SEED)`
This performs a projective measurement. It draws one outcome per batch entry, then collapses and renormalizes the state.
```cpp
Circuit c(2);
c.h(0).cx(0, 1);
QuantumState s(2);
c.run(s);
auto out = s.measure({ 0 }, 3);                   // measure qubit 0
CHECK(out[0] == 0 || out[0] == 1);
auto p = s.probabilities();                       // collapsed to |00> or |11>
CHECK(near(p[out[0] ? 3 : 0], 1, 1e-6));
```

#### `project(qubits, outcomes)`
This post-selects batch entry `b` onto `outcomes[b]` and renormalizes. It returns the probability of each outcome.
```cpp
Circuit c(1);
c.h(0);
QuantumState s(1);
c.run(s);
auto prob = s.project({ 0 }, { 1 });              // keep the |1> branch
CHECK(near(prob[0], 0.5, 1e-6));
CHECK(near(s.probabilities()[1], 1, 1e-6));
```

### Host I/O: `to_host()`, `from_host(vector)`, `to_host(cuDtype*)`, `from_host(const cuDtype*)`
The layout is `[batch][N]` amplitudes for state vectors. For density matrices it is `[batch][N*N]` column-major, with `ρ(r,c)` at `r + c*N`. `from_host` does not normalize.
```cpp
QuantumState s(1);
s.from_host({ cxMake(std::sqrt(0.5), 0), cxMake(0, std::sqrt(0.5)) });  // (|0> + i|1>)/sqrt2
auto h = s.to_host();
CHECK(h.size() == 2 && near(h[1].y, std::sqrt(0.5), 1e-6));
cuDtype buf[2];
s.to_host(buf);                                   // into caller memory
buf[1] = cxMake(0, -std::sqrt(0.5));
s.from_host(buf);                                 // from caller memory
CHECK(near(s.expectation("Y")[0], -1, 1e-6));
```

### Comparing states

#### `overlap(other)`, `fidelity(other)`, `trace_distance(other)`
Results are per batch entry, and a batch-1 state is broadcast. `overlap` is `<ψ|φ>` for state vectors and `tr(ρσ)` for density matrices. `fidelity` is `|<ψ|φ>|²`, or the Uhlmann fidelity for density matrices. `trace_distance` is `½‖ρ−σ‖₁`.
```cpp
QuantumState a(1), b(1);
b.apply_gate(Matrix::pauli("X"), { 0 });          // |1>
CHECK(near(cxAbs(a.overlap(b)[0]), 0, 1e-6));
CHECK(near(a.fidelity(a)[0], 1, 1e-6));
CHECK(near(a.trace_distance(b)[0], 1, 1e-6));
```

#### `QuantumState::gram_matrix(A, B)` and `QuantumState::kernel_matrix(A, B)`
`gram_matrix` returns `G[i][j] = <a_i|b_j>` (row-major, `A.batch() x B.batch()`). `kernel_matrix` returns `|G[i][j]|²`, the quantum kernel used in QSVMs.
```cpp
Circuit enc(1);
enc.ry(0, Circuit::input(0));
QuantumState X(1, true, 2);
enc.run(X, {}, { 0.0, PI });                      // |0> and |1>
auto G = QuantumState::gram_matrix(X, X);
auto K = QuantumState::kernel_matrix(X, X);
CHECK(G.size() == 4 && K.size() == 4);
CHECK(near(K[0], 1, 1e-6) && near(K[1], 0, 1e-6) && near(K[3], 1, 1e-6));
```

### Quantum information

#### `partial_trace(keep)` and `reduced_density_matrices(keep)`
`partial_trace` returns a new density-matrix `QuantumState` on the `keep` qubits. `reduced_density_matrices` returns the same matrices on the host, as `[batch][2^k x 2^k]` column-major.
```cpp
Circuit c(2);
c.h(0).cx(0, 1);
QuantumState bell(2);
c.run(bell);
QuantumState r = bell.partial_trace({ 0 });       // I/2
CHECK(r.num_qubits() == 1 && !r.is_state_vector());
CHECK(near(r.purity()[0], 0.5, 1e-6));
auto h = bell.reduced_density_matrices({ 1 });
CHECK(h.size() == 4 && near(h[0].x, 0.5, 1e-6) && near(h[3].x, 0.5, 1e-6));
```

#### `density_matrices()`
This returns a `(batch, N, N)` `Matrix`. For a state vector it is `|ψ><ψ|`.
```cpp
QuantumState s(1);
s.apply_gate(Matrix::pauli("X"), { 0 });
Matrix rho = s.density_matrices();
CHECK(rho.rows() == 2 && near(rho.at(1, 1).x, 1, 1e-6));
```

#### `purity()`, `von_neumann_entropy(base = 2)`, `renyi_entropy(alpha, base = 2)`, `entanglement_entropy(subsystem, alpha = 1, base = 2)`
```cpp
Circuit c(2);
c.h(0).cx(0, 1);
QuantumState bell(2);
c.run(bell);
CHECK(near(bell.purity()[0], 1, 1e-6));
CHECK(near(bell.von_neumann_entropy()[0], 0, 1e-6));          // pure
CHECK(near(bell.entanglement_entropy({ 0 })[0], 1, 1e-6));    // 1 ebit
CHECK(near(bell.entanglement_entropy({ 0 }, 2)[0], 1, 1e-6)); // Renyi-2
QuantumState mixed = bell.partial_trace({ 1 });
CHECK(near(mixed.von_neumann_entropy()[0], 1, 1e-6));
CHECK(near(mixed.renyi_entropy(2)[0], 1, 1e-6));
CHECK(near(mixed.von_neumann_entropy(std::exp(1.0))[0], std::log(2.0), 1e-6)); // nats
```

### Dense API (small systems)

These methods work on full `2^n x 2^n` matrices. They are not available on distributed states.

#### `evolve(std::vector<Matrix*> ops)`
This applies full-size operators in order, `ops[0]` first.
```cpp
QuantumState s(2);
Matrix XI = Matrix::pauli("XI"), IX = Matrix::pauli("IX");
s.evolve({ &XI, &IX });                           // |11>
CHECK(near(s.probabilities()[3], 1, 1e-6));
```

#### `evolve_hamiltonian(const Matrix& H, dtype t)`
This applies `exp(-i t H)` with a dense `H`, without forming the exponential.
```cpp
QuantumState s(1);
Matrix H = Matrix::pauli("Y");
s.evolve_hamiltonian(H, PI / 4);                  // exp(-i pi/4 Y)|0> = (|0>+|1>)/sqrt2
CHECK(near(s.expectation("X")[0], 1, 1e-6));
```

#### `expectedValue(Matrix* O)` and `expectedValues(const Matrix& O)`
`expectedValue` is for batch entry 0. `expectedValues` returns one value per batch entry.
```cpp
QuantumState s(1, true, 2);
s.apply_pauli_rotation("X", std::vector<dtype>{ 0, PI / 2 });
Matrix Z = Matrix::pauli("Z");
CHECK(near(s.expectedValue(&Z), 1, 1e-6));
auto v = s.expectedValues(Z);
CHECK(near(v[0], 1, 1e-6) && near(v[1], -1, 1e-6));
```

#### `reset(Matrix* init = nullptr)` and `input_state()`
`reset()` returns every batch entry to `|0…0>`. `reset(&m)` loads a `(batch, N, 1)` state or a `(batch, N, N)` density matrix. `input_state()` returns a pointer to the raw storage `Matrix`.
```cpp
QuantumState s(1);
s.apply_gate(Matrix::pauli("X"), { 0 });
s.reset();                                        // back to |0>
CHECK(near(s.probabilities()[0], 1, 1e-6));
Matrix plus(2, 1, cxMake(std::sqrt(0.5), 0));     // |+>
s.reset(&plus);
CHECK(near(s.expectation("X")[0], 1, 1e-6));
Matrix* raw = s.input_state();
CHECK(raw->rows() == 2 && raw->cols() == 1);
```

---

## Circuit

`Circuit` is a reusable, parameterized circuit. Every builder returns `Circuit&`, so calls can be chained. Before execution, the circuit is compiled into fused single-qubit blocks. It runs on any batch of states and computes exact adjoint gradients.

### `Circuit::Param`, `Circuit::weight(i, scale = 1, shift = 0)`, `Circuit::input(i, scale = 1, shift = 0)`
A rotation angle can come from three sources:

* a constant: a plain `double`;
* a trainable weight: `θ = scale·w[i] + shift`;
* a data input: `θ = scale·x[i] + shift`.
```cpp
Circuit c(1);
c.ry(0, 0.3);                                     // constant
c.rz(0, Circuit::weight(0));                      // trainable
c.rx(0, Circuit::input(0, 2.0, 0.1));             // 2*x0 + 0.1
Circuit::Param p = Circuit::weight(1, 0.5);
CHECK(p.src == 1 && p.idx == 1 && near(p.scale, 0.5));
c.ry(0, p);
CHECK(c.num_weights() == 2 && c.num_inputs() == 1);
```

### Constructor, copy, and `append(const Circuit&)`
```cpp
Circuit a(2), b(2);
a.h(0);
b.cx(0, 1);
Circuit c(a);                                     // copy
c.append(b);                                      // c = a then b
CHECK(c.size() == 2 && a.size() == 1);
```

### Introspection: `num_qubits`, `num_weights`, `num_inputs`, `num_parameterized`, `size`, `set_num_weights`, `set_num_inputs`, `has_noise`
`num_parameterized()` counts every rotation, including fixed-angle ones. It does not count fixed gates.
```cpp
Circuit c(2);
c.ry(0, Circuit::weight(0)).rz(1, 0.3).rx(0, Circuit::input(0)).cx(0, 1);
CHECK(c.num_qubits() == 2 && c.size() == 4);
CHECK(c.num_weights() == 1 && c.num_inputs() == 1 && c.num_parameterized() == 3);
c.set_num_weights(5);                             // declare unused trailing weights
c.set_num_inputs(4);
CHECK(c.num_weights() == 5 && c.num_inputs() == 4);
CHECK(!c.has_noise());
```

### Fixed gates: `h x y z s sdg t tdg cx cy cz ccx swap`
| method | gate | method | gate |
|---|---|---|---|
| `h(q)` | Hadamard | `cx(c, t)` | CNOT |
| `x(q)`, `y(q)`, `z(q)` | Pauli | `cy(c, t)`, `cz(c, t)` | controlled Y and Z |
| `s(q)`, `sdg(q)` | S, S† | `ccx(c1, c2, t)` | Toffoli |
| `t(q)`, `tdg(q)` | T, T† | `swap(a, b)` | SWAP |

```cpp
Circuit c(3);
c.x(0).x(1).ccx(0, 1, 2);                         // |111>
c.swap(0, 2).z(0).cz(0, 1).cy(1, 2);
c.y(1).h(2).h(2).s(0).sdg(0).t(1).tdg(1).cx(0, 2);
QuantumState s(3);
c.run(s);
CHECK(near(s.norms()[0], 1, 1e-6));
Circuit g(2);
g.x(0).swap(0, 1);                                // |10> -> |01>
QuantumState t(2);
g.run(t);
CHECK(near(t.probabilities()[1], 1, 1e-6));
```

### `gate(const Matrix& U, targets, controls = {})`
This adds any unitary on `k` targets, with optional controls.
```cpp
Matrix sqrtX(2, 2);
sqrtX(0, 0, cxMake(0.5, 0.5)); sqrtX(0, 1, cxMake(0.5, -0.5));
sqrtX(1, 0, cxMake(0.5, -0.5)); sqrtX(1, 1, cxMake(0.5, 0.5));
Circuit c(2);
c.gate(sqrtX, { 0 }).gate(sqrtX, { 0 });          // sqrt(X)^2 = X
c.gate(Matrix::pauli("X"), { 1 }, { 0 });         // controlled-X
QuantumState s(2);
c.run(s);
CHECK(near(s.probabilities()[3], 1, 1e-6));
```

### Rotations: `rx ry rz crx cry crz rot rxx ryy rzz pauli_rotation`
Each rotation is `exp(-i θ/2 P)`. `rot(q, φ, θ, ω)` is `RZ(ω) RY(θ) RZ(φ)`. `pauli_rotation` takes an `n`-character Pauli string.
```cpp
Circuit c(2);
c.ry(0, PI / 2);                                  // <Z0> = cos(pi/2) = 0
QuantumState s(2);
c.run(s);
CHECK(near(s.expectation("ZI")[0], 0, 1e-6));

Circuit d(2);
d.rx(0, 0.1).rz(1, 0.2).crx(0, 1, 0.3).cry(0, 1, 0.4).crz(0, 1, 0.5);
d.rot(0, 0.1, 0.2, 0.3).rxx(0, 1, 0.4).ryy(0, 1, 0.5).rzz(0, 1, 0.6);
d.pauli_rotation("XY", Circuit::weight(0));
CHECK(d.num_parameterized() == 12 && d.num_weights() == 1);

Circuit e(2);
e.x(0).cry(0, 1, PI);                             // control on: RY(pi)|0> = |1>
QuantumState t(2);
e.run(t);
CHECK(near(t.probabilities()[3], 1, 1e-6));
```

### `angle_encoding(qubits, axis = 'Y', first_input = 0, scale = 1)`
This adds one rotation per qubit: `R_axis(scale · x[first_input + k])` on `qubits[k]`.
```cpp
Circuit c(2);
c.angle_encoding({ 0, 1 }, 'Y');                  // ry(0, x0), ry(1, x1)
CHECK(c.num_inputs() == 2);
QuantumState s(2, true, 2);
c.run(s, {}, { 0, PI,   PI, 0 });                 // two samples, 2 features each
auto z = s.expectation_z();                       // [2 x 2]
CHECK(near(z[0], 1, 1e-6) && near(z[1], -1, 1e-6));
CHECK(near(z[2], -1, 1e-6) && near(z[3], 1, 1e-6));
```

### Noise channels: `kraus depolarizing bit_flip phase_flip amplitude_damping phase_damping`
Noise channels apply exactly on density matrices. On state vectors they are sampled as quantum trajectories, and `set_seed(seed)` makes the trajectories reproducible.
```cpp
QuantumState rho(1, false);                       // |0><0|
Circuit c(1);
c.depolarizing(0, 0.2);                           // rho -> 0.8 rho + 0.2 I/2
CHECK(c.has_noise());
CHECK(near(c.forward(rho, { [] { PauliHamiltonian z(1); z.add_term("Z", 1.0); return z; }() })[0], 0.8, 1e-6));

auto Z = [] { PauliHamiltonian h(1); h.add_term("Z", 1.0); return h; }();
auto X = [] { PauliHamiltonian h(1); h.add_term("X", 1.0); return h; }();
Circuit bf(1);  bf.bit_flip(0, 0.1);
CHECK(near(bf.forward(rho, { Z })[0], 0.8, 1e-6));          // 1 - 2p
Circuit pf(1);  pf.h(0).phase_flip(0, 0.1);
CHECK(near(pf.forward(rho, { X })[0], 0.8, 1e-6));          // 1 - 2p
Circuit ad(1);  ad.x(0).amplitude_damping(0, 0.3);
CHECK(near(ad.forward(rho, { Z })[0], -0.4, 1e-6));         // 2*gamma - 1
Circuit pd(1);  pd.h(0).phase_damping(0, 0.36);
CHECK(near(pd.forward(rho, { X })[0], 0.8, 1e-6));          // sqrt(1 - lambda)

Matrix K0 = Matrix::pauli("I") * cxMake(std::sqrt(0.5), 0); // custom Kraus set
Matrix K1 = Matrix::pauli("X") * cxMake(std::sqrt(0.5), 0);
Circuit k(1);  k.kraus({ K0, K1 }, { 0 });                  // full bit flip p = 0.5
CHECK(near(k.forward(rho, { Z })[0], 0, 1e-6));

Circuit traj(1);  traj.bit_flip(0, 0.5);                    // state-vector trajectories
traj.set_seed(11);
QuantumState many(1, true, 2000);
auto v = traj.forward(many, { Z });
double mean = 0; for (auto x : v) mean += x / v.size();
CHECK(std::abs(mean) < 0.1);
```

### `Circuit::superoperator(K)`
This returns `Σ_k K_k ⊗ conj(K_k)`, with the row bits first.
```cpp
Matrix S = Circuit::superoperator({ Matrix::pauli("I") });
CHECK(S.rows() == 4 && near(S.at(0, 0).x, 1) && near(S.at(1, 1).x, 1) && near(S.at(0, 1).x, 0));
```

### Execution

#### `run(QuantumState& qs, weights = {}, inputs = {})`
This runs in place. `weights` holds either `num_weights` shared values or `batch x num_weights` values, one row per batch entry. `inputs` holds `batch x num_inputs` values.
```cpp
Circuit c(1);
c.ry(0, Circuit::weight(0));
QuantumState s(1, true, 2);
c.run(s, { PI });                                 // shared weight
CHECK(near(s.expectation("Z")[1], -1, 1e-6));
QuantumState t(1, true, 2);
c.run(t, { 0, PI });                              // per-entry weights
auto z = t.expectation("Z");
CHECK(near(z[0], 1, 1e-6) && near(z[1], -1, 1e-6));
```

#### `forward(init, observables, weights = {}, inputs = {})`
This returns `[batch x observables]` expectations. The `const&` overload runs on a copy of `init`. The `&&` overload works in `init`'s memory and leaves it in the final state.
```cpp
Circuit c(2);
c.angle_encoding({ 0, 1 }).cx(0, 1).ry(1, Circuit::weight(0));
PauliHamiltonian z0(2), z1(2);
z0.add_term("ZI", 1.0);
z1.add_term("IZ", 1.0);
QuantumState init(2, true, 3);
auto out = c.forward(init, { z0, z1 }, { 0.2 }, { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 });
CHECK(out.size() == 6);
auto out2 = c.forward(QuantumState(2, true, 3), { z0, z1 }, { 0.2 }, { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 });
CHECK(near(out[5], out2[5], 1e-6));
```

### Gradients

#### `struct Circuit::Gradient` and `sum_weights()`
The fields are `batch`, `nobs`, `nweights`, `ninputs`, `values` (`[batch x nobs]`), `d_weights` (`[batch x nweights]`), and `d_inputs` (`[batch x ninputs]`). `sum_weights()` sums `d_weights` over the batch, which is the gradient of shared weights.

#### `value_and_grad(init, H, weights, inputs)`
This is the exact adjoint gradient of `<H>`. It costs about three forward passes, for any number of parameters. Use it with state vectors, or with density matrices that have no noise channels. Pass `init` as an rvalue to save memory.
```cpp
Circuit c(1);
c.ry(0, Circuit::weight(0));
PauliHamiltonian Z(1);
Z.add_term("Z", 1.0);
double th = 0.7;
auto g = c.value_and_grad(QuantumState(1), Z, { th });     // <Z> = cos th
CHECK(near(g.values[0], std::cos(th), 1e-6));
CHECK(near(g.d_weights[0], -std::sin(th), 1e-6));
QuantumState b(1, true, 4);                                // batch: sum over entries
auto gb = c.value_and_grad(b, Z, { th });
CHECK(near(gb.sum_weights()[0], -4 * std::sin(th), 1e-5));
```

#### `vjp(init, observables, upstream, weights, inputs)`
This is the vector-Jacobian product: the gradients of `Σ_{b,j} upstream[b][j]·<O_j>_b`. It returns gradients for weights and inputs, so it is the backward pass of a neural-network layer.
```cpp
Circuit c(1);
c.ry(0, Circuit::input(0)).rz(0, Circuit::weight(0));
PauliHamiltonian Z(1), X(1);
Z.add_term("Z", 1.0);
X.add_term("X", 1.0);
double x = 0.4, w = 0.9;
auto g = c.vjp(QuantumState(1), { Z, X }, { 1.0, 0.0 }, { w }, { x });
CHECK(near(g.values[0], std::cos(x), 1e-6));      // <Z> independent of rz
CHECK(near(g.d_inputs[0], -std::sin(x), 1e-6));
CHECK(near(g.d_weights[0], 0, 1e-6));
```

#### `parameter_shift(init, observables, upstream, weights, inputs)`
This uses the parameter-shift rule: two terms per gate, four for controlled rotations. It also works with noise channels and density matrices.
```cpp
Circuit c(1);
c.ry(0, Circuit::weight(0)).depolarizing(0, 0.1);
PauliHamiltonian Z(1);
Z.add_term("Z", 1.0);
double th = 0.5;
auto g = c.parameter_shift(QuantumState(1, false), { Z }, { 1.0 }, { th });
CHECK(near(g.values[0], 0.9 * std::cos(th), 1e-6));
CHECK(near(g.d_weights[0], -0.9 * std::sin(th), 1e-6));
```

---

## Matrix

`Matrix` is a batched, complex, column-major matrix. Its batch is sharded across GPUs, and it is backed by cuBLAS, cuSOLVER, or the CPU fallbacks. Shapes broadcast: an operand with batch 1, or a `1x1` operand, is broadcast.

### Constructors and shape: `Matrix(rows, cols, init = ZERO)`, `Matrix(batch, rows, cols, init = ZERO)`, `rows`, `cols`, `batch`, `numel`, `shape`, `dim`, `empty`
```cpp
Matrix A(3, 4);                                   // 3x4 zeros
Matrix B(5, 2, 2, ONE);                           // 5 matrices of 2x2 ones
CHECK(A.rows() == 3 && A.cols() == 4 && A.batch() == 1 && A.numel() == 12);
auto [b, r, c] = B.shape();
CHECK(b == 5 && r == 2 && c == 2);
CHECK(B.dim('b') == 5 && B.dim('r') == 2 && B.dim('c') == 2);
CHECK(Matrix().empty());
```

### `reshape(b, r, c)` and `resize(batch, rows, cols)`
`reshape` keeps the data in column-major order. `resize` reallocates and leaves the contents undefined.
```cpp
Matrix v(4, 1);
v.from_host({ ONE, cxMake(2, 0), cxMake(3, 0), cxMake(4, 0) });
v.reshape(1, 2, 2);                               // [[1,3],[2,4]]
CHECK(near(v.at(0, 1).x, 3));
Matrix w;
w.resize(2, 3, 3);
w.zeros();
CHECK(w.batch() == 2 && w.rows() == 3);
```

### Filling: `resetValue(v)`, `zeros()`, `identity()`, `random(lo, hi, seed = -1)`
```cpp
Matrix M(2, 3, 3);
M.resetValue(cxMake(2, 0));
CHECK(near(M.at(1, 2, 2).x, 2));
M.identity();
CHECK(near(M.at(1, 1, 1).x, 1) && near(M.at(1, 0, 1).x, 0));
M.random(-1, 1, 42);                              // uniform real entries
CHECK(M.max_abs() <= 1);
M.zeros();
CHECK(M.isZero());
```

### Element access: `operator()(i, j, v)`, `operator()(b, i, j, v)`, `at(i, j)`, `at(b, i, j)`
```cpp
Matrix M(2, 2, 2);
M(0, 1, cxMake(5, 0));                            // set entry (0,1) of batch 0
M(1, 1, 0, cxMake(0, 7));                         // set entry (1,0) of batch 1
CHECK(near(M.at(0, 1).x, 5) && near(M.at(1, 1, 0).y, 7));
```

### Host copies: `to_host()`, `from_host(vector)`
The layout is `(batch, rows, cols)` column-major.
```cpp
Matrix M(2, 2);
M.from_host({ cxMake(1, 0), cxMake(2, 0), cxMake(3, 0), cxMake(4, 0) });  // [[1,3],[2,4]]
auto h = M.to_host();
CHECK(near(h[2].x, 3) && near(M.at(0, 1).x, 3));
```

### Batches: `get_batch(b)`, `set_batch(b, src)`, `stack(mats)`, `repeat(src, n)`, `tile(src, n)`
`repeat` makes `n` copies of a batch-1 matrix. `tile` repeats the whole batch `n` times, giving batch `src.batch()·n`.
```cpp
Matrix A(2, 2, ONE), B(2, 2, cxMake(2, 0));
Matrix S;
S.stack({ &A, &B });                              // batch 2
CHECK(S.batch() == 2 && near(S.get_batch(1).at(0, 0).x, 2));
S.set_batch(0, B);
CHECK(near(S.at(0, 0, 0).x, 2));
Matrix R;
R.repeat(A, 3);                                   // 3 copies of A
CHECK(R.batch() == 3);
Matrix T;
T.tile(S, 2);                                     // whole batch twice: entry e = S entry (e mod 2)
CHECK(T.batch() == 4 && near(T.at(3, 0, 0).x, 2));
```

### Products: `Matrix::gemm(alpha, A, B, beta, C)`, `operator&`, `matmul(mats)`, `kron(mats)`
`gemm` computes `C = αAB + βC` with batch broadcasting. `A & B` is the batched matrix product. `matmul` multiplies a chain of matrices in the optimal order. `kron` is the Kronecker product.
```cpp
Matrix X = Matrix::pauli("X"), Z = Matrix::pauli("Z");
Matrix C(2, 2);
Matrix::gemm(ONE, X, Z, ZERO, C);                 // XZ = -iY
CHECK(near(C.at(0, 1).x, -1) && near(C.at(1, 0).x, 1));
Matrix P = X & X;                                 // I
CHECK(near(P.at(0, 0).x, 1) && near(P.at(0, 1).x, 0));
Matrix M;
M.matmul({ &X, &Z, &X });                         // XZX = -Z
CHECK(near(M.at(0, 0).x, -1));
Matrix K;
K.kron({ &X, &Z });                               // X (x) Z, 4x4
CHECK(K.rows() == 4 && near(K.at(0, 2).x, 1) && near(K.at(1, 3).x, -1));
```

### `Matrix::lincomb(out, {{c, &X}, …}, cI = ZERO)`
This computes `out = Σ c_k X_k + cI·I`, for one to four terms, in a single pass.
```cpp
Matrix X = Matrix::pauli("X"), Z = Matrix::pauli("Z"), out;
Matrix::lincomb(out, { { cxMake(2, 0), &X }, { cxMake(3, 0), &Z } }, cxMake(1, 0));  // 2X + 3Z + I
CHECK(near(out.at(0, 0).x, 4) && near(out.at(1, 1).x, -2) && near(out.at(0, 1).x, 2));
```

### Transposes: `transpose(rhs)` (conjugate), `transpose_of(rhs, conjugate)`, `fast_transpose(rhs)`, and the free functions `adjoint(M)` / `transpose(M)`
```cpp
Matrix A(2, 2);
A(0, 1, cxMake(1, 2));
Matrix H;
H.transpose(A);                                   // A^H
CHECK(near(H.at(1, 0).y, -2));
Matrix T;
T.transpose_of(A, false);                         // A^T
CHECK(near(T.at(1, 0).y, 2));
Matrix V;
V.fast_transpose(A);                              // lazy A^H view
CHECK(V.is_view() && near(V.at(1, 0).y, -2));
CHECK(near(adjoint(A).at(1, 0).y, -2) && near(transpose(A).at(1, 0).y, 2));
```

### `solve(A, B)`
This computes `this = A⁻¹ B`, batched, using LU.
```cpp
Matrix A(2, 2), B(2, 1);
A.from_host({ cxMake(2, 0), ZERO, ZERO, cxMake(4, 0) });  // diag(2,4)
B.from_host({ cxMake(2, 0), cxMake(8, 0) });
Matrix x;
x.solve(A, B);
CHECK(near(x.at(0, 0).x, 1, 1e-9) && near(x.at(1, 0).x, 2, 1e-9));
```

### Pauli matrices: `Matrix::pauli(str)` and `add_pauli(str, coef = ONE)`
```cpp
Matrix ZZ = Matrix::pauli("ZZ");                  // diag(1,-1,-1,1)
CHECK(near(ZZ.at(1, 1).x, -1) && near(ZZ.at(3, 3).x, 1));
Matrix H;
H.add_pauli("XI", cxMake(0.5, 0));                // allocates 4x4 on first use
H.add_pauli("IZ");
CHECK(H.isHermitian() && near(H.at(0, 0).x, 1));
```

### Element-wise arithmetic: `add`, `sub`, `mul`, `div` (each takes `R` and an optional factor β, giving `this ∘= β·R`), and `scale(α)`
```cpp
Matrix A(2, 2, cxMake(6, 0)), B(2, 2, cxMake(2, 0));
A.add(B);                     CHECK(near(A.at(0, 0).x, 8));
A.sub(B, cxMake(3, 0));       CHECK(near(A.at(0, 0).x, 2));    // A -= 3B
A.mul(B);                     CHECK(near(A.at(0, 0).x, 4));
A.div(B);                     CHECK(near(A.at(0, 0).x, 2));
A.scale(cxMake(0, 1));        CHECK(near(A.at(0, 0).y, 2));    // times i
```

### Operators: `+ - * /` (element-wise, with a matrix or a scalar `cuDtype`), unary `-`, `+= -= *= /=`, `&` (matrix product), and `<<` (print)
```cpp
Matrix A(2, 2, cxMake(3, 0)), B(2, 2, ONE);
Matrix C = (A + B) * A - B / cxMake(2, 0);        // element-wise
CHECK(near(C.at(0, 0).x, 11.5));
Matrix D = cxMake(2, 0) * A + ONE;                // scalar broadcast
CHECK(near(D.at(1, 1).x, 7));
D -= A;  D *= cxMake(2, 0);  D /= B;  D += ONE;
CHECK(near(D.at(0, 0).x, 9));
CHECK(near((-B).at(0, 0).x, -1));
std::ostringstream os;
os << Matrix::pauli("X");                         // pretty-print
CHECK(!os.str().empty());
```

### Matrix functions: `matrix_exp(s)`, `fast_matrix_exp(s, deg = 13)`, `expm_multiply(A, t, B)`, `eigh(evals, evecs)`
`matrix_exp` computes `exp(s·A)` in place for a Hermitian `A`, using an eigendecomposition. `fast_matrix_exp` works for any `A`, using scaling-and-squaring Padé. `expm_multiply` computes `exp(tA)·B` without forming the exponential. `eigh` is the Hermitian eigendecomposition, and the eigenvalues are returned as a `(batch, m, 1)` matrix.
```cpp
Matrix U = Matrix::pauli("X");
U.matrix_exp(cxMake(0, -PI / 2));                 // exp(-i pi/2 X) = -iX
CHECK(near(U.at(0, 1).y, -1, 1e-9));
Matrix V = Matrix::pauli("Y");
V.fast_matrix_exp(cxMake(0, -PI / 2));            // -iY
CHECK(near(V.at(1, 0).x, 1, 1e-9));
Matrix psi(2, 1);
psi(0, 0, ONE);
Matrix out;
out.expm_multiply(Matrix::pauli("X"), cxMake(0, -PI / 2), psi);  // -i|1>
CHECK(near(out.at(1, 0).y, -1, 1e-9));
Matrix ev, vec;
Matrix::pauli("X").eigh(ev, vec);                 // eigenvalues -1, 1
CHECK(near(ev.at(0, 0).x, -1, 1e-9) && near(ev.at(1, 0).x, 1, 1e-9));
CHECK(vec.rows() == 2 && vec.cols() == 2);
```

### Reductions: `norm1`, `norm_fro`, `frobenius`, `max_abs`, `trace`, `sum`, `Matrix::inner`, `Matrix::trace_product`
Each reduction returns one value per batch entry, except `frobenius` and `max_abs`, which reduce over the whole batch.
```cpp
Matrix A(2, 2);
A.from_host({ cxMake(1, 0), cxMake(-2, 0), cxMake(3, 0), cxMake(4, 0) });  // [[1,3],[-2,4]]
CHECK(near(A.norm1()[0], 7));                     // max column abs sum
CHECK(near(A.norm_fro()[0], std::sqrt(30.0)) && near(A.frobenius(), std::sqrt(30.0)));
CHECK(near(A.max_abs(), 4));
CHECK(near(A.trace()[0].x, 5) && near(A.sum()[0].x, 6));
CHECK(near(Matrix::inner(A, A)[0].x, 30));        // sum conj(A).*A
Matrix X = Matrix::pauli("X");
CHECK(near(Matrix::trace_product(X, X)[0].x, 2)); // tr(XX)
```

### Checks: `isZero(tol = 1e-5)`, `isHermitian(tol = 1e-7)`
```cpp
CHECK(Matrix(3, 3).isZero());
CHECK(Matrix::pauli("Y").isHermitian());
Matrix A(2, 2);
A(0, 1, ONE);
CHECK(!A.isHermitian());
```

---

## Runtime and memory (namespace `qc`)

### `qc::runtime()`: `kind`, `gpu`, `num_devices`, `device(k)`, `home_device`, `num_threads`, `peer_access_all`, `print_info`
```cpp
auto& rt = qc::runtime();
std::ostringstream os;
rt.print_info(os);                                // backend, GPUs, threads
CHECK(!os.str().empty());
if (rt.gpu()) {
    CHECK(rt.num_devices() >= 1 && rt.device(0) == rt.home_device());
    CHECK(rt.kind() != qc::BackendKind::CPU);
    bool p2p = rt.peer_access_all();              // all GPU pairs have peer access
    (void)p2p;
} else {
    CHECK(rt.num_devices() == 0 && rt.home_device() == qc::HOST);
}
CHECK(rt.num_threads() >= 1);
```

### Memory statistics: `qc::memory_stats()`, `qc::reset_peak_memory()`, `qc::trim_memory_pools()`
`MemoryStats` has the fields `device` (`qc::HOST` or a GPU id), `in_use`, `peak`, `cached`, `buffers`, `allocations`, and `cache_hits`.
```cpp
qc::reset_peak_memory();
{
    QuantumState big(18);                         // 4 MiB of amplitudes in double precision
    auto st = qc::memory_stats();
    size_t peak = 0;
    for (auto& m : st) peak += m.peak;
    CHECK(peak >= (size_t(1) << 18) * sizeof(cuDtype));
}
qc::trim_memory_pools();                          // return cached GPU memory to the driver
```

### `qc::Buffer<T>(device, count)`: `get`, `size`, `device`, `zero`, `to_host`, `from_host`, and `qc::mem_copy`
`Buffer<T>` is an RAII array on a GPU or on the host (`qc::HOST`). `mem_copy(dst, dst_dev, src, src_dev, bytes)` copies between any pair of devices.
```cpp
int dev = qc::runtime().home_device();            // a GPU, or HOST on the CPU backend
qc::Buffer<double> a(dev, 4);
a.from_host({ 1, 2, 3, 4 });
CHECK(a.size() == 4 && a.device() == dev && a.get() != nullptr);
qc::Buffer<double> b(dev, 4);
qc::mem_copy(b.get(), dev, a.get(), dev, 4 * sizeof(double));
CHECK(b.to_host()[3] == 4);
b.zero();
CHECK(b.to_host()[0] == 0);
```

### `qc::launch_for(device, n, f)`, `qc::cpu_parallel_for(n, f, grain = 4096)`, `qc::device_sync(device)`
`launch_for` runs `f(i)` for `i` in `[0, n)` on `device`: a GPU kernel, or the CPU pool when `device` is `qc::HOST`. Mark lambdas `QC_HD` and compile with `--extended-lambda`. `launch_for` is asynchronous on GPUs, so call `device_sync` before you read the results.
```cpp
int dev = qc::runtime().home_device();
qc::Buffer<double> buf(dev, 1000);
double* p = buf.get();
qc::launch_for(dev, 1000, [=] QC_HD (qc::index_t i) { p[i] = 2.0 * i; });
if (dev != qc::HOST) qc::device_sync(dev);
CHECK(buf.to_host()[999] == 1998);

std::vector<double> h(100000);
double* hp = h.data();
qc::cpu_parallel_for(100000, [=](qc::index_t i) { hp[i] = (double)i; });
CHECK(h[99999] == 99999);
```

---

## Random states (`random_quantum.hpp`)

### `Random(seed = -1)`, `random_amplitude(size)`, `random_vector(low, high, size)`
`random_amplitude` returns a normalized vector of `size` real, non-negative amplitudes, ready for `QuantumState::from_host`. `random_vector` returns uniform real values in `[low, high)`.
```cpp
Random rng(42);
auto amp = rng.random_amplitude(8);
double total = 0;
for (auto& a : amp) total += cxAbs2(a);
CHECK(amp.size() == 8 && near(total, 1, 1e-9));
QuantumState s(3);
s.from_host(amp);
CHECK(near(s.norms()[0], 1, 1e-6));
auto v = rng.random_vector(-1, 1, 5);
for (auto& x : v) CHECK(x.x >= -1 && x.x < 1 && x.y == 0);
```

---

## Environment variables

These are read once, at start-up.

| variable | effect | default |
|---|---|---|
| `QC_BACKEND=cpu` | force the CPU backend | the GPU if present |
| `QC_DEVICES=0,2` | restrict the set of GPUs | all GPUs |
| `QC_NUM_THREADS=8` | CPU worker threads | all hardware threads |
| `QC_SPIN_US=200` | how long idle CPU workers poll before they sleep | built-in |
| `QC_VERBOSE=1` | print the backend configuration at start-up | off |
| `QC_DISTRIBUTE_QUBITS=24` | qubit count from which a single state vector is split across GPUs | 26 |
| `QC_HOST_CACHE_MB=4096` | cap on the host memory cache | 1/8 of RAM |

```sh
QC_DEVICES=0 QC_VERBOSE=1 ./app            # Linux/macOS: first GPU only
set QC_BACKEND=cpu && app.exe              # Windows cmd: CPU backend
```
<!-- {% endraw %} -->
