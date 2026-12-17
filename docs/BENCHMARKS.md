<!-- {% raw %} -->
# Benchmark: 10-qubit parameterized quantum circuit

[`bench_pqc.cu`](../benchmarks/bench_pqc.cu) times a hardware-efficient PQC and checks its results;
[`bench_pqc_reference.py`](../benchmarks/bench_pqc_reference.py) re-implements the same circuit in NumPy and compares
the energy, the full gradient and the final state vector.

* **Circuit:** 10 qubits × 10 layers. Each layer applies RY(θ) then RZ(φ)
  on every qubit, then a CNOT ladder q → q+1. That is 200 parameters and
  290 gates, or 190 when RZ·RY is fused into one 2×2 gate.
* **Observable:** transverse-field Ising model,
  H = Σ Z<sub>i</sub>Z<sub>i+1</sub> + 0.7 Σ X<sub>i</sub> (19 Pauli terms).
* **Gradient:** parameter shift,
  ∂E/∂θ<sub>k</sub> = [E(θ + π/2·e<sub>k</sub>) − E(θ − π/2·e<sub>k</sub>)] / 2.
  That takes 400 circuits.

```bash
# in benchmarks/, with INC=<unzipped SDK>/include/quantumcuda (or use the SDK's prebuilt bin/bench_pqc)
nvcc -std=c++17 -O2 --extended-lambda -arch=native -I $INC bench_pqc.cu -lcublas -lcusolver -o bench_pqc
g++  -std=c++17 -O2 -I $INC -x c++ bench_pqc.cu -pthread -o bench_pqc        # CPU-only build

./bench_pqc --dump pqc.txt               # options: --qubits N --layers L --max-batch B --quick
python3 bench_pqc_reference.py pqc.txt   # NumPy check (+ Qiskit Aer timing if installed)
```

## Results

**Machine:** 4-core Intel Xeon @ 2.1 GHz, CPU backend with 4 threads, double
precision, no GPU. Each figure is the median wall time over repeated runs.
Times include building the gate matrices, allocating the state and computing
⟨H⟩.

| Task | Before¹ | After | Speed-up |
|---|---:|---:|---:|
| 1 circuit, separate RY/RZ gates | 1.77 ms | 0.61 ms | 2.9× |
| 1 circuit, fused RZ·RY gates | 1.12 ms | 0.38 ms | 3.0× |
| 1 circuit, `apply_pauli_rotation` | 1.11 ms | 0.94 ms | 1.2× |
| 1 circuit, dense 2¹⁰×2¹⁰ layer unitaries (original approach) | 283 ms | 272 ms | — |
| 1024 circuits in one batch (per circuit) | 347 µs | 191 µs | 1.8× |
| Gradient, 400 circuits one at a time | 442 ms | 179 ms | 2.5× |
| Gradient, 400 circuits as one batch | 194 ms | **92 ms** | 2.1× |
| Density matrix (2²⁰ entries), 1 circuit | 752 ms | 266 ms | 2.8× |

¹ "Before" is commit `b282c0d`. The "after" column adds the gate-kernel
changes described below.

**Baselines on the same machine, from `bench_pqc_reference.py`:**

| Task | QuantumCuda | NumPy (batched) | Qiskit Aer 0.18 (statevector)² |
|---|---:|---:|---:|
| 1 circuit + ⟨H⟩ | 0.38 ms | 5.7 ms | 13.1 ms |
| Gradient (400 circuits) | 92 ms | 397 ms | 585 ms |

² Aer is called through `EstimatorV2`. Its times include Python-side
parameter binding and circuit handling, which dominate at 10 qubits, so treat
them as end-to-end figures rather than raw simulation speed.

**Correctness:** every benchmark run checks the following.

* The separate-gate, Pauli-rotation, dense and density-matrix paths agree to
  below 1e-15.
* The state stays normalized.
* The batched and sequential gradients are identical.
* The gradient agrees with central finite differences to 3e-10.
* Against NumPy, the energy, all 200 gradient components and all 1024
  amplitudes agree to below 1e-15.
* Against Aer, the energy agrees to 7e-16.

## What the numbers say

* **Matrix-free gates vs dense unitaries:** applying gates to the state is
  about 700× faster than building a 1024×1024 matrix per layer and
  multiplying. The dense approach also stops being feasible beyond about
  14 qubits.
* **Fuse single-qubit rotations:** fusing RZ·RY into one 2×2 matrix makes a
  circuit about 1.6× faster than applying RY and RZ separately, because the
  state is swept half as often. Use `apply_gate` with batched matrices for
  rotations. `apply_pauli_rotation` is meant for multi-qubit Pauli strings
  (e.g. ZZ or XX rotations).
* **Batch the parameter sets:** putting all 400 parameter-shift circuits in
  one `QuantumState` (batch = 400) gives the whole gradient in 92 ms. That is
  twice as fast as running them one at a time, and the batch is spread over
  the CPU threads or GPUs.

## Circuit API, adjoint gradients and measurements

`bench_pqc` sections 5 to 7 run the same ansatz through `Circuit` (the
parameterized-circuit object) and time the gradient methods and the batched
measurements. Same machine (4 CPU threads, double precision, no GPU); the
machine is a shared VM, so repeated runs differ by up to about 30%.

**Circuit forward pass with ⟨H⟩** (one weight row per batch entry; runs of
single-qubit rotations are fused into one sweep):

| Batch | Time | Per circuit |
|---:|---:|---:|
| 1 | 0.32 ms | 320 µs |
| 64 | 19.1 ms | 299 µs |
| 1024 | 148 ms | 144 µs |

**Gradient of ⟨H⟩ with respect to all 200 weights, one parameter set:**

| Method | Time | Cost |
|---|---:|---:|
| Forward pass + ⟨H⟩ | 0.32 ms | 1× |
| `value_and_grad` (adjoint differentiation) | **1.48 ms** | 4.6 forward passes |
| `parameter_shift` (400 shifted circuits, batched) | 59.5 ms | 186 forward passes |

The adjoint method is 40× faster than the parameter-shift rule here, and the
gap grows with the number of parameters: adjoint costs a fixed few passes,
the shift rule two circuits per parameter. Both agree to 1e-15, and with the
NumPy reference.

**A training step** (RY angle encoding of 10 features, the 10-layer ansatz,
weights shared by the batch, ⟨H⟩ per sample, gradients with respect to the
weights and the inputs):

| Batch | Forward (loss only) | `value_and_grad` | Ratio |
|---:|---:|---:|---:|
| 16 | 10.9 ms | 29.2 ms | 2.7× |
| 64 | 16.5 ms | 50.1 ms | 3.0× |
| 256 | 49.3 ms | 155 ms | 3.1× |
| 1024 | 141 ms | 504 ms | 3.6× |

The backward sweep fuses each run of single-qubit gates into one pass over
the forward state and the adjoint state: it accumulates the contribution of
every rotation in the run and undoes the run in the same kernel
(`qc::accumulate_into`). Before that change the adjoint gradient cost 6.8×
a forward pass.

**Batched measurements on 1024 output states:**

| Measurement | Time | Per state |
|---|---:|---:|
| ⟨H⟩, 19 Pauli terms | 18.2 ms | 17.8 µs |
| ⟨Z<sub>q</sub>⟩ of all 10 qubits (`expectation_z`) | 3.7 ms | 3.6 µs |
| the same as 10 Pauli strings (`expectations`) | 22.3 ms | 21.7 µs |
| Marginal distribution of 3 qubits | 0.98 ms | 1.0 µs |
| 1000 shots per state (`sample`) | 38.1 ms | 37 µs |
| Projective measurement of 2 qubits (`measure`) | 2.4 ms | 2.3 µs |

`expectation_z` sweeps the states once per 8 qubits and adds ±|a|² to each
qubit's sum, which makes it 6× faster than measuring the same Z strings as
general Pauli observables.

## Kernel changes made after the first measurement

The first run showed the single-qubit gate kernel spending about 11 ns, or
about 200 instructions, per amplitude pair. The arithmetic itself needs about
30 instructions. Two changes fixed most of this:

1. **No 64-bit integer division per element.** The batch index was computed
   as `t / groups` for every amplitude group. `groups` is always a power of
   two, so it is now a shift. This applies to the gate, Pauli-rotation,
   Taylor-step and copy kernels, and to the CPU reductions. It helps the CUDA
   kernels too, since 64-bit division is emulated on GPUs.
2. **A CPU `run_range` path for gates.** `qc::cpu_parallel_for` now calls a
   functor's optional `run_range(lo, hi)` once per chunk instead of
   `operator()(i)` once per element. The gate kernel uses it to do the
   following once per batch entry instead of once per group:
   * compute the target offsets;
   * conjugate and load the gate matrix into registers;
   * resolve the chunk base pointer.

   One-qubit gates also get a specialized 2×2 inner loop. The CUDA kernel is
   unchanged apart from (1).

As a result, a gate costs about 4.5 ns per amplitude pair on one thread, and
1.8 ns with 4 threads at large batch. the test suite gained a check of 3-, 4- and
5-qubit gates with controls and batched matrices against a direct
implementation of the definition. It also gained a controlled 3-qubit gate on
a density matrix.

## Not measured: GPUs

These numbers come from a machine without a GPU. Run `./bench_pqc` on your GPU
machine for real figures; it prints which backend it used.

At 10 qubits a state holds only 1024 amplitudes (16 KB). Each gate is
therefore far too small to keep a GPU busy, and the time per gate will be
dominated by kernel launch and host-to-device copy latency (a few µs each).
Expect a single circuit on a GPU to be no faster than the CPU figures above.
Large batches of parameter sets, the gradient for example, and larger qubit
counts are where the GPU backend should pay off.
<!-- {% endraw %} -->
