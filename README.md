# QuantumCuda: GPU quantum circuit simulator for quantum machine learning

[![Release](https://img.shields.io/github/v/release/SteveMTse/QuantumML?label=release)](https://github.com/SteveMTse/QuantumML/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.12%20%7C%203.13-blue)](docs/INSTALL.md)
[![CUDA 13](https://img.shields.io/badge/CUDA-13-76b900)](docs/INSTALL.md)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20header--only-00599c)](docs/api/cpp.md)
[![Paper](https://img.shields.io/badge/paper-technical%20report-b31b1b)](paper/QuantumCuda_Paper.pdf)

**QuantumCuda** is a fast **state-vector and density-matrix quantum simulator** for
**NVIDIA GPUs (CUDA)**, AMD GPUs (HIP/ROCm), Apple GPUs (Metal) and multi-core CPUs.
It is built for **variational quantum algorithms (VQA)** and **parameterized quantum
circuit (PQC)** training. It simulates a whole **batch of circuits in one GPU
launch** and computes **exact adjoint gradients**. You can use it from **Python
(NumPy)**, as a **PyTorch layer**, or as a **header-only C++17 library**.

This repository holds the **released builds** (pip wheels, a Python source
distribution and C++ SDKs), the [tutorial](docs/TUTORIAL.md), the
[Python](docs/api/python.md) and [C++](docs/api/cpp.md) API references with an
example for every function, runnable [examples](examples), the
[benchmarks](benchmarks), and the [paper](paper/QuantumCuda_Paper.pdf).

## Features

- **Batched simulation.** One `QuantumState` holds many states, for example one per
  sample of a mini-batch. Gates, measurements and gradients process the whole
  batch in one pass, and the batch is split across **all GPUs** in the machine.
- **Parameterized circuits** with trainable weights and data inputs: `rx/ry/rz`,
  controlled rotations, `rxx/ryy/rzz`, arbitrary Pauli rotations, any unitary, and
  angle encoding. Circuits compile to fused single-qubit blocks.
- **Gradients:** the exact **adjoint method** (about the cost of three forward passes
  for any number of parameters), vector–Jacobian products, and the
  **parameter-shift rule**.
- **Noise:** depolarizing, bit flip, phase flip, amplitude and phase damping, and
  arbitrary Kraus channels. They run exactly on density matrices, or as quantum
  trajectories on state vectors.
- **Measurements:** Pauli-string and Hamiltonian expectation values, probabilities,
  marginals, reproducible shot sampling, projective measurement and post-selection.
- **Quantum information:** fidelity, trace distance, quantum kernels and Gram
  matrices, partial trace, purity, and von Neumann, Rényi and entanglement entropy.
- **Large states:** a single state vector of 26 or more qubits is distributed across GPUs.
- **Dense linear algebra:** batched complex matrices with GEMM, Kronecker products,
  solve, eigh, `expm` and `expm_multiply`.
- **Backends:** CUDA, HIP, Metal and CPU, in double or single precision, from one source.

## Install

| Platform | Command |
|---|---|
| Windows, NVIDIA GPU (Python 3.9 / 3.12 / 3.13) | `pip install https://github.com/SteveMTse/QuantumML/releases/download/v0.2.1/quantumcuda-0.2.1+cu13-cp313-cp313-win_amd64.whl` |
| Windows, CPU | `pip install https://github.com/SteveMTse/QuantumML/releases/download/v0.2.1/quantumcuda-0.2.1-cp313-cp313-win_amd64.whl` |
| Linux / macOS / any Python ≥ 3.8 (CPU, compiles) | `pip install https://github.com/SteveMTse/QuantumML/releases/download/v0.2.1/quantumcuda-0.2.1.tar.gz` |
| C++ (any OS) | download `QuantumCuda-0.2.1-win64-cuda13.zip` and use `include/quantumcuda` |

Replace `cp313` with your Python version (`cp39`, `cp312`). The CUDA wheel pulls in
NVIDIA's cuBLAS and cuSOLVER from pip, so no CUDA Toolkit is needed; it requires a
Turing-or-newer GPU and a driver with CUDA 13 support. See [docs/INSTALL.md](docs/INSTALL.md)
and [tutorial section 2](docs/TUTORIAL.md#2-installation).

## Quick start (Python)

```python
import numpy as np
import quantumcuda as qc

print(qc.backend_info())                     # e.g. "CUDA backend, 2 GPU(s), double precision"

# a 2-qubit PQC: encode 2 features, one trainable rotation, an entangler
circ = qc.Circuit(2).angle_encoding([0, 1]).ry(0, qc.weight(0)).cx(0, 1)

X = np.random.rand(8, 2)                     # a batch of 8 samples
values = circ.forward(["ZI", "IZ"], weights=[0.3], inputs=X)
print(values.shape)                          # (8, 2): <Z0>, <Z1> for each sample

# exact gradient of <Z0> with respect to the weight (adjoint method)
H = qc.PauliHamiltonian(2)
H.add_term("ZI", 1.0)
g = circ.value_and_grad(H, weights=[0.3], inputs=X)
print(g.values.shape, g.d_weights.shape)     # (8, 1) values, (8, 1) per-sample gradients
```

## Quick start (PyTorch)

```python
import torch
import quantumcuda as qc
from quantumcuda.nn import QuantumLayer

circ = qc.Circuit(4).angle_encoding([0, 1, 2, 3])
for q in range(4):
    circ.ry(q, qc.weight(q))
for q in range(3):
    circ.cx(q, q + 1)

model = torch.nn.Sequential(QuantumLayer(circ, ["ZIII", "IIIZ"]), torch.nn.Linear(2, 1))
loss = model(torch.rand(32, 4)).pow(2).mean()
loss.backward()                              # adjoint gradients flow into the circuit weights
```

## Quick start (C++)

```cpp
#include "quantum_state.hpp"
#include "circuit.hpp"

int main() {
    Circuit c(2);
    c.angle_encoding({ 0, 1 }).ry(0, Circuit::weight(0)).cx(0, 1);
    PauliHamiltonian z0(2);
    z0.add_term("ZI", 1.0);                                 // <Z0>
    QuantumState batch(2, true, 8);                          // 8 samples, all on the GPU(s)
    std::vector<dtype> x(16, 0.5);                           // 8 x 2 inputs
    auto g = c.value_and_grad(batch, z0, { 0.3 }, x);        // values and adjoint gradients
    std::cout << g.values[0] << " " << g.d_weights[0] << "\n";   // cos(0.8) -sin(0.8)
}
```

```bash
nvcc -std=c++17 -O3 -arch=native -I QuantumCuda-0.2.1-win64-cuda13/include/quantumcuda main.cu -lcublas -lcusolver -o main
g++  -std=c++17 -O3 -pthread    -I QuantumCuda-0.2.1-win64-cuda13/include/quantumcuda -x c++ main.cu -o main   # CPU only
```

## Performance

Results at 15 qubits, in double precision (medians), from the
[paper](paper/QuantumCuda_Paper.pdf):

| | QC A100 | QC RTX 4090 | QC both GPUs | QC CPU | Qiskit Aer (CPU) | PennyLane Lightning (CPU) |
|---|---|---|---|---|---|---|
| Circuit + ⟨H⟩ (ms) | 1.51 | 3.68 | 1.61 | 11.56 | 34.35 | 45.08 |
| Gradient, 300 params (ms) | 3.66 | 7.76 | 3.74 | 42.63 | 7,405 | 103 |
| Circuits/s, batch 1024 | 5,477 | 3,069 | 5,852 | 369 | 81 | 29 |
| PQC training (s) | 3.72 | 5.77 | 4.28 | 31.19 | – | 614.0 |

How these were measured:

* The machine has an NVIDIA A100, an RTX 4090 and a 28-core Xeon w7-3465X, running Windows 11.
* The Qiskit Aer and PennyLane Lightning baselines use their CPU builds, the only builds available for Windows.
* Every amplitude agrees with an independent NumPy reference to within 8.7 × 10⁻¹⁷.
* All 96 training runs at 10–15 qubits reach at least 99.5 % test accuracy.

The scripts and raw data are in [benchmarks/](benchmarks).

## Documentation

| | |
|---|---|
| [Tutorial](docs/TUTORIAL.md) | Everything from installation to training a PQC classifier, in 21 sections |
| [Python API reference](docs/api/python.md) | Every function, class and method, each with a runnable example |
| [C++ API reference](docs/api/cpp.md) | Every class, method and free function, each with a compiled example |
| [Install guide](docs/INSTALL.md) | Which package to download, with commands |
| [Examples](examples) | `train_pqc` (C++ and PyTorch), and the tutorial programs |
| [Benchmarks](docs/BENCHMARKS.md) | 10-qubit PQC benchmark; [paper benchmarks and data](benchmarks) |
| [Paper](paper/QuantumCuda_Paper.pdf) | Design, validation and performance ([LaTeX source](paper/source)) |
| [Website](https://stevemtse.github.io/QuantumML/) | These documents on GitHub Pages |

The API examples are tested: `python tests/run_doc_examples.py` runs every Python
example, and `--cpp --sdk <unzipped SDK>` compiles and runs every C++ example.

## Citing

If you use QuantumCuda in your research, please cite the technical report:

```bibtex
@techreport{tse2026quantumcuda,
  author      = {Tse, Steve M},
  title       = {{QuantumCuda}: A Header-Only, Multi-Backend State-Vector Simulator for Batched Variational Quantum Circuits on {GPUs}},
  institution = {GitHub},
  type        = {Technical report},
  year        = {2026},
  url         = {https://github.com/SteveMTse/QuantumML}
}
```

The paper is a technical report and has not been peer reviewed. GitHub's
"Cite this repository" button uses [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE) © 2026 Steve M Tse.

<sub>Keywords: quantum computing, quantum simulator, GPU quantum simulator, CUDA,
state vector simulator, density matrix, quantum machine learning, QML,
variational quantum algorithms, VQE, QAOA, parameterized quantum circuits, PQC,
quantum neural network, adjoint differentiation, parameter shift, PyTorch,
quantum kernel, noise simulation, multi-GPU, header-only C++, Python.</sub>
