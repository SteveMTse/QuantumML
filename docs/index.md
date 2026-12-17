---
title: QuantumCuda — GPU quantum circuit simulator for quantum machine learning
---

# QuantumCuda

**QuantumCuda** is a fast **quantum circuit simulator** for **NVIDIA GPUs (CUDA)**,
AMD GPUs (HIP), Apple GPUs (Metal) and multi-core CPUs. It works with state vectors
and density matrices, and is built for **quantum machine learning**:

* it trains **parameterized quantum circuits (PQCs)** on a whole mini-batch in one GPU launch;
* it computes **exact adjoint gradients** and parameter-shift gradients;
* it simulates **noise channels**;
* it has a **PyTorch layer**;
* the core is a **header-only C++17** library.

* **[Download v0.2.1](https://github.com/SteveMTse/QuantumML/releases/tag/v0.2.1)**: pip wheels for Windows (CUDA and CPU), a Python source distribution for any OS, and C++ SDKs
* **[Install guide](INSTALL.md)**
* **[Tutorial](TUTORIAL.md)**: installation, matrices, states, measurements, circuits, gradients, noise, Python and PyTorch, and full PQC training examples
* **[Python API reference](api/python.md)**: every function, class and method, each with a runnable example
* **[C++ API reference](api/cpp.md)**: every class, method and free function, each with a compiled example
* **[Benchmarks](BENCHMARKS.md)**
* **[Paper (PDF)](https://github.com/SteveMTse/QuantumML/blob/main/paper/QuantumCuda_Paper.pdf)**: design, validation against Qiskit Aer and PennyLane Lightning, and performance at 10–15 qubits
* **[Source of this site, examples and data](https://github.com/SteveMTse/QuantumML)**

```python
import numpy as np
import quantumcuda as qc

circ = qc.Circuit(2).angle_encoding([0, 1]).ry(0, qc.weight(0)).cx(0, 1)
values = circ.forward(["ZI", "IZ"], weights=[0.3], inputs=np.random.rand(8, 2))   # (8, 2)
```

MIT license · © 2026 Steve M Tse
