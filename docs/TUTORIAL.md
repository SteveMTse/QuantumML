<!-- {% raw %} -->
# QuantumCuda Tutorial

QuantumCuda is a header-only C++ library for simulating quantum systems with
dense complex linear algebra. It runs on **every NVIDIA GPU in the machine**
and falls back to a **multi-threaded CPU backend** when no GPU is present.

The library is built around two classes:

* **`Matrix`**: a *batch* of complex, column-major matrices of shape
  `(batch, rows, cols)`. It supports NumPy-style broadcasting, batched
  products, Kronecker products, linear solves, Hermitian eigen-decomposition
  and fast matrix exponentials.
* **`QuantumState`**: a batch of pure states or density matrices. Gates,
  Pauli rotations and Pauli-Hamiltonian time evolution are applied
  *matrix-free*, which scales to 30+ qubits. Measurements (expectation values,
  probabilities, shots, projective measurement) and state comparisons
  (fidelity, kernels, partial traces, entropies) work on the whole batch in
  one pass.
* **`Circuit`**: a parameterized quantum circuit with trainable weights and
  data inputs, run on a whole batch of samples at once, with exact gradients
  (adjoint differentiation and the parameter-shift rule) and noise channels.
  This is the building block for quantum machine learning and PQC training.

A **Python package** (`quantumcuda`, installed with pip) exposes all of this to NumPy, and
`quantumcuda.nn.QuantumLayer` makes a circuit a PyTorch layer.

**Where the code comes from.** Every snippet can be compiled and run as-is:

| Sections | Program |
|---|---|
| 3–10 (matrices, states) | [`examples/cpp/tutorial_examples.cu`](../examples/cpp/tutorial_examples.cu) |
| 11–15 (measurements, comparisons, circuits, gradients, noise) | [`examples/cpp/tutorial_qml.cu`](../examples/cpp/tutorial_qml.cu), which checks every result |
| 16 (Python) | [`examples/python/tutorial_python.py`](../examples/python/tutorial_python.py), which checks every result |
| 17 (training a PQC in C++) | [`examples/cpp/train_pqc.cu`](../examples/cpp/train_pqc.cu) |
| 18 (training a PQC in PyTorch) | [`examples/python/train_pqc.py`](../examples/python/train_pqc.py) |

If you are here for quantum machine learning, read sections 9, 11, 13 and 14,
then the full training example in section 17 (C++) or 18 (PyTorch).

---

## Contents

1. [Files and design](#1-files-and-design)
2. [Installation](#2-installation)
3. [Backends: all GPUs, or CPU threads](#3-backends-all-gpus-or-cpu-threads)
4. [Matrix basics](#4-matrix-basics)
5. [Batches and NumPy-style broadcasting](#5-batches-and-numpy-style-broadcasting)
6. [Linear algebra](#6-linear-algebra)
7. [Matrix exponentials](#7-matrix-exponentials)
8. [Pauli strings](#8-pauli-strings)
9. [Quantum states](#9-quantum-states)
10. [Simulating many qubits](#10-simulating-many-qubits)
11. [Batched measurements](#11-batched-measurements)
12. [Comparing states and quantum information](#12-comparing-states-and-quantum-information)
13. [Parameterized circuits](#13-parameterized-circuits)
14. [Gradients](#14-gradients)
15. [Noise](#15-noise)
16. [Python and PyTorch](#16-python-and-pytorch)
17. [Full example: training a PQC classifier in C++](#17-full-example-training-a-pqc-classifier-in-c)
18. [The same model in PyTorch](#18-the-same-model-in-pytorch)
19. [API reference (cheat sheet)](#19-api-reference-cheat-sheet)
20. [Testing, precision and troubleshooting](#20-testing-precision-and-troubleshooting)
21. [Migrating code written for the old version](#21-migrating-code-written-for-the-old-version)

---

## 1. Files and design

The headers are in `include/quantumcuda/` of the C++ SDK zip (and inside the
Python source distribution).

| File | Contents |
|---|---|
| `macro.hpp` | Configuration, scalar types (`dtype`, `cuDtype`), CUDA/CPU build switch |
| `utils.hpp` | Error-checking macros |
| `backend.hpp` | Runtime: GPU discovery, multi-GPU sharding, memory, CPU thread pool, parallel loops and reductions |
| `cuda_utils.cuh` | Complex arithmetic and the element-wise kernels, shared by GPU and CPU |
| `cpu_linalg.hpp` | Multi-threaded CPU GEMM, LU, and Hermitian eigensolver (no BLAS needed) |
| `matrix.hpp` | The `Matrix` class |
| `quantum_state.hpp` | `QuantumState` and `PauliHamiltonian` |
| `qs_measure.hpp` | Batched measurements (included by `quantum_state.hpp`) |
| `qs_tools.hpp` | Overlaps, fidelities, kernels, partial traces, entropies (included by `quantum_state.hpp`) |
| `circuit.hpp` | `Circuit`: parameterized circuits, gradients, noise channels |
| `random_quantum.hpp` | Random amplitudes and vectors (host side) |
| SDK `bin/` | Prebuilt programs: `tests` (128 self-checks), `train_pqc`, `bench_pqc`, `tutorial_qml`, `experiments` |
| [`examples/cpp/`](../examples/cpp) | `tutorial_examples.cu`, `tutorial_qml.cu` (the examples from this tutorial) and `train_pqc.cu` (section 17) |
| [`examples/python/`](../examples/python) | `tutorial_python.py` (section 16) and `train_pqc.py` (section 18) |
| [`benchmarks/`](../benchmarks) | The benchmark programs and scripts of the paper and of [BENCHMARKS.md](BENCHMARKS.md) |
| [`tests/`](../tests) | Python tests against an independent NumPy simulator, and the runner for every example in the [API reference](api/python.md) |
| `quantumcuda` (pip) | The Python package; `quantumcuda.nn` holds the PyTorch layer |

The library is header-only: `#include "matrix.hpp"`,
`#include "quantum_state.hpp"` and, for circuits, `#include "circuit.hpp"`,
and compile a single `.cu` file.

**How one source serves two backends.** Each element-wise operation is a small
functor (`EltwiseFn`, `KronFn`, `GateFn`, ...) with a
`__host__ __device__ operator()(index_t i)`. `qc::launch_for(device, n, f)`
runs it in one of two ways:

* on a GPU, as a grid-stride CUDA kernel;
* on the CPU, as a parallel loop on a persistent thread pool.

Dense products and factorizations use cuBLAS/cuSOLVER on GPUs and
`cpu_linalg.hpp` on the CPU.

---

## 2. Installation

There are three ways to get QuantumCuda. Pick the first one that fits:

| You want to | Install | Needs |
|---|---|---|
| Use it from Python (NumPy, PyTorch) | a **Python wheel** with `pip` (2.2) | Python 3.9+; for the GPU wheel an Nvidia GPU and driver |
| Write C++ programs, without building the library | the **C++ SDK** zip (2.3) | a C++17 compiler; CUDA Toolkit 13 for GPU programs |
| Python on Linux / macOS, or another Python version | the **source distribution** `quantumcuda-0.2.1.tar.gz` (2.2) | a C++17 compiler |
| C++ on Linux / macOS, or AMD / Apple GPUs | the **headers** from the SDK zip (2.5) | a C++17 compiler and your GPU's toolkit |

Release packages are attached to each release on the project's
[Releases page](https://github.com/SteveMTse/QuantumML/releases). The
package names say what is inside:

| File | Contents |
|---|---|
| `quantumcuda-0.2.1-cp313-cp313-win_amd64.whl` | Python 3.13, CPU backend (runs on any machine) |
| `quantumcuda-0.2.1+cu13-cp313-cp313-win_amd64.whl` | Python 3.13, CUDA backend for Nvidia GPUs |
| `quantumcuda-0.2.1.tar.gz` | Python source distribution: builds the CPU backend on any OS |
| `QuantumCuda-0.2.1-win64-cuda13.zip` | C++ SDK: headers, CMake package, docs, examples, prebuilt programs (double precision) |
| `QuantumCuda-0.2.1-win64-cuda13-float.zip` | the same, with programs built for single precision |

`cp313` is the Python version (cp39, cp312 and cp313 wheels are provided; for another Python version or another OS, use the source distribution `quantumcuda-0.2.1.tar.gz`, 2.2).

### 2.1 Requirements

* **Operating system.** The prebuilt packages are for 64-bit Windows 10/11.
  On Linux and macOS, `pip install quantumcuda-0.2.1.tar.gz` builds the
  Python package (CPU backend), and the C++ headers work with any C++17
  compiler, CUDA or ROCm toolkit (2.5).
* **GPU (optional).** An Nvidia GPU of the Turing generation or newer
  (GeForce RTX 20xx and later, T4, A100, H100, L40, RTX 50xx), with a
  driver that supports **CUDA 13** (driver 580 or newer). Check with
  `nvidia-smi`: the top line shows the highest CUDA version the driver
  supports. Older GPUs (Pascal, Volta) are not supported by CUDA 13; compile
  your program against the headers with CUDA 12 for them (2.5).
* **No GPU?** Every package also runs on the CPU, using all cores.

### 2.2 Python

Create an environment (recommended), then install the wheel for your Python
version. Pip can install straight from the download link, or from the
downloaded file:

```bat
python -m venv qc-env
qc-env\Scripts\activate

:: Nvidia GPU: the CUDA wheel. pip also installs NumPy and NVIDIA's cuBLAS /
:: cuSOLVER packages (about 1 GB), so the CUDA Toolkit is NOT needed.
pip install quantumcuda-0.2.1+cu13-cp313-cp313-win_amd64.whl

:: No Nvidia GPU: the CPU wheel (about 0.3 MB)
pip install quantumcuda-0.2.1-cp313-cp313-win_amd64.whl

:: Optional, for the PyTorch layer quantumcuda.nn.QuantumLayer
pip install torch
```

Check the installation:

```bat
python -c "import quantumcuda as qc; print(qc.__version__, qc.backend_info())"
```

prints `0.2.1 CUDA backend, 1 GPU(s), double precision` (or `CPU backend, ...`).
A first circuit:

```python
import numpy as np
import quantumcuda as qc

circ = qc.Circuit(2).angle_encoding([0, 1]).ry(0, qc.weight(0)).cx(0, 1)
values = circ.forward(["ZI", "IZ"], weights=[0.3], inputs=np.random.rand(8, 2))
print(values.shape)        # (8, 2): two expectation values for each of 8 inputs
```

Section 16 covers the Python API, and the [Python API reference](api/python.md)
has an example for every function. To test your installation, from a clone
of this repository:

```bash
pip install pytest
python -m pytest tests                    # tests against an independent NumPy simulator
python tests/run_doc_examples.py          # runs every example of the API reference
```

**Linux, macOS, or another Python version: the source distribution.**
`pip install quantumcuda-0.2.1.tar.gz` (from the Releases page) compiles the
CPU backend with your C++17 compiler (g++ 9+, clang 10+, Xcode, or the MSVC
Build Tools) in about a minute. Set `QC_FLOAT=1` first for single precision.

### 2.3 The C++ SDK

Unzip `QuantumCuda-0.2.1-win64-cuda13.zip` anywhere, for example to
`C:\QuantumCuda`. It contains:

```
QuantumCuda-0.2.1-win64-cuda13/
  include/quantumcuda/      the headers (the library is header-only)
  lib/cmake/QuantumCuda/    the CMake package for find_package
  bin/                      tests, train_pqc, bench_pqc, tutorial_qml, experiments
  share/doc/QuantumCuda/    README, this tutorial, BUILDING.md, LICENSE, examples/
```

The prebuilt programs need the cuBLAS and cuSOLVER DLLs at run time. Either
install the [CUDA Toolkit 13](https://developer.nvidia.com/cuda-downloads)
(it puts them on `PATH`), or take them from pip and put their folder on
`PATH`:

```bat
pip install nvidia-cublas nvidia-cusolver
for /f "delims=" %d in ('python -c "import nvidia, os; print(os.path.join(nvidia.__path__[0], 'cu13', 'bin', 'x86_64'))"') do set PATH=%d;%PATH%
```

Then check the installation (all checks should pass):

```bat
C:\QuantumCuda\bin\tests.exe
C:\QuantumCuda\bin\train_pqc.exe --qubits 4
```

`tests` ends with `128 passed, 0 failed`. With no usable GPU the programs
run on the CPU; `set QC_VERBOSE=1` makes the first line name the backend and
the GPUs.

### 2.4 Using QuantumCuda in your own C++ project

**With CMake** (recommended). Point `CMAKE_PREFIX_PATH` at the SDK (or at
the folder you installed a source build into) and call
`quantumcuda_setup()`, which compiles your `.cu` files for the right backend
and links the right libraries:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_sim LANGUAGES CXX CUDA)     # leave out CUDA for a CPU-only program

find_package(QuantumCuda 0.2 REQUIRED)
add_executable(my_sim main.cu)
quantumcuda_setup(my_sim)              # CUDA here; options: BACKEND CPU|CUDA|HIP|METAL, FLOAT
```

```bat
cmake -S . -B build -DCMAKE_PREFIX_PATH=C:\QuantumCuda -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --config Release
```

`main.cu` includes the headers by name:

```cpp
#include "quantum_state.hpp"
#include "circuit.hpp"

int main() {
    Circuit c(2);
    c.h(0).cx(0, 1);                                   // Bell state
    QuantumState qs(2, true, 1);
    c.run(qs);
    auto z = qs.expectation_z();                       // <Z_0>, <Z_1>
    std::printf("%s: <Z0> = %.3f\n", qc::runtime().gpu() ? "GPU" : "CPU", (double)z[0]);
    quit();
}
```

**Without CMake**, add the include folder and the libraries yourself:

```bat
nvcc -std=c++17 -O3 -arch=native -I C:\QuantumCuda\include\quantumcuda main.cu -lcublas -lcusolver -o main.exe
cl /std:c++17 /O2 /EHsc /TP /I C:\QuantumCuda\include\quantumcuda main.cu     :: CPU only, no CUDA needed
```

### 2.5 Compiling against the headers (Linux, macOS, AMD, older CUDA)

The library is header-only, so the headers in the SDK zip's
`include/quantumcuda/` are all you need on any OS. Unzip the SDK (the Windows
zip works everywhere; ignore its `bin/`), then compile your program with the
compiler that selects the backend:

```bash
INC=QuantumCuda-0.2.1-win64-cuda13/include/quantumcuda

# Nvidia GPU (CUDA 12 or 13); runs on the CPU when no GPU is found
nvcc -std=c++17 -O3 -arch=native --extended-lambda -I $INC -x cu main.cpp -lcublas -lcusolver -o main

# AMD GPU (ROCm)
hipcc -std=c++17 -O3 --offload-arch=gfx1100 -I $INC -x hip main.cpp -lhipblas -lhipsolver -o main

# Apple M-series GPU (Metal, single precision)
clang++ -std=c++17 -O3 -DFLOAT_COMPLEX -DQC_METAL -DQC_USE_LAPACK -I $INC -x c++ main.cpp \
        -framework Metal -framework Foundation -framework Accelerate -lobjc -o main

# CPU only: no GPU toolkit needed
g++ -std=c++17 -O3 -pthread -I $INC -x c++ main.cpp -o main
cl /std:c++17 /O2 /EHsc /bigobj /TP /I %INC% main.cpp            :: MSVC
```

* `-x cu` / `-x hip` / `-x c++` tell the compiler how to treat the file.
* Single precision: add `-DFLOAT_COMPLEX`. The default is double precision.
* nvcc may need `-ccbin g++-12` (or another supported host compiler) when the
  system's default g++ is newer than your CUDA version supports.
* `--extended-lambda` is needed only if you pass `QC_HD` lambdas to `qc::launch_for`.
* With CMake, `find_package(QuantumCuda)` and `quantumcuda_setup(target)`
  (2.4) work the same on every OS: point `CMAKE_PREFIX_PATH` at the unzipped SDK.

The [C++ API reference](api/cpp.md) has an example for every class, method and
function; `python tests/run_doc_examples.py --cpp-only --sdk <unzipped SDK>`
compiles and runs all of them.

### 2.6 Troubleshooting the installation

| Symptom | Cause and fix |
|---|---|
| `ImportError: quantumcuda could not load its compiled module` (CUDA wheel) | cuBLAS / cuSOLVER DLLs not found: `pip install nvidia-cublas nvidia-cusolver`, or install the CUDA Toolkit 13 |
| `backend_info()` says `CPU backend` although the machine has an Nvidia GPU | the CPU wheel is installed (`pip show quantumcuda` shows a version without `+cu13`), or the driver is older than CUDA 13 (`nvidia-smi`), or `QC_BACKEND=cpu` is set |
| `CUDA error 35` / `insufficient driver` | update the Nvidia driver to one that supports CUDA 13 |
| `no kernel image is available` | the GPU is older than Turing (sm_75); compile against the headers with CUDA 12 (2.5) |
| `pip` says no matching distribution | the wheel's `cpXY` tag does not match your Python; use the wheel for your version, or the source distribution `quantumcuda-0.2.1.tar.gz` |
| Prebuilt `tests.exe` fails with a missing `cublas64_13.dll` | put the cuBLAS / cuSOLVER folder on `PATH` (2.3) |
| `find_package(QuantumCuda)` fails | pass `-DCMAKE_PREFIX_PATH=<folder with include/ and lib/>` |
| `pip install torch` fails with a long path error | enable Windows long paths, or use a shorter environment path |

More on precision and run-time problems is in section 20.

---

## 3. Backends: all GPUs, or CPU threads

The backend is chosen the first time the library is used:

1. If the program was built with nvcc and at least one NVIDIA GPU is visible,
   the **CUDA backend** uses **all** of them. A HIP build does the same on AMD
   GPUs.
2. Otherwise the **CPU backend** uses a thread pool with one worker per
   hardware thread. In a Metal build (Apple M-series, single precision) the
   CPU backend sends its large state-vector kernels to the Apple GPU, which
   shares memory with the CPU.

```cpp
int main() {
    initialize();   // prints e.g. "[QuantumCuda] CUDA backend, 2 GPU(s): [0: NVIDIA A100] [1: ...]"
    ...             //   or     "[QuantumCuda] CPU backend, 32 thread(s)"
    quit();         // waits for outstanding GPU work
}
```

Environment variables control the runtime without recompiling:

| Variable | Effect |
|---|---|
| `QC_BACKEND=cpu` | Force the CPU backend even if GPUs exist |
| `QC_DEVICES=0,2` | Use only these GPUs (replaces the old `DEVICE_ID` macro) |
| `QC_NUM_THREADS=16` | Number of CPU worker threads |
| `QC_HOST_CACHE_MB=512` | Cap on freed host memory kept for reuse (`0` turns the cache off) |
| `QC_DISTRIBUTE_QUBITS=26` | Qubit count from which a single state vector is split across GPUs |
| `QC_VERBOSE=1` | Print the backend configuration at start-up |

### How multiple GPUs are used

* **Batched matrices** are split along the batch dimension. A matrix of batch
  `B` on `D` GPUs is stored as `min(B, D)` contiguous *shards*. Each operation
  is issued to every GPU asynchronously, so all GPUs work at the same time. Two
  matrices with the same batch size always have the same layout, so batched
  operations never move data between GPUs.
* **Batch-1 matrices** (an operator shared by the whole batch, for example)
  live on the first GPU. When they are broadcast against a sharded matrix,
  they are copied once to the other GPUs and cached. The cached copy is
  refreshed automatically when the matrix changes.
* **A single huge state vector** can be split across 2, 4, 8 or 16 GPUs
  (see [section 10](#10-simulating-many-qubits)).

To get good multi-GPU scaling, keep work batched (`batch >= number of GPUs`).

### Memory

GPU buffers come from CUDA's stream-ordered memory pool (`cudaMallocAsync`),
so temporaries such as `Matrix C = A + B;` are cheap to create and destroy.
Host memory is used only when you ask for it (`to_host`, `operator<<`, `at`).

---

## 4. Matrix basics

```cpp
Matrix A(2, 2);                      // 2 x 2, zero-filled
A(0, 0, cuDtype{ 1, 0 });            // set elements
A(0, 1, cuDtype{ 2, 0 });
A(1, 0, cuDtype{ 3, 0 });
A(1, 1, cuDtype{ 4, 0 });

Matrix B(2, 2, cuDtype{ 1, 1 });     // every entry = 1 + i
Matrix Bt(3, 2, 2);                  // batch of three 2 x 2 matrices
Bt.identity();

cuDtype a01 = A.at(0, 1);            // read one element (returns a value)
std::vector<cuDtype> h = A.to_host(); // column-major copy: 1 3 2 4
std::cout << A;                       // pretty print
```

Key points:

* **Constructors.**
  * `Matrix(rows, cols, init = 0)` creates one matrix.
  * `Matrix(batch, rows, cols, init = 0)` creates a batch.
* **Complex numbers** are `cuDtype` with fields `.x` (real) and `.y`
  (imaginary). The constants `ONE`, `ZERO` and `IMG` are predefined.
* **Element access.**
  * `A(i, j, v)` and `A(b, i, j, v)` write one element.
  * `A.at(i, j)` and `A.at(b, i, j)` read one element.

  Each call is a host/device transfer, so use them for setup, not in inner
  loops.
* **Bulk data.**
  * `to_host()` and `from_host(vec)` transfer the whole batch, column-major,
    batch entry after batch entry.
  * `random(lo, hi, seed)` fills the matrix with uniform real entries.
* **Fills.** `resetValue(v)` sets every entry to `v`; `identity()` and `zeros()`
  do what their names say.
* **Shape.**
  * `batch()`, `rows()` and `cols()` return the dimensions; `dim('r'|'c'|'b')`
    also works.
  * `shape()` returns a tuple.
  * `reshape(b, r, c)` keeps the data.
  * Sizes are 64-bit (`index_t`), so a matrix or vector may hold more than
    2^31 elements.
* **Copying.** Copies are deep: `Matrix C = A;` duplicates the data. Moves
  (`Matrix C = std::move(A);`) and function return values are free.

---

## 5. Batches and NumPy-style broadcasting

A `Matrix` always has three dimensions, `(batch, rows, cols)`. Element-wise
operators broadcast exactly like NumPy. In each dimension, the two sizes must
be **equal**, or one of them must be **1**; a size of 1 is stretched to match
the other.

| `A` | `B` | `A + B` |
|---|---|---|
| (5, 3, 4) | (5, 3, 4) | (5, 3, 4) |
| (5, 3, 4) | (1, 3, 4) | (5, 3, 4): `B` is shared by every batch entry |
| (1, 3, 1) | (1, 1, 4) | (1, 3, 4): outer sum |
| (5, 3, 4) | (1, 1, 1) | (5, 3, 4): scalar |
| (2, 3, 3) | (3, 3, 3) | **error**: batch sizes 2 and 3 |

```cpp
Matrix col(1, 3, 1);                 // shape (1, 3, 1)
Matrix row(1, 1, 4);                 // shape (1, 1, 4)
...
Matrix grid = col + row;             // (1, 3, 4): grid(i, j) = col(i) + row(j)

Matrix batch(5, 3, 4, cuDtype{ 1, 0 });
Matrix scaled = batch * grid;        // (5,3,4) * (1,3,4) -> (5,3,4)
Matrix shifted = scaled - cuDtype{ 1, 0 }; // scalars broadcast too

scaled += grid;                      // in place, with broadcasting
scaled *= cuDtype{ 0.5, 0 };
```

Available element-wise operations:

* `+`, `-`, `*`, `/` between two matrices, between a matrix and a `cuDtype`
  scalar, and unary `-`;
* the in-place versions `+=`, `-=`, `*=`, `/=`;
* the original methods `add(R, beta)`, `sub(R, beta)`, `mul(R, beta)` and
  `div(R, beta)`, which compute `this op (beta * R)`.

`*` is the **element-wise** product. The matrix product is `&`
([section 6](#6-linear-algebra)).

An empty (default-constructed) matrix behaves like zero in `add` and `sub`.
That makes accumulation loops easy:

```cpp
Matrix U;                 // empty
for (...) U.add(G_k, theta_k);
```

### Working with batch entries

| Method | Effect |
|---|---|
| `M.get_batch(b)` | Copy of entry `b`, as a batch-1 matrix |
| `M.set_batch(b, X)` | Overwrite entry `b` with the batch-1 matrix `X` |
| `M.stack({&A, &B, ...})` | Concatenate along the batch dimension |
| `M.repeat(X, n)` | `n` copies of the batch-1 matrix `X` |

---

## 6. Linear algebra

### Matrix products

```cpp
Matrix U(64, 32, 32);                // 64 random 32x32 matrices
U.random(-1, 1, 42);
Matrix v(32, 1);

Matrix Uv = U & v;                   // batched product; v is broadcast -> (64, 32, 1)
Matrix G  = adjoint(U) & U;          // (64, 32, 32)
```

* `A & B` is the matrix product. The batch dimension broadcasts like
  `numpy.matmul`: batch sizes must be equal, or one must be 1.
* `Matrix::gemm(alpha, A, B, beta, C)` computes `C = alpha*A*B + beta*C`
  without allocating.
* When one operand is shared (batch 1) and the other is a batch of compact
  matrices, the batch is folded into **one large GEMM**. For example,
  `H & states` with 1000 state vectors becomes a single matrix-matrix product
  instead of 1000 matrix-vector products.
* `M.matmul({&A, &B, &C, ...})` multiplies a chain in the **optimal order**,
  using the classic matrix-chain algorithm. `{&U, &U, &U, &v}` is evaluated as
  `U*(U*(U*v))`: O(N²) work instead of O(N³).

### Transposes

| Call | Result |
|---|---|
| `adjoint(A)`, or `B.transpose(A)` | Conjugate transpose `A^H` (the original `transpose` semantics) |
| `transpose(A)`, or `B.transpose_of(A, false)` | Plain transpose `A^T` |
| `B.fast_transpose(A)` | *Lazy* adjoint: `B` is a view of `A` with a flag, and no data is copied |

All of them are batched. Products (`&`, `gemm`, `matmul`) use the
`fast_transpose` flag directly through cuBLAS, so

```cpp
Matrix lazy;
lazy.fast_transpose(U);
Matrix G2 = lazy & U;    // A^H A without materializing A^H
```

costs exactly one GEMM. A view must not outlive the matrix it refers to.

### Kronecker products

```cpp
Matrix ZIZ;
ZIZ.kron({ &Z, &I2, &Z });   // any number of factors, any shapes, batched, broadcast
```

`fast_kron(mats, n)` is kept as an alias. For Pauli strings, prefer
`add_pauli` and `Matrix::pauli` ([section 8](#8-pauli-strings)): they never
build the Kronecker product.

### Linear systems and eigen-decomposition

```cpp
Matrix X;
X.solve(A, B);        // X = A^{-1} B for every batch entry (LU with partial pivoting)

Matrix w, V;
H.eigh(w, V);         // H Hermitian: H V = V diag(w), w ascending, shape (batch, n, 1)
```

* **`solve`** accepts `A` with batch 1 (one factorization reused for all
  right-hand sides) or with the same batch as `B`.
* **On GPUs:**
  * `solve` uses cuSOLVER for large systems and batched cuBLAS LU for many
    small ones (n ≤ 128).
  * `eigh` uses `heevd`, or the batched Jacobi solver `heevjBatched` for
    n ≤ 32.
* **On the CPU,** both use the routines in `cpu_linalg.hpp`.

### Reductions (one value per batch entry)

| Method | Returns |
|---|---|
| `norm1()` | Maximum absolute column sum |
| `norm_fro()` | Frobenius norm |
| `frobenius()` | Frobenius norm of the whole batch |
| `max_abs()` | Largest absolute entry |
| `trace()` | Trace |
| `sum()` | Sum of all entries |
| `Matrix::inner(X, Y)` | `Σ conj(X) .* Y` |
| `Matrix::trace_product(A, B)` | `tr(A B)` in O(N²), without forming `A B` |
| `isZero(eps)`, `isHermitian(eps)` | Booleans |

---

## 7. Matrix exponentials

There are three ways to compute exponentials. All of them are batched.

| Method | Computes | Requirements | Cost | Best for |
|---|---|---|---|---|
| `A.matrix_exp(s)` | `exp(s·A)` | `A` Hermitian | eigen-decomposition + 1 GEMM | Hermitian `A` when you also want the spectrum |
| `A.fast_matrix_exp(s)` | `exp(s·A)` | any square `A` | 6 to 8 GEMMs + 1 LU solve + log₂‖sA‖ squarings | **default choice**; fastest on GPUs |
| `Y.expm_multiply(A, s, B)` | `exp(s·A)·B` | any `A` | about 20 products `A·B` per unit of ‖sA‖ | applying `exp` to a few vectors when N is large |

```cpp
Matrix U1 = H, U2 = H;
U1.matrix_exp(cuDtype{ 0, -1 });      // exp(-iH) via eigen-decomposition
U2.fast_matrix_exp(cuDtype{ 0, -1 }); // exp(-iH) via scaling & squaring + Pade
// agree to ~1e-14

Matrix out;
out.expm_multiply(H, cuDtype{ 0, -1 }, psi);   // exp(-iH) psi, no N x N exponential formed

Matrix batchH(16, 64, 64);            // 16 different Hamiltonians
...
batchH.fast_matrix_exp(cuDtype{ 0, -1 }); // 16 exponentials in one call
```

### How `fast_matrix_exp` works

This is the scaling-and-squaring algorithm of Higham (2005), the one behind
MATLAB's `expm` and `scipy.linalg.expm`:

1. Compute `‖sA‖₁`. For a batch, the largest norm in the batch is used.
2. Pick the cheapest diagonal Padé approximant `r_m`, with `m ∈ {3, 5, 7, 9, 13}`,
   whose error bound θ_m covers that norm. If even `m = 13` is not enough, use
   it with `s = ⌈log₂(‖sA‖₁ / θ₁₃)⌉` scaling steps.
3. Evaluate `U` (odd terms) and `V` (even terms) with 6 to 8 GEMMs, then solve
   `(V − U) X = (V + U)`.
4. Square `X` `s` times.

The second argument, `fast_matrix_exp(s, max_degree)`, caps the Padé degree.
Passing 13 or more (the default) gives the full algorithm. The result is
accurate to about machine precision for any norm. The old truncated-Taylor
version lost accuracy for ‖sA‖ ≳ 1, and its in-place GEMM was undefined
behaviour in cuBLAS.

In single precision (`FLOAT_COMPLEX`) the degrees are limited to 3, 5 and 7,
with the corresponding θ values.

### `expm_multiply` and `taylor_expm_multiply`

`Y.expm_multiply(A, t, B)` computes `exp(tA)·B` with a truncated Taylor series
and time stepping: each step satisfies `|t|·‖A‖₁ ≤ 2`, and terms are added
until they fall below 1e-15 relative. Only products `A·(block of vectors)` are
needed, so it is the right tool when `N` is too large for an `N×N`
exponential, or when you only need `exp(tA)` applied to a few states.

The building block is public. Supply any linear operator:

```cpp
taylor_expm_multiply(F, t, op_norm_bound,
    [&](const Matrix& in, Matrix& out) { /* out = Op * in */ });
```

---

## 8. Pauli strings

A Pauli string is a `std::string` over `I X Y Z`; `0 1 2 3` are accepted as
aliases. **Character `k` acts on qubit `k`, and qubit `k` is bit `n-1-k` of a
basis index.** So `"XZ"` equals `kron(X, Z)`, the same ordering that
`kron({&X, &Z})` uses.

```cpp
Matrix P = Matrix::pauli("XYZIZY");    // dense 2^6 x 2^6 matrix, built directly
Matrix H(N, N);
H.add_pauli("XXII", cuDtype{0.5, 0});  // H += 0.5 * XXII, O(2^n) work, no kron
```

`add_pauli` writes the 2^n non-zeros of the Pauli matrix directly: O(2^n) work
instead of O(4^n). Use it instead of `kron` + `add` when assembling
Hamiltonians.

`PauliHamiltonian` stores `H = Σ c_k P_k` symbolically:

```cpp
PauliHamiltonian Hp(n);
Hp.add_term("ZZIIII", 1.0);
Hp.add_term("XIIIII", 0.7);
Matrix Hdense = Hp.to_matrix();        // dense, small n only
dtype bound   = Hp.norm_bound();       // sum |c_k| >= ||H||
```

---

## 9. Quantum states

```cpp
QuantumState psi(n);                         // one n-qubit pure state |0...0>
QuantumState batch(n, true, 8);              // 8 independent pure states
QuantumState rho(n, false);                  // density matrix |0...0><0...0|
```

Constructor: `QuantumState(n, isStateVector = true, batch = 1, distribute = -1)`.
The last argument controls multi-GPU splitting
([section 10](#10-simulating-many-qubits)).

### Matrix-free operations (scale to many qubits)

These operations never build a 2^n × 2^n matrix. Each one costs O(2^n) per
state.

| Method | Effect |
|---|---|
| `apply_gate(U, {t0, t1, ...}, {c0, ...})` | k-qubit gate (`U` is 2^k × 2^k, k ≤ 5) on the listed targets, with optional control qubits |
| `apply_pauli_rotation(P, θ)` | `exp(−iθP)`; θ is one angle, or a vector with one angle per batch entry |
| `evolve_hamiltonian(PauliHamiltonian H, t)` | `exp(−itH)`: exact up to 1e-15, Taylor series with fused Pauli-sum kernels |
| `expectation(P)` / `expectation(H)` | `⟨P⟩` / `⟨H⟩` (vector over the batch); more in [section 11](#11-batched-measurements) |
| `norms()` | 2-norm of each state (trace for density matrices) |
| `probabilities(b)` | `|ψ_b(x)|²` for all x (downloads 2^n values) |
| `amplitude(b, x)` | One amplitude |
| `to_host()` / `from_host(v)` | The whole batch as a flat host vector, and back |

Measurements, state comparisons and parameterized circuits have their own
sections: [11](#11-batched-measurements), [12](#12-comparing-states-and-quantum-information)
and [13](#13-parameterized-circuits).

For `apply_gate`, target `t0` is the most significant bit of the gate's own
index, so `U = kron(U_t0, U_t1, ...)`.

```cpp
const int n = 24;                       // 2^24 amplitudes = 256 MiB
QuantumState psi(n);
psi.apply_gate(H, { 0 });               // Hadamard on qubit 0
for (int q = 1; q < n; q++)
    psi.apply_gate(X, { q }, { q - 1 }); // CNOT(control q-1, target q) -> GHZ state

std::string zz(n, 'I'); zz[0] = 'Z'; zz[n - 1] = 'Z';
psi.expectation(zz)[0];                 // = 1 for the GHZ state

psi.apply_pauli_rotation(std::string(n, 'X'), 0.3);

PauliHamiltonian Hising(n);             // transverse-field Ising chain
... Hising.add_term("ZZI...", 1.0); Hising.add_term("XI...", 0.5); ...
psi.evolve_hamiltonian(Hising, 0.2);    // exp(-0.2 i H)|psi>
psi.expectation(Hising)[0];
```

**Batches of states.** Every operation acts on all states of the batch. A gate
or operator with batch 1 is applied to every state; a gate with the same batch
as the state applies entry `b` to state `b`:

```cpp
QuantumState states(10, true, 8);
Matrix Ry(8, 2, 2);                     // a different rotation for every state
...
states.apply_gate(Ry, { 3 });
auto ez = states.expectation("IIIZIIIIII");   // 8 values
```

**Density matrices.** The same calls work for density matrices:

* `apply_gate` applies `U ρ U†`;
* `apply_pauli_rotation` and `evolve_hamiltonian` apply `e^{−iθP} ρ e^{iθP}`
  and `e^{−itH} ρ e^{itH}`;
* `expectation` computes `tr(Pρ)`.

Internally a density matrix is treated as a 2n-qubit vector, so the same
matrix-free kernels are reused.

### Dense operations (the original API)

These need 2^n × 2^n matrices, so they are practical up to about 14 or 15
qubits:

| Method | Effect |
|---|---|
| `evolve({&U1, &U2, ...})` | `ψ ← … U2 U1 ψ` (or `U ρ U†`); `U1` is applied first |
| `evolve_hamiltonian(const Matrix& H, t)` | `exp(−itH)` applied via `expm_multiply`, without forming the exponential |
| `expectedValue(&O)` | `⟨O⟩` of batch entry 0 |
| `expectedValues(O)` | `⟨O⟩` for every batch entry |
| `reset()` / `reset(&M)` | Back to `|0…0⟩`, or load a state vector / density matrix from a `Matrix` |
| `input_state()` | Pointer to the underlying `Matrix` |

---

## 10. Simulating many qubits

### Memory

A pure state takes `2^n × 16` bytes in double precision (8 bytes in single
precision):

| Qubits | Amplitudes | Memory (double) |
|---|---|---|
| 20 | 1 M | 16 MiB |
| 26 | 67 M | 1 GiB |
| 28 | 268 M | 4 GiB |
| 30 | 1.07 G | 16 GiB |
| 32 | 4.3 G | 64 GiB |
| 33 | 8.6 G | 128 GiB (split over 2 × 80 GB GPUs) |

`evolve_hamiltonian` needs two extra state-sized buffers; gates and rotations
work in place.

### Splitting one state across GPUs

When the machine has two or more GPUs that support peer access (NVLink, or PCIe
P2P), a single state vector is split across 2^g GPUs (2, 4, 8 or 16). GPU `k`
holds the amplitudes whose `g` most significant bits equal `k`. Gates acting
on those "global" qubits read and write peer memory directly, and the library
synchronizes the GPUs around such operations.

This happens automatically from `QC_DISTRIBUTE_QUBITS` qubits on (default 26),
or explicitly:

```cpp
QuantumState big(32, true, 1, /*distribute=*/1);   // always split if possible
QuantumState local(32, true, 1, /*distribute=*/0); // never split
bool split = big.is_distributed();
```

A distributed state supports the whole matrix-free API: gates, controlled
gates, Pauli rotations, `evolve_hamiltonian(PauliHamiltonian)`, expectations,
norms, probabilities and amplitudes. The dense API needs an `N×N` matrix, which
would not fit anyway, so it throws for distributed states.

The batched measurements of section 11, `partial_trace`, and `Circuit::run`,
`forward` and the adjoint gradient also have code paths for distributed
states. `Circuit::parameter_shift` and the density-matrix tools that need the
whole matrix (`density_matrices`, mixed-state `fidelity` and
`trace_distance`) do not. The distributed code paths need two or more GPUs and
have not been run on such a machine yet.

### Tips for large simulations

* Write Hamiltonians as a `PauliHamiltonian`, not as a dense `Matrix`.
* Gates that act on the *low-order* qubits (large qubit indices) touch nearby
  memory and are the fastest. On a distributed state, gates on the first
  `g` qubits need peer traffic.
* Batch independent simulations (parameter sweeps, random circuits) with the
  `batch` argument. Batches are what spread over many GPUs best.
* On the CPU backend, everything above still works and uses all cores, but
  throughput is far lower than on a GPU (memory bandwidth is the limit).

---

## 11. Batched measurements

Every measurement acts on **the whole batch at once**. A call makes one pass
over the batch for all the observables (or qubits, or shots) you ask for,
accumulates the results in device memory, and synchronizes once. Results come
back as a flat `std::vector` in row-major `[batch x k]` order: the value for
batch entry `b` and item `j` is at `b * k + j`.

Two conventions hold everywhere:

* **Qubit 0 is the most significant bit** of a basis index. For 3 qubits,
  `|110⟩` (qubits 0 and 1 set) is index 6.
* When you list qubits for an outcome (`{0, 1}`), **the first qubit listed is
  the most significant bit of the outcome**. Listing `{1, 0}` swaps the bits.

The examples below are in [`examples/cpp/tutorial_qml.cu`](../examples/cpp/tutorial_qml.cu)
(`example_measurements`). They all use this batch of four 3-qubit states:

```cpp
const int n = 3, B = 4;
QuantumState psi(n, true, B);                        // four copies of |000>
const std::vector<dtype> th = { 0.0, 0.5, 1.0, 1.5 };
psi.apply_pauli_rotation("YII", th);                 // exp(-i th_b Y_0): cos th_b |000> + sin th_b |100>
psi.apply_gate(X, { 1 }, { 0 });                     // CNOT 0 -> 1:      cos th_b |000> + sin th_b |110>
```

`apply_pauli_rotation(P, thetas)` takes **one angle per batch entry**, so one
call prepares four different states. (`X` is the 2×2 Pauli-X `Matrix`.)

### 11.1 Expectation values

| Call | Result |
|---|---|
| `expectation("ZII")` | `[batch]`: ⟨P⟩ of one Pauli string |
| `expectation(H)` | `[batch]`: ⟨H⟩ of a `PauliHamiltonian` |
| `expectations({"ZII", "ZZI", "XXI"})` | `[batch x 3]`: several Pauli strings, one pass |
| `expectations(std::vector<PauliHamiltonian>{H1, H2})` | `[batch x 2]`: several Hamiltonians, one pass |
| `expectation_z()` | `[batch x n]`: ⟨Z<sub>q</sub>⟩ of every qubit |

```cpp
std::vector<dtype> E = psi.expectations(std::vector<std::string>{ "ZII", "ZZI", "XXI" });
// E[3*b + 0] = <Z_0>     = cos 2 th_b
// E[3*b + 1] = <Z_0 Z_1> = 1
// E[3*b + 2] = <X_0 X_1> = sin 2 th_b
std::vector<dtype> z = psi.expectation_z();          // z[3*b + q] = <Z_q>
```

How it works: the terms of all observables are grouped by their X/Y pattern
(the bits they flip). All terms of a group read the same pair of amplitudes
`(x, x ^ flip)`, so a Hamiltonian with many terms costs one gather per group,
not one pass per term. `expectation_z` is a separate kernel that adds ±|a<sub>x</sub>|²
to up to 8 qubits per sweep; on 1024 ten-qubit states it is 6× faster than
measuring the same ten `Z` strings with `expectations`.

For density matrices the same calls return `tr(P ρ)`.

**Tip.** Ask for everything you need in one call. Four observables in one
`expectations` call cost about one pass; four `expectation` calls cost four
passes and four synchronizations.

### 11.2 Probabilities

| Call | Result |
|---|---|
| `probabilities(b)` | all 2<sup>n</sup> probabilities of batch entry `b` (downloads 2<sup>n</sup> values) |
| `marginal_probabilities({q0, q1, ...})` | `[batch x 2^m]`: the distribution of the listed qubits, for every state |
| `amplitude(b, x)` | one amplitude |

```cpp
std::vector<dtype> pm = psi.marginal_probabilities({ 0, 1 });
// pm[4*b + 0] = P(q0 q1 = 00) = cos^2 th_b,  pm[4*b + 3] = P(11) = sin^2 th_b,  P(01) = P(10) = 0
```

`marginal_probabilities` is one histogram kernel over the whole batch. Use it
instead of `probabilities` whenever you only need a few qubits: it never
downloads the full distribution.

### 11.3 Sampling shots

```cpp
const index_t shots = 4000;
std::vector<index_t> s = psi.sample(shots, { 0 }, /*seed=*/7);   // [batch x 4000] outcomes of qubit 0
std::vector<std::map<index_t, index_t>> hist = psi.counts(1000, {}, 7);   // all qubits
// hist[2] for th = 1.0: { 0: 285, 6: 715 }   (|000> and |110>)
```

* `sample(shots, qubits = {}, seed)` returns `shots` outcomes per batch entry,
  as indices over `qubits` (all qubits if the list is empty), **sorted in
  ascending order within each batch entry**. Shuffle them if you need a random
  order (a time series of shots, for example).
* `counts(shots, qubits, seed)` returns a histogram per batch entry
  (`outcome -> count`).
* `seed`: leave it out (`QuantumState::RANDOM_SEED`) for fresh randomness
  from `std::random_device`, or pass a number to get the same shots on every
  run of the program.

How it works: sampling is two-level. A histogram kernel computes the
probability of each block of basis states for every batch entry; the shots are
drawn and sorted on the host; then one kernel finds each shot inside its
block. The state is never copied to the host. 1000 shots from each of 1024
ten-qubit states take about 38 ms on 4 CPU threads ([BENCHMARKS.md](BENCHMARKS.md)).

### 11.4 Projective measurement and feed-forward

`measure(qubits, seed)` draws **one outcome per batch entry**, collapses every
state onto its outcome and renormalizes it. It returns the outcomes
(`[batch]`). This is a mid-circuit measurement: you can keep applying gates
afterwards.

```cpp
QuantumState m(psi);                                  // keep psi
std::vector<index_t> out = m.measure({ 0 }, /*seed=*/11);
std::vector<dtype> z1 = m.expectation("IZI");         // qubit 1 is now known: z1[b] = 1 - 2 * out[b]
```

**Classical feed-forward** uses a batched gate: entry `b` of a gate with the
same batch as the state acts on state `b`. To flip qubit 1 back to `|0⟩`
only where the outcome was 1:

```cpp
Matrix fix(B, 2, 2);                                  // one 2x2 matrix per state
for (int b = 0; b < B; b++) {
    const bool flip = out[b] == 1;                    // X where the outcome was 1, I elsewhere
    fix(b, 0, 0, cuDtype{ flip ? 0. : 1., 0 });  fix(b, 0, 1, cuDtype{ flip ? 1. : 0., 0 });
    fix(b, 1, 0, cuDtype{ flip ? 1. : 0., 0 });  fix(b, 1, 1, cuDtype{ flip ? 0. : 1., 0 });
}
m.apply_gate(fix, { 1 });                             // now <Z_1> = 1 in every state
```

### 11.5 Post-selection

`project(qubits, outcomes)` projects batch entry `b` onto `outcomes[b]`,
renormalizes it, and returns the probability that the outcome had. An entry
whose outcome had probability 0 returns 0; discard it.

```cpp
QuantumState ps(psi);
std::vector<dtype> p1 = ps.project({ 0 }, std::vector<index_t>(B, 1));   // keep the branch with qubit 0 = 1
// p1[b] = sin^2 th_b  (0 for th = 0: that entry has no such branch)
```

### 11.6 The raw state

`to_host()` and `from_host()` move the whole batch to and from the host:
`[batch][N]` amplitudes for state vectors, `[batch][N*N]` column-major
(`ρ(r, c)` at `r + c*N`) for density matrices. `from_host` does not normalize,
so you can load any amplitudes (amplitude encoding, a state from another
program) and pass the result to a circuit as its initial state (section 13).

### 11.7 Cost

On 1024 ten-qubit states, 4 CPU threads, double precision (from
[BENCHMARKS.md](BENCHMARKS.md); a GPU is much faster):

| Measurement | Time | Per state |
|---|---:|---:|
| ⟨H⟩, 19 Pauli terms | 18.2 ms | 17.8 µs |
| ⟨Z<sub>q</sub>⟩ of all 10 qubits (`expectation_z`) | 3.7 ms | 3.6 µs |
| the same as 10 Pauli strings (`expectations`) | 22.3 ms | 21.7 µs |
| Marginal distribution of 3 qubits | 0.98 ms | 1.0 µs |
| 1000 shots per state (`sample`) | 38.1 ms | 37 µs |
| Projective measurement of 2 qubits (`measure`) | 2.4 ms | 2.3 µs |

---

## 12. Comparing states and quantum information

These functions compare states and compute quantum-information quantities for
every batch entry at once. Pairwise functions take another `QuantumState`
with **the same batch, or batch 1** (a batch-1 state is compared with every
entry). Entropies use base-2 logarithms (bits) unless you pass another `base`.

| Call | State vectors | Density matrices |
|---|---|---|
| `a.overlap(b)` | ⟨a<sub>i</sub>\|b<sub>i</sub>⟩ (complex) | tr(ρ<sub>i</sub>σ<sub>i</sub>); ⟨ψ\|ρ\|ψ⟩ for mixed pairs |
| `a.fidelity(b)` | \|⟨a\|b⟩\|² | Uhlmann fidelity (tr √(√ρ σ √ρ))² |
| `a.trace_distance(b)` | ½‖ρ − σ‖<sub>1</sub> (= √(1 − F) for pure states) | ½‖ρ − σ‖<sub>1</sub> |
| `QuantumState::gram_matrix(A, B)` | `[A.batch x B.batch]`: ⟨a<sub>i</sub>\|b<sub>j</sub>⟩ | tr(ρ<sub>i</sub>σ<sub>j</sub>) |
| `QuantumState::kernel_matrix(A, B)` | \|⟨a<sub>i</sub>\|b<sub>j</sub>⟩\|² | tr(ρ<sub>i</sub>σ<sub>j</sub>) |
| `partial_trace({q, ...})` | reduced state of the listed qubits: a new `QuantumState` of density matrices, same batch | same |
| `reduced_density_matrices({q, ...})` | the same on the host: `[batch][2^k x 2^k]`, column-major | same |
| `density_matrices()` | `Matrix (batch, N, N)`: \|ψ⟩⟨ψ\| | ρ |
| `purity()` | 1 | tr(ρ²) |
| `von_neumann_entropy(base = 2)` | 0 | −tr(ρ log ρ) |
| `renyi_entropy(alpha, base = 2)` | 0 | log(tr ρ<sup>α</sup>) / (1 − α); α = 1 gives von Neumann |
| `entanglement_entropy({q, ...}, alpha = 1, base = 2)` | entropy of the reduced state of the listed qubits | same |

```cpp
const std::vector<dtype> t = { 0.0, 0.4, 0.8 };
QuantumState a(2, true, 3);
a.apply_pauli_rotation("YI", t);                         // a_b = cos t_b |00> + sin t_b |10>
QuantumState zero(2);                                    // |00>, batch 1: broadcast

std::vector<cuDtype> ov = a.overlap(zero);               // cos t_b
std::vector<dtype> F = a.fidelity(zero);                 // cos^2 t_b
std::vector<dtype> D = a.trace_distance(zero);           // |sin t_b|

std::vector<cuDtype> G = QuantumState::gram_matrix(a, a);   // G[3*i + j] = cos(t_i - t_j)
std::vector<dtype>   K = QuantumState::kernel_matrix(a, a); // K[3*i + j] = cos^2(t_i - t_j)

QuantumState bell(2);                                    // (|00> + |11>) / sqrt 2
bell.apply_gate(Hd, { 0 });
bell.apply_gate(X, { 1 }, { 0 });
QuantumState rho0 = bell.partial_trace({ 0 });          // I/2
rho0.purity();                                           // 0.5
rho0.von_neumann_entropy();                              // 1 bit
rho0.renyi_entropy(2);                                   // 1 bit
bell.entanglement_entropy({ 0 });                        // 1 bit: maximally entangled
```

Notes:

* `gram_matrix` and `kernel_matrix` compute all pairs with **one matrix
  product**, so a 1000 × 1000 quantum kernel costs one GEMM of the stacked
  states. See the quantum-kernel example in section 13.
* `partial_trace(keep)` keeps up to 14 qubits; `keep[0]` is the most
  significant bit of the reduced state. It is one reduction over the batch,
  and the result is an ordinary `QuantumState`, so you can measure it or call
  `purity` and the entropies on it.
* `fidelity` and `trace_distance` of density matrices, and the entropies, use
  dense eigen-decompositions of 2<sup>n</sup> × 2<sup>n</sup> matrices. They are
  meant for small systems or for reduced states (take a `partial_trace`
  first). The state-vector versions need only overlaps and scale like the
  rest of the library.

---

## 13. Parameterized circuits

A `Circuit` (`#include "circuit.hpp"`) records a sequence of gates **once**
and runs it many times, for many samples at once, with different trainable
weights and input data. Because it knows which angles are trainable, it can
also compute gradients (section 14). The examples are in
[`examples/cpp/tutorial_qml.cu`](../examples/cpp/tutorial_qml.cu) (`example_circuits`).

### 13.1 Building a circuit

Every gate method returns the circuit, so calls chain:

```cpp
Circuit c(3);                                  // 3 qubits
c.h(0).cx(0, 1).rz(2, 0.3);                    // fixed gates; 0.3 is a fixed angle
c.ry(0, Circuit::weight(0));                   // trainable angle w[0]
c.rx(1, Circuit::weight(1, 2.0, 0.1));         // angle 2 * w[1] + 0.1
c.ry(2, Circuit::input(0));                    // data: angle x[b][0], one per sample
c.angle_encoding({ 0, 1, 2 }, 'Z', /*first_input=*/1, /*scale=*/0.5);   // RZ(0.5 x[b][1 + k]) on qubit k
c.crz(0, 2, Circuit::weight(2));               // controlled rotation
c.rzz(1, 2, Circuit::weight(3));               // exp(-i w[3]/2 Z1 Z2)
c.pauli_rotation("XYZ", Circuit::weight(4));   // exp(-i w[4]/2 X0 Y1 Z2)
c.size();                                      // 12 operations
c.num_weights();                               // 5   (w[0] .. w[4])
c.num_inputs();                                // 4   (x[b][0] .. x[b][3])
```

**Fixed gates**

| Method | Gate |
|---|---|
| `h(q)`, `x(q)`, `y(q)`, `z(q)` | Hadamard and Paulis |
| `s(q)`, `sdg(q)`, `t(q)`, `tdg(q)` | phase gates |
| `cx(c, t)`, `cy(c, t)`, `cz(c, t)` | controlled Paulis (control first) |
| `ccx(c1, c2, t)` | Toffoli |
| `swap(a, b)` | swap |
| `gate(U, targets, controls = {})` | any 2<sup>k</sup> × 2<sup>k</sup> unitary `Matrix` on 1 to 5 targets, with optional controls; `targets[0]` is the most significant bit of `U` |

**Parameterized gates.** All rotations follow the usual convention
**R<sub>P</sub>(θ) = exp(−i θ/2 P)**:

| Method | Gate |
|---|---|
| `rx(q, θ)`, `ry(q, θ)`, `rz(q, θ)` | single-qubit rotations |
| `crx(c, t, θ)`, `cry(c, t, θ)`, `crz(c, t, θ)` | controlled rotations |
| `rot(q, φ, θ, ω)` | RZ(ω) RY(θ) RZ(φ): a general single-qubit gate (three angles) |
| `rxx(a, b, θ)`, `ryy(a, b, θ)`, `rzz(a, b, θ)` | exp(−i θ/2 P⊗P) |
| `pauli_rotation("XYZ...", θ)` | exp(−i θ/2 P) for any n-character Pauli string |
| `angle_encoding(qubits, axis = 'Y', first_input = 0, scale = 1)` | a rotation about `axis` on each listed qubit, angle `scale * x[b][first_input + k]` |

> **Mind the factor 2.** `Circuit::ry(q, θ)` is exp(−i θ/2 Y), the textbook
> rotation. `QuantumState::apply_pauli_rotation(P, a)` is exp(−i a P), without
> the ½. So `ry(0, 1.2)` equals `apply_pauli_rotation("Y...", 0.6)`
> (checked in `tutorial_qml.cu`).

**Noise channels** (`depolarizing`, `bit_flip`, `amplitude_damping`, `kraus`,
...) are covered in section 15.

### 13.2 Angles: fixed, weights and inputs

Every angle is a `Circuit::Param`, and is evaluated as

    θ = scale × value + shift

| Param | `value` | Meaning |
|---|---|---|
| a number, e.g. `0.3` | 0 | a fixed angle (`shift` = 0.3) |
| `Circuit::weight(i, scale = 1, shift = 0)` | `w[i]` | a trainable weight |
| `Circuit::input(i, scale = 1, shift = 0)` | `x[b][i]` | feature `i` of sample `b` |

* Indices are positions in the vectors you pass to `run`, `forward` and the
  gradient functions. `num_weights()` is the largest weight index + 1 (and
  `num_inputs()` likewise); use `set_num_weights(k)` or `set_num_inputs(k)` to
  declare more, for example weights that a later version of the circuit uses.
* Using the same weight index in several gates **ties** those angles together.
  Gradients then add up over all the gates that use it, with the `scale`
  factor applied (chain rule).
* `scale` is handy for encoding: `Circuit::input(i, PI)` maps features in
  [0, 1] onto [0, π].

### 13.3 Weights and inputs per sample

The batch size is the batch of the initial state you pass in. For a batch of
`B` states:

| Argument | Layout |
|---|---|
| `weights` | `num_weights` values **shared by the whole batch**, or `B * num_weights` values: **one row per sample** (row-major) |
| `inputs` | `B * num_inputs` values, one row per sample (row-major) |

Shared weights are the usual case (one model, many data points). Per-sample
weights evaluate many models at once: a hyper-parameter sweep, a population
of an evolutionary optimizer, or the per-sample weights produced by a
classical network (a "hypernetwork"). Both run as one batched simulation.

### 13.4 Running

```cpp
const int B = 4;
const std::vector<dtype> w = { 0.1, 0.2, 0.3, 0.4, 0.5 };   // shared
std::vector<dtype> x(B * c.num_inputs());                    // row b = sample b
...
QuantumState psi(3, true, B);            // B copies of |000>
c.run(psi, w, x);                        // applies the circuit in place

std::vector<PauliHamiltonian> obs = { Z0, X1 };   // PauliHamiltonians on 3 qubits
std::vector<dtype> vals = c.forward(QuantumState(3, true, B), obs, w, x);   // [B x 2]
```

* `run(state, weights, inputs)` applies the circuit to `state` in place.
* `forward(init, observables, weights, inputs)` runs the circuit on a copy of
  `init` and returns `[batch x observables]` expectation values. It is
  `run` followed by one batched `expectations` call.
* The initial state can be anything: `|0…0⟩` (the constructor's default), a
  batch prepared by other gates, amplitudes loaded with `from_host`
  (amplitude encoding), or density matrices (`QuantumState(n, false, B)`),
  which you need for exact noise.

### 13.5 What happens inside

The first time a circuit runs, it is compiled into a small program:

1. Consecutive single-qubit gates on the same qubit are **fused** into one
   2×2 matrix. Fixed gates are folded in; parameterized ones become slots.
2. Each call uploads only the weights and inputs. One kernel computes the
   cos/sin of every angle for every sample; another multiplies out every
   fused 2×2 matrix for every sample.
3. The gates then run as a sequence of passes over the batch, each reading its
   per-sample matrix from device memory.

The program is cached and rebuilt only when you add gates. Practical
consequences:

* Group single-qubit gates by qubit when you can (`ry` then `rz` on the same
  qubit is one pass, not two).
* Evaluate as many samples per call as memory allows. A batch of 1024
  ten-qubit circuits costs 144 µs per circuit on 4 CPU threads, against 320 µs
  for one circuit at a time.
* Build the circuit once and reuse it. Changing weights or inputs costs
  nothing extra.

### 13.6 Composing circuits

`a.append(b)` appends the operations of `b` (same number of qubits) to `a`.
A common pattern is one circuit for the encoding and one for the ansatz:

```cpp
Circuit model(n);
model.append(encoder).append(ansatz);
```

Weight and input indices are kept as they are, so the two parts should use
different weight indices unless you want them tied.

### 13.7 Example: a quantum kernel

Encode data points as states, then compare all pairs. `kernel_matrix` gives
K[i][j] = |⟨φ(x<sub>i</sub>)|φ(x<sub>j</sub>)⟩|², which you can hand to any
kernel method (an SVM, kernel ridge regression, a Gaussian process):

```cpp
Circuit enc(2);
enc.angle_encoding({ 0, 1 }, 'Y').cz(0, 1).angle_encoding({ 0, 1 }, 'X');   // re-upload the 2 features
const std::vector<dtype> pts = { 0.1, 0.2,  0.5, -0.3,  1.0, 0.9,
                                -0.7, 0.4,  0.0, 0.0,   2.0, -1.5 };       // 6 points x 2 features
QuantumState S(2, true, 6);
enc.run(S, {}, pts);                                        // no weights, 6 input rows
std::vector<dtype> K = QuantumState::kernel_matrix(S, S);   // 6 x 6, unit diagonal, symmetric
```

For a train/test split, encode the two sets as two batches and call
`kernel_matrix(test, train)`.

---

## 14. Gradients

Training a circuit needs the derivative of a loss with respect to the weights.
QuantumCuda gives exact derivatives two ways: **adjoint differentiation**
(fast; noise-free circuits) and the **parameter-shift rule** (general; works
with noise). The examples are in [`examples/cpp/tutorial_qml.cu`](../examples/cpp/tutorial_qml.cu)
(`example_gradients`).

### 14.1 The `Gradient` result

Every gradient function returns a `Circuit::Gradient`:

| Field | Layout | Meaning |
|---|---|---|
| `values` | `[batch x nobs]` | the expectation values ⟨O<sub>k</sub>⟩<sub>b</sub> (computed on the way) |
| `d_weights` | `[batch x nweights]` | the contribution of sample `b` to the derivative with respect to each weight |
| `d_inputs` | `[batch x ninputs]` | the derivative with respect to each input feature of sample `b` |
| `sum_weights()` | `[nweights]` | `d_weights` summed over the batch: the gradient of **shared** weights |

With shared weights, use `sum_weights()`. With per-sample weights, row `b` of
`d_weights` is the gradient of sample `b`'s own weights.

### 14.2 `value_and_grad`: one observable

```cpp
Circuit c(2);
c.ry(0, Circuit::input(0)).ry(0, Circuit::weight(0)).ry(1, Circuit::weight(1)).cx(0, 1);
// <Z_1> = cos(x + w0) cos(w1)

const std::vector<dtype> w = { 0.3, -0.8 };
const std::vector<dtype> x = { 0.0, 0.5, 1.0 };              // 3 samples, 1 feature
QuantumState init(2, true, 3);
Circuit::Gradient g = c.value_and_grad(init, Z1, w, x);    // Z1: PauliHamiltonian "IZ"
// g.values[b]          = cos(x_b + w0) cos(w1)
// g.d_weights[2*b + 0] = -sin(x_b + w0) cos(w1)            d/dw0
// g.d_weights[2*b + 1] = -cos(x_b + w0) sin(w1)            d/dw1
// g.d_inputs[b]        = -sin(x_b + w0) cos(w1)            d/dx
```

### 14.3 `vjp`: the chain rule into a loss

A loss usually combines several observables and all the samples, for example

    L = Σ_b ( ⟨Z_0⟩_b + 2⟨Z_1⟩_b − y_b )²

By the chain rule, dL/dw = Σ<sub>b,k</sub> (∂L/∂⟨O<sub>k</sub>⟩<sub>b</sub>) · ∂⟨O<sub>k</sub>⟩<sub>b</sub>/∂w.
The numbers u<sub>b,k</sub> = ∂L/∂⟨O<sub>k</sub>⟩<sub>b</sub> are the
**upstream** vector. `vjp` (vector-Jacobian product) takes them and returns
dL/dw in **one** backward sweep, however many observables and samples there
are:

```cpp
std::vector<PauliHamiltonian> obs = { Z0, Z1 };
std::vector<dtype> v = c.forward(init, obs, w, x);          // [3 x 2]
std::vector<dtype> up(2 * 3);                               // [3 x 2], same layout
for (int b = 0; b < 3; b++) {
    const double r = v[2*b] + 2 * v[2*b + 1] - y[b];
    up[2*b]     = 2 * r;                                    // dL/d<Z_0>_b
    up[2*b + 1] = 4 * r;                                    // dL/d<Z_1>_b
}
Circuit::Gradient gv = c.vjp(init, obs, up, w, x);
std::vector<dtype> dL_dw = gv.sum_weights();                // shared weights
```

`value_and_grad(init, H, w, x)` is `vjp` with one observable and an upstream
of all ones.

### 14.4 `parameter_shift`

```cpp
Circuit::Gradient gp = c.parameter_shift(init, obs, up, w, x);   // same arguments, same result
```

For a rotation exp(−iθ/2 P),

    ∂⟨O⟩/∂θ = [ ⟨O⟩(θ + π/2) − ⟨O⟩(θ − π/2) ] / 2

exactly. Controlled rotations need four terms, with shifts ±π/2 and ±3π/2 and
coefficients ±(√2 ± 1)/(4√2). `parameter_shift` runs all the shifted circuits
as one large batch.

### 14.5 How the adjoint method works

For a circuit U = U<sub>G</sub> ⋯ U<sub>1</sub> and the loss weights u<sub>k</sub>:

1. **Forward:** |φ⟩ = U|ψ<sub>0</sub>⟩ for every sample, and the values ⟨O<sub>k</sub>⟩.
2. **Seed:** |λ⟩ = Σ<sub>k</sub> u<sub>k</sub> O<sub>k</sub> |φ⟩.
3. **Backward:** walk the gates from last to first. At a rotation
   exp(−iθ/2 σ), the derivative is

       ∂L/∂θ = Im ⟨λ| σ |φ⟩

   then undo the gate on both states: |φ⟩ ← U<sub>g</sub>†|φ⟩, |λ⟩ ← U<sub>g</sub>†|λ⟩.

Each derivative needs no extra circuit runs, so the cost is a fixed few passes
over the state whatever the number of parameters, and the memory is two extra
states per sample. QuantumCuda fuses the backward sweep the same way as the
forward pass: one kernel walks a whole run of single-qubit gates, adds up the
derivative of every rotation in it, and undoes the run.

### 14.6 Which method to use

| | Adjoint (`value_and_grad`, `vjp`) | Parameter shift (`parameter_shift`) |
|---|---|---|
| Exact | yes | yes |
| Cost | about 3–5 forward passes, any number of weights | 2 circuits per rotation (4 per controlled rotation) |
| State vectors | yes | yes |
| Density matrices without noise | yes | yes |
| Noise channels | no | yes (exact on density matrices; a statistical estimate on trajectories) |
| Distributed (multi-GPU) states | yes (not yet run on multi-GPU hardware) | no |
| Derivatives with respect to inputs | yes | yes |

Timings for a 10-qubit, 200-weight circuit on 4 CPU threads
([BENCHMARKS.md](BENCHMARKS.md)): one forward pass 0.32 ms, `value_and_grad`
1.48 ms, `parameter_shift` 59.5 ms. For a training step with a batch of 16 to
1024 samples, `value_and_grad` costs 2.7–3.6× the forward pass alone.

### 14.7 Checking a gradient

Whenever you write a new loss, compare its gradient with finite differences
once (as `tutorial_qml.cu` and `train_pqc.cu` do):

```cpp
// central differences: (L(w + h e_k) - L(w - h e_k)) / 2h,  h = 1e-6 in double precision
```

The adjoint method and the shift rule agree to about 1e-15 in double
precision; finite differences agree to about 1e-9. In single precision
(`FLOAT_COMPLEX`) use h ≈ 1e-2 and expect agreement to about 1e-2.

---

## 15. Noise

Real devices are noisy. A `Circuit` can include **noise channels**: maps
ρ → Σ<sub>i</sub> K<sub>i</sub> ρ K<sub>i</sub>† given by Kraus operators
K<sub>i</sub>. The examples are in [`examples/cpp/tutorial_qml.cu`](../examples/cpp/tutorial_qml.cu)
(`example_noise`).

### 15.1 Channels

| Method | Kraus operators | Effect |
|---|---|---|
| `depolarizing(q, p)` | √(1−3p/4) I, √(p/4) X, √(p/4) Y, √(p/4) Z | ρ → (1−p) ρ + p I/2 |
| `bit_flip(q, p)` | √(1−p) I, √p X | X with probability p |
| `phase_flip(q, p)` | √(1−p) I, √p Z | Z with probability p |
| `amplitude_damping(q, γ)` | [[1, 0], [0, √(1−γ)]], [[0, √γ], [0, 0]] | energy loss: \|1⟩ decays to \|0⟩ with probability γ |
| `phase_damping(q, λ)` | [[1, 0], [0, √(1−λ)]], [[0, 0], [0, √λ]] | loss of coherence without energy loss |
| `kraus(K, targets)` | your own list of 2×2 (one target) or 4×4 (two targets) matrices | any channel |

For `kraus`, the operators must satisfy Σ K<sub>i</sub>† K<sub>i</sub> = I; this
is not checked.

```cpp
const dtype a = std::sqrt(1 - p), b = std::sqrt(p);
Matrix K0(2, 2), K1(2, 2);
K0(0, 0, cuDtype{ a, 0 });  K0(1, 1, cuDtype{ a, 0 });   // sqrt(1 - p) I
K1(0, 1, cuDtype{ b, 0 });  K1(1, 0, cuDtype{ b, 0 });   // sqrt(p) X
Circuit k(1);
k.kraus({ K0, K1 }, { 0 });                               // the same channel as k.bit_flip(0, p)
```

### 15.2 Two ways to simulate noise

**Density matrices (exact).** Start from `QuantumState(n, false, B)`. Each
channel is applied exactly, as a superoperator. Memory is 4<sup>n</sup>
amplitudes per sample, so this is practical up to about 13–14 qubits.

```cpp
Circuit c(1);
c.ry(0, Circuit::weight(0)).amplitude_damping(0, 0.3);
std::vector<dtype> z = c.forward(QuantumState(1, false), { Z }, { 1.1 });
// exact: <Z> = 1 - 2 (1 - 0.3) sin^2(1.1 / 2)
```

**State vectors (quantum trajectories).** Start from ordinary state vectors.
At each channel, every batch entry draws **one** Kraus operator K<sub>i</sub>
with probability ‖K<sub>i</sub>ψ‖² and is renormalized. Each entry is one
possible history of the noisy device; the average over T entries converges to
the density-matrix result with an error of about 1/√T.

```cpp
c.set_seed(5);                                          // reproducible draws
std::vector<dtype> zt = c.forward(QuantumState(1, true, 20000), { Z }, { 1.1 });
// mean of zt = exact value +- 0.01
```

Trajectories need only 2<sup>n</sup> amplitudes per entry, so they scale to
the same sizes as noise-free simulation, and the batch spreads over GPUs. Use
`set_seed` for reproducible runs; without it, every run draws fresh
randomness.

### 15.3 Gradients of noisy circuits

The adjoint method needs a noise-free circuit. For noisy circuits use
`parameter_shift` on density matrices, which is exact:

```cpp
Circuit::Gradient g = c.parameter_shift(QuantumState(1, false), { Z }, { 1 }, { 1.1 });
// g.d_weights[0] = d<Z>/dtheta = -(1 - 0.3) sin(1.1)
```

On trajectories the shift rule gives an unbiased but noisy estimate, like any
gradient from samples. Section 18 trains the PQC classifier with
depolarizing noise this way.

---

## 16. Python and PyTorch

The `quantumcuda` package wraps the library: NumPy arrays in and out, and a
PyTorch layer. The [Python API reference](api/python.md) has a runnable
example for every function, class and method. The examples in this section are in
[`examples/python/tutorial_python.py`](../examples/python/tutorial_python.py),
which checks every result.

### 16.1 Installing

```bash
pip install quantumcuda-0.2.1+cu13-cp313-cp313-win_amd64.whl   # Windows, Nvidia GPU
pip install quantumcuda-0.2.1-cp313-cp313-win_amd64.whl        # Windows, CPU
pip install quantumcuda-0.2.1.tar.gz                           # any OS, CPU (compiles)
QC_FLOAT=1 pip install quantumcuda-0.2.1.tar.gz                # the same, single precision
python -m pytest tests                                         # in a clone of this repository
```

Section 2.2 has the details. The CUDA wheel still runs without a GPU, on
the CPU backend. `qc.backend_info()` says which backend and precision you got,
and `qc.real_dtype()` / `qc.complex_dtype()` give the matching NumPy types.

PyTorch is needed only for `quantumcuda.nn`.

### 16.2 States

The Python API follows the C++ one, with keyword arguments and NumPy arrays.
Flat `[batch x k]` vectors become 2-D arrays of shape `(batch, k)`:

```python
import numpy as np
import quantumcuda as qc

psi = qc.QuantumState(3, batch=4)                    # four copies of |000>
t = np.array([0.0, 0.5, 1.0, 1.5])
psi.apply_pauli_rotation("YII", t)                   # one angle per state
X = np.array([[0, 1], [1, 0]], dtype=complex)
psi.apply_gate(X, targets=[1], controls=[0])         # CNOT 0 -> 1

amps = psi.to_numpy()                                # (4, 8) complex
E = psi.expectations(["ZII", "ZZI", "XXI"])          # (4, 3)
z = psi.expectation_z()                              # (4, 3)
shots = psi.sample(2000, qubits=[0], seed=7)         # (4, 2000) integers, sorted per state
hist = psi.counts(1000, seed=7)                      # list of {basis index: count}

H = qc.PauliHamiltonian(3, [("ZZI", 1.0), ("XII", 0.5)])
psi.expectation(H)                                   # (4,)
```

| Python | Returns |
|---|---|
| `QuantumState(num_qubits, density_matrix=False, batch=1, distribute=-1)` | a batch of `|0…0⟩` |
| `to_numpy()` / `from_numpy(a)` | `(batch, 2^n)` amplitudes, or `(batch, 2^n, 2^n)` density matrices |
| `apply_gate(U, targets, controls=[])` | `U` is `(2^k, 2^k)`, or `(batch, 2^k, 2^k)` for one gate per state |
| `apply_pauli_rotation(P, theta)` | `theta`: a number or one angle per state |
| `expectation(O)` | `(batch,)`; `O` is a Pauli string or a `PauliHamiltonian` |
| `expectations([O1, O2, ...])` | `(batch, k)` |
| `expectation_z()` | `(batch, n)` |
| `marginal_probabilities(qubits)` | `(batch, 2^m)` |
| `sample(shots, qubits=[], seed=None)` | `(batch, shots)` |
| `counts(shots, qubits=[], seed=None)` | list of dicts |
| `measure(qubits, seed=None)` | `(batch,)`, collapses the states |
| `project(qubits, outcomes)` | `(batch,)` probabilities; `outcomes` is one value or one per state |
| `overlap(other)`, `fidelity(other)`, `trace_distance(other)` | `(batch,)` |
| `QuantumState.gram_matrix(A, B)`, `QuantumState.kernel_matrix(A, B)` | `(A.batch, B.batch)` |
| `partial_trace(keep)` | a `QuantumState` of density matrices |
| `reduced_density_matrices(keep)`, `density_matrices()` | `(batch, d, d)` |
| `purity()`, `von_neumann_entropy(base=2)`, `renyi_entropy(alpha, base=2)`, `entanglement_entropy(subsystem, alpha=1, base=2)` | `(batch,)` |

`PauliHamiltonian(num_qubits, [(pauli, coef), ...])` builds a Hamiltonian;
anywhere an observable is expected you can also pass a plain Pauli string.

### 16.3 Circuits and gradients

```python
c = qc.Circuit(2)
c.ry(0, qc.input(0)).ry(0, qc.weight(0)).ry(1, qc.weight(1)).cx(0, 1)

w = np.array([0.3, -0.8])                            # shared weights, (num_weights,)
x = np.array([[0.0], [0.5], [1.0]])                  # (batch, num_inputs)
vals = c.forward(["ZI", "IZ"], weights=w, inputs=x)  # (3, 2)

g = c.value_and_grad("IZ", weights=w, inputs=x)
g.values, g.d_weights, g.d_inputs                    # (3, 1), (3, 2), (3, 1)

up = np.array([[1.0, 2.0]] * 3)                      # dL/d<O_k>_b, (batch, observables)
gv = c.vjp(["ZI", "IZ"], up, weights=w, inputs=x)
gp = c.parameter_shift(["ZI", "IZ"], up, weights=w, inputs=x)
gv.sum_weights()                                     # (num_weights,): gradient of shared weights

state = qc.QuantumState(2, batch=3)
c.run(state, weights=w, inputs=x)                    # in place
```

* `forward`, `value_and_grad`, `vjp` and `parameter_shift` start from
  `|0…0⟩` unless you pass `init=` a `QuantumState`. The batch is then the
  number of rows of `inputs` (or of 2-D `weights`).
* `weights` is 1-D for shared weights or `(batch, num_weights)` for one row
  per sample.
* `density_matrix=True` (on `forward` and `parameter_shift`) simulates density
  matrices: exact noise channels.
* `c.num_weights` and `c.num_inputs` are properties you can also set
  (`c.num_weights = 30`), like `set_num_weights` in C++.
* The module releases Python's global interpreter lock while it computes, so
  other Python threads keep running.

Noise works as in C++:

```python
nc = qc.Circuit(1).ry(0, qc.weight(0)).amplitude_damping(0, 0.3)
nc.forward(["Z"], weights=[1.1], density_matrix=True)                   # exact
nc.set_seed(5)
nc.forward(["Z"], weights=[1.1], init=qc.QuantumState(1, batch=20000))  # 20000 trajectories
nc.parameter_shift(["Z"], [[1.0]], weights=[1.1], density_matrix=True)  # gradient through the channel
```

### 16.4 The PyTorch layer

`quantumcuda.nn.QuantumLayer` turns a circuit into a `torch.nn.Module`:

```python
import torch
from quantumcuda.nn import QuantumLayer

torch.set_default_dtype(torch.float64)       # the simulator computes in double precision

circ = qc.Circuit(3).angle_encoding([0, 1, 2])
for q in range(3):
    circ.ry(q, qc.weight(q))
circ.cx(0, 1).cx(1, 2)

layer = QuantumLayer(circ, ["ZII", "IZI", "IIZ"])          # 3 outputs
model = torch.nn.Sequential(layer, torch.nn.Linear(3, 1))  # mix freely with classical layers
x = torch.rand(8, 3, requires_grad=True)
model(x).sum().backward()                                  # gradients for the weights AND x
```

* **Input:** a tensor `(batch, circuit.num_inputs)`. Column `i` feeds
  `qc.input(i)`.
* **Output:** `(batch, len(observables))` expectation values.
* **Weights:** `layer.weight`, a `torch.nn.Parameter` of length
  `circuit.num_weights`, shared by the batch. It starts uniform in [0, 2π);
  pass `init=` (a tensor or an array) to choose. A floating-point tensor keeps
  its dtype.
* **Backward:** `diff_method="best"` (the default) uses one adjoint `vjp`
  for noise-free state vectors and the parameter-shift rule otherwise. You can
  force `"adjoint"` or `"parameter_shift"`.
* **Noise:** `QuantumLayer(circ, obs, density_matrix=True)` simulates density
  matrices and differentiates with the shift rule.
* **Devices:** the simulator keeps its own (GPU or CPU) memory. Tensors on a
  CUDA device are copied to the host and back, so the layer works inside a
  GPU model, at the cost of one small copy of the inputs and outputs.

For per-sample weights (for example weights produced by another network),
call the autograd function directly:
`QuantumFunction.apply(inputs, weights, circuit, observables, "adjoint", False)`
with `weights` of shape `(batch, num_weights)`.

---

## 17. Full example: training a PQC classifier in C++

This section walks through [`examples/cpp/train_pqc.cu`](../examples/cpp/train_pqc.cu), a complete,
self-checking program that trains a parameterized quantum circuit (PQC) to
classify points. It uses everything above: batched circuits, input encoding,
the adjoint `vjp`, a gradient check, and batched evaluation.

```bash
g++ -std=c++17 -O2 -x c++ train_pqc.cu -pthread -o train_pqc     # or the CMake target train_pqc
./train_pqc                     # options: --qubits 4 --layers 3 --epochs 40 --batch 32 --lr 0.05 --seed 0
```

### 17.1 The task

The **two moons** data set: two interleaved half circles in the plane, one
per class, with Gaussian noise. No straight line separates them, so the model
has to learn a curved boundary. There are 300 training and 200 test points.

### 17.2 The model

```
x = (x0, x1)  ──►  4-qubit circuit  ──►  z = <Z_0>  ──►  logit = a z + b  ──►  p = sigmoid(logit)
                    3 layers, 24 weights                   2 classical weights
```

Each layer of the circuit:

1. **Encode** the point: RY(1.5 x<sub>q mod 2</sub>) on qubit q, so qubits 0
   and 2 see x<sub>0</sub>, qubits 1 and 3 see x<sub>1</sub>.
2. **Trainable rotations:** RY(w) then RZ(w′) on every qubit (8 weights per
   layer).
3. **Entangle:** CZ on the ring 0–1, 1–2, 2–3, 3–0.

Repeating the encoding before every layer is called **data re-uploading**.
Each repetition lets the circuit build higher frequencies of the inputs, which
a single encoding cannot. The classical scale `a` matters too: ⟨Z<sub>0</sub>⟩
lies in [−1, 1], and `a` lets the logits grow beyond that so the model can
become confident.

```cpp
Circuit make_circuit(const Options& o) {
	Circuit c(o.qubits);
	int k = 0;
	for (int l = 0; l < o.layers; l++) {
		for (int q = 0; q < o.qubits; q++) c.ry(q, Circuit::input(q % 2, 1.5));   // re-upload x
		for (int q = 0; q < o.qubits; q++) {
			c.ry(q, Circuit::weight(k++));                                       // trainable
			c.rz(q, Circuit::weight(k++));
		}
		for (int q = 0; q < o.qubits; q++) c.cz(q, (q + 1) % o.qubits);          // entangle
	}
	return c;
}
```

The inputs are rescaled to roughly [−1, 1] when the data are made, so the
encoding angles 1.5 x stay within about ±1.5 rad: wide enough to separate
points, small enough that the encoding does not wrap around. The weights
start small (normal, σ = 0.1), so the circuit starts close to the identity;
large random initial weights make gradients vanish as circuits grow ("barren
plateaus").

### 17.3 The loss and its gradient

For a mini-batch of B points with labels y<sub>b</sub> ∈ {0, 1}, the loss is
the mean binary cross-entropy:

    z_b = <Z_0>_b,    p_b = σ(a z_b + b),    L = −(1/B) Σ_b [ y_b log p_b + (1 − y_b) log(1 − p_b) ]

Its derivatives follow from ∂L/∂logit<sub>b</sub> = (p<sub>b</sub> − y<sub>b</sub>)/B:

    ∂L/∂a   = Σ_b (p_b − y_b)/B · z_b
    ∂L/∂b   = Σ_b (p_b − y_b)/B
    ∂L/∂z_b = (p_b − y_b)/B · a            ← the upstream vector for vjp
    ∂L/∂w   = Σ_b ∂L/∂z_b · ∂z_b/∂w      = vjp(upstream).sum_weights()

In code, the whole mini-batch is **one** batched state:

```cpp
LossGrad loss_and_grad(const Model& m, const Dataset& d, const std::vector<int>& idx) {
	const int B = (int)idx.size();
	const std::vector<dtype> x = gather(d, idx);                 // [B x 2] inputs
	QuantumState init(m.circuit.num_qubits(), true, B);          // |0000> for every sample

	const std::vector<dtype> z = m.circuit.forward(init, { m.Z0 }, m.w, x);   // [B x 1]
	LossGrad out;
	out.grad.assign((size_t)m.num_params(), 0.0);
	std::vector<dtype> upstream((size_t)B);
	double da = 0, db = 0;
	for (int s = 0; s < B; s++) {
		const double p = sigmoid(m.a * z[s] + m.b);
		const int y = d.y[idx[s]];
		out.loss -= (y ? std::log(p + 1e-12) : std::log(1 - p + 1e-12)) / B;
		const double dlogit = (p - y) / B;   // d BCE / d logit
		upstream[s] = dlogit * m.a;          // d L / d z_s
		da += dlogit * z[s];
		db += dlogit;
	}
	// one adjoint sweep: sum_s upstream_s * d z_s / d w for all 24 weights
	const Circuit::Gradient g = m.circuit.vjp(init, { m.Z0 }, upstream, m.w, x);
	const std::vector<dtype> gw = g.sum_weights();               // weights are shared by the batch
	std::copy(gw.begin(), gw.end(), out.grad.begin());
	out.grad[m.w.size()] = da;
	out.grad[m.w.size() + 1] = db;
	return out;
}
```

Note the pattern: `forward` gives the values the classical part needs, the
classical part turns them into the upstream vector, and `vjp` pushes it back
through the circuit. Any differentiable classical head (a softmax over
several observables, a mean-squared error, another network) fits the same
pattern.

### 17.4 Checking the gradient

Before training, the program compares the analytic gradient on 16 samples
with two independent methods: the parameter-shift rule (through the same
chain rule) and central finite differences of the loss itself:

```cpp
const std::vector<dtype> ps = m.circuit.parameter_shift(init, { m.Z0 }, up, m.w, x).sum_weights();
...
const double fd = (loss_and_grad(p, d, idx).loss - loss_and_grad(q, d, idx).loss) / (2 * h);
```

```
gradient check on 16 samples: adjoint vs parameter shift 1.4e-16, vs finite differences 1.3e-11
```

Do this for every new loss. It catches sign errors, a forgotten 1/B, or a
missing `sum_weights()`.

### 17.5 Training

Adam, shuffled mini-batches of 32, learning rate 0.05:

```cpp
Adam opt(m.num_params(), o.lr);
for (int epoch = 1; epoch <= o.epochs; epoch++) {
	std::shuffle(order.begin(), order.end(), rng);
	for (int s = 0; s < train.size(); s += o.batch) {
		std::vector<int> idx(order.begin() + s, order.begin() + std::min(train.size(), s + o.batch));
		const LossGrad lg = loss_and_grad(m, train, idx);
		apply_update(m, opt.step(lg.grad));
	}
	...   // every 5 epochs: accuracy on the training and test sets, each one batched call
}
```

`Adam` is 20 lines in the file: the standard update with β<sub>1</sub> = 0.9,
β<sub>2</sub> = 0.999 and bias correction. Accuracy is evaluated with one
`forward` call over the whole set (300 or 200 states in one batch).

### 17.6 Results

On 4 CPU threads (no GPU), the whole run takes about 0.1 s:

```
model: 4 qubits, 3 layers, 24 circuit weights + 2 classical, 48 operations
data: 300 training and 200 test points (two moons, noise 0.1)
gradient check on 16 samples: adjoint vs parameter shift 1.4e-16, vs finite differences 1.3e-11

 epoch       loss  train acc   test acc
     1     0.7604      0.663      0.685
     5     0.4151      0.927      0.940
    10     0.2199      0.977      0.985
    15     0.1553      0.977      0.970
    20     0.1372      0.963      0.945
    25     0.0685      0.993      0.945
    30     0.0243      0.993      0.995
    35     0.0190      0.997      0.995
    40     0.0174      0.997      1.000

trained in 0.10 s (40 epochs); test accuracy 100.0%; head a = 8.781, b = 0.232
```

With seeds 1 to 3 the test accuracy is 99.5%, 98.5% and 99.5%. The program
then draws the learned decision regions as text (evaluated as one batch of
1152 grid points), with the training points on top; the boundary follows the
two arcs. It exits with code 0 if the gradient check passes and the test
accuracy reaches 85%, so you can use it as a test.

### 17.7 Things to try

* **Bigger models:** `--qubits 6 --layers 5`. Every extra qubit doubles the
  state; on a GPU, raise `--batch` so each call keeps the device busy.
* **Other encodings:** RX or RZ encodings, `Circuit::input(i, scale)` with
  another scale, or encode each feature on its own qubit with
  `angle_encoding`.
* **Several classes:** measure one observable per class
  (`{Z0, Z1, Z2}`), apply a softmax, and pass the softmax's derivative as a
  `[B x classes]` upstream to `vjp`.
* **Regression:** replace the cross-entropy with a mean-squared error; the
  upstream becomes 2(a z<sub>b</sub> + b − y<sub>b</sub>) a / B.
* **Noise:** add `c.depolarizing(q, p)` after each layer, start from
  `QuantumState(n, false, B)`, and use `parameter_shift` instead of `vjp`
  (section 15). Section 18 shows the result.
* **Input gradients:** `g.d_inputs` holds ∂L/∂x for every sample: useful when
  a classical network computes the inputs, or to see which inputs the model is
  sensitive to.

---

## 18. The same model in PyTorch

[`examples/python/train_pqc.py`](../examples/python/train_pqc.py) builds the same
model as a `torch.nn.Module` and lets PyTorch's autograd, loss and optimizer
do the bookkeeping that section 17 does by hand.

```bash
python examples/python/train_pqc.py                  # after pip install quantumcuda (and torch)
python examples/python/train_pqc.py --noise 0.02     # with depolarizing noise
```

### 18.1 The model

```python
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
```

`make_circuit` builds the same circuit as in C++ (with `qc.input(q % 2, 1.5)`,
`qc.weight(k)` and `cz`). The `Linear(1, 1)` layer is the head `a z + b`.

### 18.2 Training

The loop is ordinary PyTorch:

```python
loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train),
                                     batch_size=32, shuffle=True)
loss_fn = torch.nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.05)

for epoch in range(1, 41):
    for xb, yb in loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()          # the quantum layer runs one adjoint sweep here
        opt.step()
```

During `loss.backward()`, PyTorch computes ∂L/∂⟨Z<sub>0</sub>⟩<sub>b</sub>
(the upstream of section 17.3) and hands it to the quantum layer, which calls
`Circuit.vjp` once for the whole mini-batch and returns the gradients of its
24 weights and of the inputs.

The script also checks the layer's gradient before training (adjoint against
the parameter-shift rule, or the shift rule against finite differences when
noise is on), and shows that the trained model saves and loads as an
ordinary `state_dict`.

### 18.3 Results

```
CPU backend, 4 thread(s), double precision
Classifier(
  (quantum): QuantumLayer(qubits=4, weights=24, inputs=2, outputs=1, diff_method=adjoint)
  (head): Linear(in_features=1, out_features=1, bias=True)
)
26 trainable parameters, 300 training and 200 test points
gradient check on 16 samples: adjoint vs parameter shift, max difference 1.1e-16

 epoch       loss  train acc   test acc
     1     0.6716      0.757      0.685
     5     0.4746      0.853      0.820
    10     0.0835      0.987      0.980
    ...
    40     0.0270      0.993      0.995

trained in 0.34 s; test accuracy 99.5%
```

**With noise** (`--noise 0.02`: a depolarizing channel of strength 0.02 on
every qubit after every layer), the layer simulates 16 × 16 density matrices
and differentiates with the shift rule (48 shifted circuits per step, run as
one batch). It still reaches 99.5% test accuracy, with a slightly higher
final loss (0.0295 against 0.0270), and takes about 14 s instead of 0.3 s on
4 CPU threads:

```
gradient check on 16 samples: parameter_shift vs finite differences, max difference 1.1e-11
...
    40     0.0295      0.993      0.995
trained in 13.98 s; test accuracy 99.5%
```

That is the price of exact noise: a density matrix has 4<sup>n</sup> entries
instead of 2<sup>n</sup>, and the shift rule needs two circuits per weight.
For larger noisy models, use trajectories (keep `density_matrix=False`
and repeat each point several times in the batch, so the noise averages out)
or a GPU.

---

## 19. API reference (cheat sheet)

### `Matrix`

```cpp
// construction / shape
Matrix(); Matrix(rows, cols, init = ZERO); Matrix(batch, rows, cols, init = ZERO);
batch(); rows(); cols(); dim('b'|'r'|'c'); shape(); numel(); empty();
resize(b, ldr, ldc, r = -1, c = -1); reshape(b, r, c);

// data
operator()(i, j, v); operator()(b, i, j, v); at(i, j); at(b, i, j);
to_host(); from_host(vec); resetValue(v); zeros(); identity(); random(lo, hi, seed);
get_batch(b); set_batch(b, X); stack({...}); repeat(X, n);

// element-wise (NumPy broadcasting)
+ - * /  (Matrix or cuDtype operands), unary -, += -= *= /=
add(R, beta); sub(R, beta); mul(R, beta); div(R, beta); scale(alpha);
Matrix::lincomb(out, {{c1, &X1}, ...}, cI);   // sum c_k X_k + cI * I

// products and structure
A & B; Matrix::gemm(alpha, A, B, beta, C); matmul({...});
kron({...}); fast_kron({...}, n);
adjoint(A); transpose(A); B.transpose(A); B.transpose_of(A, conj); B.fast_transpose(A);
X.solve(A, B); H.eigh(w, V);
add_pauli(P, coef); Matrix::pauli(P);

// functions of matrices
matrix_exp(s); fast_matrix_exp(s, max_degree = 13); Y.expm_multiply(A, t, B);
taylor_expm_multiply(F, t, norm_bound, apply);

// reductions
norm1(); norm_fro(); frobenius(); max_abs(); trace(); sum();
Matrix::inner(X, Y); Matrix::trace_product(A, B); isZero(eps); isHermitian(eps);
```

### `QuantumState`

```cpp
// construction / shape
QuantumState(n, isStateVector = true, batch = 1, distribute = -1);   // all entries |0...0>
QuantumState(const QuantumState&);                                     // deep copy
num_qubits(); dim(); batch(); is_state_vector(); is_distributed();

// evolution (matrix-free, batched)
apply_gate(U, targets, controls = {});          // U: (1 or batch, 2^k, 2^k)
apply_pauli_rotation(P, theta);                 // exp(-i theta P)
apply_pauli_rotation(P, {theta_0, ..., theta_{B-1}});   // one angle per batch entry
evolve_hamiltonian(const PauliHamiltonian&, t); evolve_hamiltonian(const Matrix&, t);

// batched measurements (qs_measure.hpp); results are row-major [batch x k]
expectation(P); expectation(H);                 // [batch]
expectations({P1, P2, ...}); expectations({H1, H2, ...});   // [batch x k], one pass
expectation_z();                                // [batch x n], <Z_q> for every qubit
marginal_probabilities(qubits);                 // [batch x 2^m], qubits[0] = MSB
sample(shots, qubits = {}, seed);               // [batch x shots] sorted outcomes
counts(shots, qubits = {}, seed);               // [batch] std::map<outcome, count>
measure(qubits, seed);                          // [batch] outcomes; collapses the state
project(qubits, outcomes);                      // [batch] probabilities; post-selects
norms(); probabilities(b); amplitude(b, x);

// comparing states and quantum information (qs_tools.hpp)
overlap(other); fidelity(other); trace_distance(other);          // [batch]
QuantumState::gram_matrix(A, B); QuantumState::kernel_matrix(A, B);   // [A.batch x B.batch]
partial_trace(keep); reduced_density_matrices(keep); density_matrices();
purity(); von_neumann_entropy(base = 2); renyi_entropy(alpha, base = 2);
entanglement_entropy(subsystem, alpha = 1, base = 2);
to_host(); from_host(h);                        // raw amplitudes / density matrices

// dense operators (2^n x 2^n Matrix objects)
evolve({&U, ...}); expectedValue(&O); expectedValues(O); reset(); reset(&M); input_state();
```

### `Circuit` (circuit.hpp)

```cpp
Circuit c(n);                                    // n qubits
Circuit::weight(i, scale = 1, shift = 0);        // angle = scale * w[i] + shift
Circuit::input(i, scale = 1, shift = 0);         // angle = scale * x[b][i] + shift
// a plain number is a fixed angle; every builder returns Circuit& (chainable)

// gates
h x y z s sdg t tdg (q); cx cy cz (c, t); ccx(c1, c2, t); swap(a, b);
gate(U, targets, controls = {});
rx ry rz (q, theta); crx cry crz (c, t, theta); rot(q, phi, theta, omega);
rxx ryy rzz (a, b, theta); pauli_rotation("XZY..", theta);   // R_P(theta) = exp(-i theta/2 P)
angle_encoding(qubits, axis = 'Y', first_input = 0, scale = 1);

// noise: exact on density matrices, trajectories on state vectors
depolarizing(q, p); bit_flip(q, p); phase_flip(q, p);
amplitude_damping(q, gamma); phase_damping(q, lambda); kraus({K0, K1, ...}, targets);
set_seed(seed); has_noise();

// structure
append(other); size(); num_qubits(); num_weights(); num_inputs();
set_num_weights(w); set_num_inputs(f);

// execution; weights: num_weights values (shared) or batch * num_weights
run(state, weights = {}, inputs = {});                        // in place
forward(init, observables, weights = {}, inputs = {});        // [batch x k], init unchanged

// gradients -> Circuit::Gradient {batch, nobs, nweights, ninputs,
//                                  values, d_weights, d_inputs, sum_weights()}
value_and_grad(init, H, weights = {}, inputs = {});           // adjoint
vjp(init, observables, upstream, weights = {}, inputs = {});  // adjoint, [batch x k] upstream
parameter_shift(init, observables, upstream, weights = {}, inputs = {});  // works with noise
```

### Free functions

```cpp
amplitude_encode(data, batch, n = -1);   // [batch x len] features -> normalized states
```

### Python (`import quantumcuda as qc`, `quantumcuda.nn`)

```python
qc.backend_info()
H = qc.PauliHamiltonian(n, terms=[("ZZI", 1.0)]); H.add_term("XII", 0.5); H.terms; H.to_matrix()
s = qc.QuantumState(num_qubits, density_matrix=False, batch=1, distribute=-1)
s.num_qubits; s.dim; s.batch; s.is_state_vector; s.is_density_matrix; s.copy(); s.reset()
s.to_numpy(); s.from_numpy(a)             # (batch, 2^n) or (batch, 2^n, 2^n)
s.apply_gate(U, targets, controls=[]); s.apply_pauli_rotation(P, theta); s.evolve_hamiltonian(H, t)
s.expectation(obs); s.expectations([obs, ...]); s.expectation_z(); s.marginal_probabilities(q)
s.sample(shots, qubits=[], seed=None); s.counts(...); s.measure(qubits, seed=None); s.project(q, outcomes)
s.overlap(o); s.fidelity(o); s.trace_distance(o); qc.QuantumState.kernel_matrix(A, B)
s.partial_trace(keep); s.purity(); s.von_neumann_entropy(); s.entanglement_entropy(sub)

c = qc.Circuit(n); qc.weight(i, scale=1, shift=0); qc.input(i, scale=1, shift=0)
c.ry(0, qc.input(0)).rz(0, qc.weight(0)).cx(0, 1).depolarizing(1, 0.01)   # same builders as C++
c.forward(observables, weights=None, inputs=None, init=None, density_matrix=False)  # (batch, k)
c.value_and_grad(H, weights, inputs, init=None)
c.vjp(observables, upstream, weights, inputs, init=None)
c.parameter_shift(observables, upstream, weights, inputs, init=None, density_matrix=False)
# Gradient: .values (batch, k), .d_weights (batch, w), .d_inputs (batch, f), .sum_weights()

from quantumcuda.nn import QuantumLayer
layer = QuantumLayer(circuit, observables, diff_method="best", density_matrix=False, init=None)
y = layer(x)            # x: (batch, num_inputs) tensor -> (batch, len(observables))
```

### `PauliHamiltonian`

```cpp
PauliHamiltonian(n); add_term(P, coef); size(); num_qubits(); norm_bound(); to_matrix();
```

---

## 20. Testing, precision and troubleshooting

* **Tests.** `tests` (in the SDK's `bin/`) runs 128 checks, each against an independent
  reference (a dense matrix, a host-side NumPy-style computation, an
  eigensolver, finite differences or a closed form). They are grouped as:

  * **Matrices** (`test_broadcasting`, `test_products`, `test_solve_eig`,
    `test_expm`): broadcasting rules and errors, batched and folded GEMM,
    chain ordering, lazy adjoints, Kronecker products, solve and eigh
    residuals, Padé vs eigen exponentials, `exp(A)·exp(−A) = I` for non-normal
    `A`, unitarity after squaring, `expm_multiply` vs dense `expm`.
  * **States** (`test_quantum`, `test_large`): gates vs Kronecker-product
    operators, controlled gates, 3- to 5-qubit gates with controls and batched
    matrices, Pauli rotations and Pauli-Hamiltonian evolution vs dense `expm`,
    density-matrix vs state-vector evolution, a 20-qubit circuit with an
    analytic answer.
  * **Measurements** (`test_measurements`): `expectations` of Pauli sums vs
    dense operators (state vectors and density matrices), `expectation_z` and
    `marginal_probabilities` vs host probabilities, `sample` frequencies within
    5 standard deviations and reproducible with a seed, `counts` on a sparse
    state, `measure` collapsing a GHZ state, `project` vs a host projection.
  * **Circuits and gradients** (`test_circuit`): `run` with shared and
    per-sample weights vs a host reference, `forward`, a density matrix
    through all six noise channels (trace preserved), adjoint gradients with
    respect to weights and inputs vs finite differences (state vectors and
    density matrices), `vjp().values == forward()`, `value_and_grad` rows,
    `sum_weights`, `parameter_shift == adjoint` including controlled
    rotations, `parameter_shift` through noise vs finite differences, `copy` +
    `append`, `amplitude_encode`.
  * **Quantum information** (`test_state_tools`): `to_host`/`from_host`,
    overlap, fidelity (pure, mixed, Uhlmann), trace distance, Gram and kernel
    matrices, partial traces, purity, von Neumann, Rényi and entanglement
    entropies, all vs host computations or closed forms.
  * **Noise trajectories** (`test_trajectories`): every trajectory stays
    normalized, the trajectory average matches the exact density matrix within
    its standard error, `set_seed` reproduces trajectories, deterministic
    channels, and the adjoint method refuses noisy circuits.

  Four more programs check themselves and exit with a non-zero status on
  failure, so they can be used as tests too:

  * `tutorial_qml` runs the C++ code of sections 11 to 15 and checks every
    printed number against a reference;
  * `train_pqc` checks the adjoint gradient against the parameter shift and
    finite differences, then trains the classifier of section 17 and requires
    at least 85 % test accuracy;
  * `tests/test_quantumcuda.py` (13 pytest tests) checks the Python
    bindings against NumPy, the PyTorch layer with `torch.autograd.gradcheck`,
    and runs `examples/python/train_pqc.py`;
  * `examples/python/tutorial_python.py` runs the Python snippets of section 16;
  * `tests/run_doc_examples.py` runs every example of the Python and C++ API
    references.

  For performance, `bench_pqc` times a 10-qubit parameterized circuit (single
  circuits, batches, adjoint and parameter-shift gradients, density matrices)
  and checks it against NumPy; see [BENCHMARKS.md](BENCHMARKS.md). In short:
  fuse single-qubit rotations into one 2×2 gate, and evaluate many parameter
  sets as one batched `QuantumState`.

  Run them after changing the code, and on every new machine:

  ```bash
  # in the SDK's bin/ folder
  ./tests                    # GPU (if available)
  QC_BACKEND=cpu ./tests     # CPU path of the same binary
  ./tutorial_qml && ./train_pqc

  # in a clone of this repository, with quantumcuda installed
  python -m pytest tests
  python examples/python/tutorial_python.py
  python tests/run_doc_examples.py --cpp --sdk <unzipped SDK>
  ```

  For release 0.2.1 these checks pass on an NVIDIA A100 and an RTX 4090
  (each alone and both together), and on the CPU backend, in double and
  single precision. The distributed single-state paths of section 10 were
  tested with both GPUs; the [paper](../paper/QuantumCuda_Paper.pdf) reports
  the full validation.

* **Precision.** Double precision is the default. In double precision,
  exponentials are accurate to about 1e-14 relative, and Taylor-based
  evolution stops at 1e-15 relative.
* **Errors.** The library throws `std::runtime_error` with a message and the
  source location: shape mismatches, singular systems, wrong Pauli string
  lengths, CUDA, cuBLAS and cuSOLVER errors.
* **"incompatible batch layout".** Two operands have different batch sizes,
  neither of which is 1.
* **"dimension exceeds the cuBLAS limit".** Each matrix dimension passed to
  cuBLAS must be below 2^31. Matrix-free state operations have no such limit.
* **Choosing GPUs.** `QC_DEVICES=1` reproduces the old behaviour of using only
  GPU 1 (the old `DEVICE_ID 1`).

---

## 21. Migrating code written for the old version

Code written against the previous `Matrix` / `QuantumState` API keeps working,
with these differences:

| Old | New |
|---|---|
| Only `DEVICE_ID` (GPU 1) was used | All GPUs; restrict with `QC_DEVICES` |
| `at(i, j)` returned `cuDtype&` | Returns `cuDtype` by value (reading `.x` / `.y` is unchanged) |
| `fast_matrix_exp(theta, terms)`: Taylor with `terms` terms | Padé scaling & squaring; the 2nd argument is the maximum Padé degree |
| `fast_kron` limited to 15 equal factors | Alias of `kron`: any number of factors, any shapes |
| Batched matmul / transpose / element-wise ops threw | Supported, with broadcasting |
| `identity()` was a stub | Implemented |
| `solve` was unfinished | Implemented, batched |
| `gemm`, `geam`, ... macros | Renamed `QC_GEMM`, ...; the short names clashed with `Matrix::gemm` |
| `PI` = 3.141592653 | `PI` = 3.14159265358979323846 |

Bugs fixed along the way:

* in-place cuBLAS GEMMs, which aliased input and output (undefined
  behaviour), in `matmul`, `matrix_exp` and `fast_matrix_exp`;
* `sub`, `mul` and `div` freeing their own input before reading it;
* the imaginary part of the device subtraction `cuSub`;
* a host pointer passed to a kernel in element-wise multiply and divide;
* an infinite loop in density-matrix `evolve`;
* an `int` accumulator in `Random::softmax`;
* 32-bit index overflow for matrices with 2^31 or more elements.
<!-- {% endraw %} -->
