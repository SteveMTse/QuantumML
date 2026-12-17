<!-- {% raw %} -->
# Installing QuantumCuda 0.2.1

Every package is attached to the
[v0.2.1 release](https://github.com/SteveMTse/QuantumML/releases/tag/v0.2.1).
The full guide, with requirements, every package, CMake projects and
troubleshooting, is **section 2 of the [tutorial](TUTORIAL.md#2-installation)**.

| You have | Download | Install |
|---|---|---|
| Windows, Python 3.9 / 3.12 / 3.13, Nvidia GPU | `quantumcuda-0.2.1+cu13-cpXY-cpXY-win_amd64.whl` | `pip install <file>` |
| Windows, Python 3.9 / 3.12 / 3.13, no Nvidia GPU | `quantumcuda-0.2.1-cpXY-cpXY-win_amd64.whl` | `pip install <file>` |
| Linux / macOS / another Python, any CPU | `quantumcuda-0.2.1.tar.gz` | `pip install <file>` (needs a C++17 compiler) |
| C++ on any OS | `QuantumCuda-0.2.1-win64-cuda13.zip` (or `-float`) | unzip; use `include/quantumcuda` |

`cpXY` is your Python version: `cp313` for 3.13, and so on.

## Python

```bash
python -m venv qc-env && source qc-env/bin/activate     # Windows: qc-env\Scripts\activate

# Windows + Nvidia GPU (Turing or newer, driver with CUDA 13 support). pip also
# installs NVIDIA's cuBLAS / cuSOLVER packages, so no CUDA Toolkit is needed.
pip install https://github.com/SteveMTse/QuantumML/releases/download/v0.2.1/quantumcuda-0.2.1+cu13-cp313-cp313-win_amd64.whl

# Windows, CPU backend
pip install https://github.com/SteveMTse/QuantumML/releases/download/v0.2.1/quantumcuda-0.2.1-cp313-cp313-win_amd64.whl

# Linux / macOS / any Python 3.8+: compiles the CPU backend (about a minute)
pip install https://github.com/SteveMTse/QuantumML/releases/download/v0.2.1/quantumcuda-0.2.1.tar.gz

pip install torch          # optional: the PyTorch layer quantumcuda.nn.QuantumLayer
python -c "import quantumcuda as qc; print(qc.__version__, qc.backend_info())"
```

The last line prints, for example, `0.2.1 CUDA backend, 2 GPU(s), double precision`.

## C++ (header-only)

Unzip `QuantumCuda-0.2.1-win64-cuda13.zip`. It holds the headers, the CMake
package, the docs and prebuilt Windows programs. Then, in your project:

```cmake
project(my_sim LANGUAGES CXX CUDA)
find_package(QuantumCuda 0.2 REQUIRED)        # -DCMAKE_PREFIX_PATH=<unzipped folder>
add_executable(my_sim main.cu)
quantumcuda_setup(my_sim)                      # BACKEND CPU|CUDA|HIP|METAL, FLOAT
```

Or compile it directly:

```bash
nvcc -std=c++17 -O3 -arch=native -I <SDK>/include/quantumcuda main.cu -lcublas -lcusolver -o main   # Nvidia
g++  -std=c++17 -O3 -pthread    -I <SDK>/include/quantumcuda -x c++ main.cu -o main                # CPU only
```

On Windows, check the installation with `bin\tests.exe`, which should report
`128 passed, 0 failed`. The prebuilt programs need the cuBLAS / cuSOLVER DLLs on
`PATH`: install the CUDA Toolkit 13, or run `pip install nvidia-cublas nvidia-cusolver`
(tutorial 2.3). AMD (ROCm) and Apple (Metal) builds are covered in tutorial 2.5.
<!-- {% endraw %} -->
