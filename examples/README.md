# Examples

Each program checks its own results and exits with a non-zero status if a check fails.

## Python (`pip install quantumcuda`; add `torch` for the PyTorch examples)

| File | What it shows |
|---|---|
| [`python/tutorial_python.py`](python/tutorial_python.py) | The snippets of [tutorial section 16](../docs/TUTORIAL.md#16-python-and-pytorch): states, measurements, circuits, gradients, noise, and the PyTorch layer |
| [`python/train_pqc.py`](python/train_pqc.py) | Trains a PQC classifier on two moons with `quantumcuda.nn.QuantumLayer` and Adam ([section 18](../docs/TUTORIAL.md#18-the-same-model-in-pytorch)) |

```bash
python examples/python/tutorial_python.py
python examples/python/train_pqc.py --noise 0.02
```

## C++ (headers from the SDK zip)

| File | What it shows |
|---|---|
| [`cpp/tutorial_examples.cu`](cpp/tutorial_examples.cu) | Matrices, broadcasting, linear algebra, exponentials and states (tutorial sections 3–10) |
| [`cpp/tutorial_qml.cu`](cpp/tutorial_qml.cu) | Measurements, state comparison, circuits, gradients and noise (sections 11–15) |
| [`cpp/train_pqc.cu`](cpp/train_pqc.cu) | A complete PQC classifier: gradient check, Adam training and test accuracy (section 17) |

```bash
INC=QuantumCuda-0.2.1-win64-cuda13/include/quantumcuda
nvcc -std=c++17 -O2 -arch=native --extended-lambda -I $INC examples/cpp/train_pqc.cu -lcublas -lcusolver -o train_pqc   # NVIDIA GPU
g++  -std=c++17 -O2 -pthread -I $INC -x c++ examples/cpp/train_pqc.cu -o train_pqc                                   # CPU
./train_pqc --qubits 10 --layers 3 --epochs 40
```

On Windows, the SDK's `bin/` folder already has the prebuilt `train_pqc.exe` and `tutorial_qml.exe`.

Every function also has a short example in the [Python](../docs/api/python.md) and
[C++](../docs/api/cpp.md) API references.
