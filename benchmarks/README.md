# Benchmarks and paper data

This folder has the programs, scripts and raw measurements behind the
[paper](../paper/QuantumCuda_Paper.pdf) and [BENCHMARKS.md](../docs/BENCHMARKS.md).

## The test machine

* NVIDIA A100-SXM4-40GB (TCC driver) and RTX 4090 (WDDM driver)
* Intel Xeon w7-3465X, 28 cores
* Windows 11, CUDA 13, MSVC 19.42

Qiskit Aer and PennyLane Lightning ran in their CPU builds, the only builds available for Windows.

| File | Purpose |
|---|---|
| `paper_bench.cu` | QuantumCuda timings: single circuits, batches, depth, gradients and final states, at 10–15 qubits |
| `bench_baselines.py` | The same experiments in Qiskit Aer and PennyLane Lightning |
| `train_baseline_pennylane.py` | The PQC training baseline in PennyLane |
| `report_bench.cu` | Sampling statistics (histograms) |
| `bench_pqc.cu`, `bench_pqc_reference.py` | The 10-qubit benchmark of [BENCHMARKS.md](../docs/BENCHMARKS.md), and its NumPy reference |
| `run_paper_bench.ps1`, `run_train_pennylane.ps1` | Run every experiment, in order, on an otherwise idle machine |
| `results/paper_data/` | Raw timings (`qc-<precision>-<device>.txt`, `qiskit.txt`, `pennylane.txt`), final states, and PennyLane training logs |
| `results/train/` | QuantumCuda `train_pqc` logs: `<precision>-<device>/n<qubits>-s<seed>.txt` |
| `results/data/` | `report_bench` sampling data |

## Reproducing the results

1. Build the benchmark programs. Here `INC` is the unzipped SDK's `include/quantumcuda`:
   ```bash
   nvcc -std=c++17 -O3 -arch=native --extended-lambda -I $INC paper_bench.cu -lcublas -lcusolver -o paper_bench_double
   nvcc -std=c++17 -O3 -arch=native --extended-lambda -DFLOAT_COMPLEX -I $INC paper_bench.cu -lcublas -lcusolver -o paper_bench_float
   cl /std:c++17 /O2 /EHsc /bigobj /TP /I %INC% paper_bench.cu /Fe:paper_bench_cpu_double.exe
   ```
2. Install the baselines in a virtual environment called `venv-bench`:
   ```bash
   pip install qiskit qiskit-aer pennylane numpy
   ```
3. Run the experiments: `run_paper_bench.ps1`, then `run_train_pennylane.ps1`.
4. Run the training experiments with the SDK's `train_pqc --qubits N --seed S`, once for each device and precision, writing the logs to `results/train/`.
5. Regenerate the paper's figures, tables and numbers with `python paper/source/make_figures.py`, then build the PDF from `paper/source/paper.tex`, for example with `tectonic paper.tex`.
