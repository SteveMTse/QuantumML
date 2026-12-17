"""Run every example of the API reference.

    python tests/run_doc_examples.py            # Python examples (docs/api/python.md)
    python tests/run_doc_examples.py --cpp      # also build and run the C++ examples (docs/api/cpp.md)

Python: every ```python block of docs/api/python.md runs on its own, with
`import numpy as np` and `import quantumcuda as qc` already done; a block fails
if it raises (the examples contain assertions). Blocks that import torch are
skipped when torch is not installed.

C++: every ```cpp block of docs/api/cpp.md becomes the body of one function of
a single generated program (tests/build/doc_examples.cu), which is compiled
against the SDK headers (--sdk, default: $QUANTUMCUDA_SDK) and run; each block
is reported separately.
"""
import argparse
import os
import re
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def blocks(path, lang):
    text = open(path, encoding="utf-8").read()
    out = []
    for m in re.finditer(r"^```" + lang + r"\n(.*?)^```", text, re.M | re.S):
        line = text.count("\n", 0, m.start()) + 1
        head = text.rfind("\n#", 0, m.start())
        title = text[head + 1:text.find("\n", head + 1)].lstrip("# ").strip() if head >= 0 else ""
        out.append((line, title, m.group(1)))
    return out


def run_python():
    import numpy as np  # noqa: F401
    import quantumcuda as qc
    try:
        import torch  # noqa: F401
        have_torch = True
    except ImportError:
        have_torch = False
    print(f"quantumcuda {qc.__version__}: {qc.backend_info()}")
    path = os.path.join(ROOT, "docs", "api", "python.md")
    ok = fail = skip = 0
    for line, title, code in blocks(path, "python"):
        if code.strip().startswith("import numpy as np\nimport quantumcuda as qc\n") and len(code.strip().splitlines()) == 2:
            continue  # the preamble itself
        if "torch" in code and not have_torch:
            skip += 1
            continue
        env = {"np": np, "qc": qc, "__name__": "__doc_example__"}
        try:
            exec(compile(code, f"python.md:{line}", "exec"), env)
            ok += 1
        except Exception:
            fail += 1
            print(f"FAIL python.md:{line} [{title}]")
            traceback.print_exc(limit=2)
    print(f"python examples: {ok} passed, {fail} failed, {skip} skipped (no torch)")
    return fail


def run_cpp(sdk, nvcc):
    path = os.path.join(ROOT, "docs", "api", "cpp.md")
    bl = [b for b in blocks(path, "cpp") if "int main" not in b[2]]
    build = os.path.join(HERE, "build")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(build, "doc_examples.cu")
    with open(src, "w", encoding="utf-8") as f:
        f.write('#include "quantum_state.hpp"\n#include "circuit.hpp"\n#include "random_quantum.hpp"\n#include <cassert>\n#include <cmath>\n'
                '#include <cstdio>\n#include <iostream>\n#include <map>\n#include <sstream>\n#include <string>\n#include <vector>\n\n'
                '#define CHECK(c) do { if (!(c)) throw std::runtime_error("check failed: " #c); } while (0)\n'
                'static bool near(double a, double b, double tol = 1e-9) { return std::abs(a - b) <= tol; }\n\n')
        for i, (line, title, code) in enumerate(bl):
            f.write(f"// cpp.md:{line} {title}\nstatic void ex{i}() {{\n{code}}}\n\n")
        f.write("int main() {\n    int failed = 0;\n")
        for i, (line, title, code) in enumerate(bl):
            t = title.replace("\\", "\\\\").replace('"', '\\"')
            f.write(f'    try {{ ex{i}(); }} catch (const std::exception& e) {{ failed++; '
                    f'std::printf("FAIL cpp.md:{line} [{t}]: %s\\n", e.what()); }}\n')
        f.write(f'    std::printf("C++ examples: %d passed, %d failed\\n", {len(bl)} - failed, failed);\n'
                '    quit();\n    return failed ? 1 : 0;\n}\n')
    exe = os.path.join(build, "doc_examples.exe" if os.name == "nt" else "doc_examples")
    inc = os.path.join(sdk, "include", "quantumcuda")
    cmd = [nvcc, "-std=c++17", "-O2", "-arch=native", "--extended-lambda", "-I", inc, src, "-lcublas", "-lcusolver", "-o", exe]
    if os.name == "nt":
        cmd[5:5] = ["-Xcompiler", "/EHsc /bigobj"]
    print(" ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode:
        return 1
    return subprocess.run([exe]).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpp", action="store_true")
    ap.add_argument("--cpp-only", action="store_true")
    ap.add_argument("--sdk", default=os.environ.get("QUANTUMCUDA_SDK", ""))
    ap.add_argument("--nvcc", default="nvcc")
    a = ap.parse_args()
    failed = 0
    if not a.cpp_only:
        failed += run_python()
    if a.cpp or a.cpp_only:
        failed += run_cpp(a.sdk, a.nvcc)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
