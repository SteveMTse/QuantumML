"""Figures (vector PDF), tables and numbers.tex for paper.tex.

Inputs
  benchmarks/results/paper_data/qc-<prec>-<dev>.txt      paper_bench (QuantumCuda), raw repeated timings
  benchmarks/results/paper_data/{qiskit,pennylane}.txt   bench_baselines.py
  benchmarks/results/paper_data/state-*/state_n<N>.txt   final states
  benchmarks/results/train/<prec>-<dev>/n<N>-s<seed>.txt train_pqc logs (QuantumCuda)
  benchmarks/results/paper_data/train-pennylane/n<N>.txt train_baseline_pennylane.py logs
  benchmarks/results/data/<prec>-<dev>/n<N>.txt          report_bench (sampling statistics)
Every number quoted in the paper is written to numbers.tex by this script.
"""
import os
import re
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))           # paper/source -> repository root
BENCH = os.path.join(REPO, "benchmarks")
REPORT = os.path.join(BENCH, "results")                   # paper_data/, train/, data/
sys.path.insert(0, BENCH)                                 # bench_pqc_reference.py
import bench_pqc_reference as ref  # noqa: E402

PD = os.path.join(REPORT, "paper_data")
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
NS = list(range(10, 16))
DEVS = ["a100", "rtx4090", "both", "cpu"]
GPUS = ["a100", "rtx4090", "both"]
SIMS = ["a100", "rtx4090", "both", "cpu", "qiskit", "pennylane"]
LABEL = {"a100": "QC A100", "rtx4090": "QC RTX 4090", "both": "QC A100+4090", "cpu": "QC CPU",
         "qiskit": "Qiskit Aer", "pennylane": "PennyLane Lightning"}
# validated categorical palette, slots 1-6 in fixed order; markers as secondary encoding
COLOR = {"a100": "#257de0", "rtx4090": "#f47230", "both": "#00b894", "cpu": "#f2a600",
         "qiskit": "#ee7fac", "pennylane": "#008a17"}
MARK = {"a100": "o", "rtx4090": "s", "both": "D", "cpu": "^", "qiskit": "v", "pennylane": "P"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "legend.frameon": False, "legend.fontsize": 6.5, "lines.linewidth": 1.2,
    "lines.markersize": 4, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    "axes.axisbelow": True, "errorbar.capsize": 1.5,
})
COL = 3.45      # IEEE column width (in)
WIDE = 7.1      # two-column width


# ================================================================ parsing
def read_timings(path):
    T = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"(\w+) n=(\d+) B=(\d+) L=(\d+) t=(.*)$", line.strip())
        if m:
            T[(m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)))] = np.array(
                [float(x) for x in m.group(5).split(",")])
    return T


def read_state(path):
    a = np.loadtxt(path)
    return a[:, 0] + 1j * a[:, 1]


TIM, STATE = {}, {}
for p in ("double", "float"):
    for d in DEVS:
        TIM[(p, d)] = read_timings(os.path.join(PD, f"qc-{p}-{d}.txt"))
        for n in NS:
            STATE[(p, d, n)] = read_state(os.path.join(PD, f"state-{p}-{d}", f"state_n{n}.txt"))
for fw in ("qiskit", "pennylane"):
    TIM[("double", fw)] = read_timings(os.path.join(PD, f"{fw}.txt"))
    for n in NS:
        STATE[("double", fw, n)] = read_state(os.path.join(PD, f"state-{fw}", f"state_n{n}.txt"))
ENERGY_FW = {}
for fw in ("qiskit", "pennylane"):
    for line in open(os.path.join(PD, f"{fw}.txt")):
        m = re.match(r"energy n=(\d+) e=(\S+)", line)
        if m:
            ENERGY_FW[(fw, int(m.group(1)))] = float(m.group(2))


def med(t):
    return float(np.median(t))


def iqr(t):
    return float(np.percentile(t, 25)), float(np.percentile(t, 75))


def tget(sim, exp, n, B=1, L=10, prec="double"):
    return TIM[(prec, sim)].get((exp, n, B, L))


# ================================================================ accuracy
LAYERS = 10
REF = {}
for n in NS:
    psi = ref.run_circuit(ref.params(n, LAYERS)[None, :], n, LAYERS)
    REF[n] = dict(state=psi.reshape(-1), energy=float(ref.energy(psi, n)[0]))


def energy_of(v, n):
    return float(ref.energy(v.reshape((1,) + (2,) * n), n)[0])


def acc(v, n):
    r = REF[n]["state"]
    ov = np.vdot(r, v)
    ph = ov / abs(ov)               # remove a global phase (none is expected: all use exp(-i theta P / 2))
    nv = np.vdot(v, v).real
    return dict(amp=float(np.max(np.abs(v / ph - r))), infid=float(max(1 - abs(ov) ** 2 / nv, 0.0)),
                norm=abs(nv - 1), dE=abs(energy_of(v, n) - REF[n]["energy"]))


ACC = {k: acc(v, k[2]) for k, v in STATE.items()}
for (fw, n), e in ENERGY_FW.items():
    ACC[("double", fw, n)]["dE_api"] = abs(e - REF[n]["energy"])
# bit-identity of the GPU configurations
IDENT = {p: all(np.array_equal(STATE[(p, "a100", n)], STATE[(p, g, n)]) for g in GPUS for n in NS)
         for p in ("double", "float")}


# ================================================================ helpers
def style_legend(ax, sims, **kw):
    h = [Line2D([], [], color=COLOR[s], marker=MARK[s], mec="white", mew=0.5, label=LABEL[s]) for s in sims]
    return ax.legend(handles=h, **kw)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def series(ax, x, ts, s, **kw):
    """median with interquartile-range bars"""
    m = np.array([med(t) for t in ts])
    lo = np.array([iqr(t)[0] for t in ts])
    hi = np.array([iqr(t)[1] for t in ts])
    ax.errorbar(x, m, yerr=[m - lo, hi - m], color=COLOR[s], marker=MARK[s], mec="white", mew=0.5,
                elinewidth=0.8, **kw)
    return m


# ---------------------------------------------------------------- Fig. accuracy
fig, ax = plt.subplots(figsize=(COL, 2.2))
rows = [("double", "a100", "QC GPU, double", "a100", "-"), ("double", "cpu", "QC CPU, double", "cpu", "-"),
        ("float", "a100", "QC GPU, single", "a100", "--"), ("float", "cpu", "QC CPU, single", "cpu", "--"),
        ("double", "qiskit", "Qiskit Aer, double", "qiskit", "-"),
        ("double", "pennylane", "PennyLane, double", "pennylane", "-")]
hs = []
for i, (p, d, lab, c, ls) in enumerate(rows):
    y = [max(ACC[(p, d, n)]["amp"], 1e-18) for n in NS]
    x = np.array(NS) + 0.06 * (i - 2.5)   # small offsets so coinciding points stay visible
    hs += ax.plot(x, y, ls, color=COLOR[c], marker=MARK[c], mew=0.6 if ls == "-" else 0.9, label=lab,
                  mec="white" if ls == "-" else COLOR[c], mfc=COLOR[c] if ls == "-" else "white")
ax.axhline(np.finfo(np.float64).eps, color=INK2, lw=0.6, ls=":")
ax.axhline(np.finfo(np.float32).eps, color=INK2, lw=0.6, ls=":")
ax.text(15.1, np.finfo(np.float64).eps, r"$\epsilon_{64}$", va="center", fontsize=7, color=INK2)
ax.text(15.1, np.finfo(np.float32).eps, r"$\epsilon_{32}$", va="center", fontsize=7, color=INK2)
ax.set_yscale("log")
ax.set_ylim(1e-18, 1e-5)
ax.set_xlabel("qubits $n$")
ax.set_ylabel(r"max$_x\,|\psi_x-\psi^{\mathrm{ref}}_x|$")
ax.legend(handles=hs, ncol=2, loc="center left", bbox_to_anchor=(0, 0.53), columnspacing=0.8, handlelength=2.2)
save(fig, "accuracy")


# ---------------------------------------------------------------- Fig. latency (single circuit)
fig, ax = plt.subplots(figsize=(COL, 2.3))
LAT = {}
for s in SIMS:
    LAT[s] = series(ax, NS, [tget(s, "single", n) for n in NS], s)
ax.set_yscale("log")
ax.set_xlabel("qubits $n$")
ax.set_ylabel("time per circuit + $\\langle H\\rangle$ (s)")
style_legend(ax, SIMS, ncol=2, loc="upper left", columnspacing=0.8)
ax.set_ylim(1e-4, 3)
save(fig, "latency")


# ---------------------------------------------------------------- Fig. batch throughput
BS = [1, 4, 16, 64, 256, 1024]
fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.35), sharey=True)
THR = {}
for ax, n in zip(axes, (12, 15)):
    for s in SIMS:
        ts = [tget(s, "batch", n, B) for B in BS]
        m = np.array([med(t) for t in ts])
        thr = np.array(BS) / m
        lo = np.array(BS) / np.array([iqr(t)[1] for t in ts])
        hi = np.array(BS) / np.array([iqr(t)[0] for t in ts])
        ax.errorbar(BS, thr, yerr=[thr - lo, hi - thr], color=COLOR[s], marker=MARK[s], mec="white", mew=0.5,
                    elinewidth=0.8)
        THR[(s, n)] = dict(zip(BS, thr))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(BS)
    ax.set_xticklabels([str(b) for b in BS])
    ax.set_xlabel("batch size $B$ (circuits per call)")
    ax.set_title(f"$n = {n}$ qubits, $L = 10$", loc="left")
axes[0].set_ylabel("throughput (circuits / s)")
style_legend(axes[1], SIMS, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.subplots_adjust(wspace=0.08)
save(fig, "throughput")


# ---------------------------------------------------------------- Fig. depth
LS = [1, 2, 4, 8, 16, 32, 64]
fig, ax = plt.subplots(figsize=(COL, 2.2))
SLOPE = {}
for s in SIMS:
    m = series(ax, LS, [tget(s, "depth", 12, 1, L) for L in LS], s)
    # time = t0 + L * t_layer (least squares over all depths)
    A = np.c_[np.ones(len(LS)), LS]
    t0, tl = np.linalg.lstsq(A, m, rcond=None)[0]
    SLOPE[s] = (t0, tl)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(LS)
ax.set_xticklabels([str(L) for L in LS])
ax.set_xlabel("layers $L$ ($n = 12$; $3nL - L$ gates)")
ax.set_ylabel("time per circuit + $\\langle H\\rangle$ (s)")
style_legend(ax, SIMS, ncol=2, loc="upper left", columnspacing=0.8)
ax.set_ylim(5e-5, 5)
save(fig, "depth")


# ---------------------------------------------------------------- Fig. gradient
fig, ax = plt.subplots(figsize=(COL, 2.2))
GR = {}
for s in SIMS:
    GR[s] = series(ax, NS, [tget(s, "grad", n) for n in NS], s)
ax.set_yscale("log")
ax.set_xlabel("qubits $n$ ($2nL = 20n$ parameters)")
ax.set_ylabel("time per full gradient (s)")
style_legend(ax, SIMS, ncol=2, loc="upper left", columnspacing=0.8)
ax.set_ylim(5e-4, 3000)
save(fig, "gradient")


# ---------------------------------------------------------------- training
def read_train(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    r = {}
    m = re.search(r"trained in ([\d.]+) s \((\d+) epochs\); test accuracy ([\d.]+)%", txt)
    r["secs"], r["epochs"], r["test_acc"] = float(m.group(1)), int(m.group(2)), float(m.group(3)) / 100
    m = re.search(r"adjoint vs parameter shift ([\d.e+-]+), vs finite differences ([\d.e+-]+)", txt)
    if m:
        r["e_ps"], r["e_fd"] = float(m.group(1)), float(m.group(2))
    rows = re.findall(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", txt, re.M)
    r["curve"] = np.array([[float(x) for x in row] for row in rows])
    return r


TR = {}
for p in ("double", "float"):
    for d in DEVS:
        for fn in os.listdir(os.path.join(REPORT, "train", f"{p}-{d}")):
            m = re.match(r"n(\d+)-s(\d+)\.txt", fn)
            if m:
                TR[(p, d, int(m.group(1)), int(m.group(2)))] = read_train(os.path.join(REPORT, "train", f"{p}-{d}", fn))
PLT = {}
pl_dir = os.path.join(PD, "train-pennylane")
for n in NS:
    f = os.path.join(pl_dir, f"n{n}.txt")
    if os.path.exists(f) and "trained in" in open(f, encoding="utf-8", errors="replace").read():
        PLT[n] = read_train(f)

fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axes[0]
for d in DEVS:
    y = [TR[("double", d, n, 0)]["secs"] for n in NS]
    ax.plot(NS, y, color=COLOR[d], marker=MARK[d], mec="white", mew=0.5)
if PLT:
    ns = sorted(PLT)
    ax.plot(ns, [PLT[n]["secs"] for n in ns], color=COLOR["pennylane"], marker=MARK["pennylane"], mec="white", mew=0.5)
ax.set_yscale("log")
ax.set_xlabel("qubits $n$")
ax.set_ylabel("training wall time, 40 epochs (s)")
ax.set_title("(a) time to train (double precision)", loc="left")
ax.set_ylim(0.02, 3000)
style_legend(ax, DEVS + (["pennylane"] if PLT else []), ncol=2, loc="lower right", columnspacing=0.8)
ax = axes[1]
seeds = sorted({k[3] for k in TR if k[:3] == ("double", "a100", 15)})
for s in seeds:
    c = TR[("double", "a100", 15, s)]["curve"]
    ax.plot(c[:, 0], c[:, 1], color=COLOR["a100"], lw=1.0, alpha=0.9, marker=".", ms=3)
for d in ("cpu", "rtx4090"):
    c = TR[("double", d, 15, 0)]["curve"]
    ax.plot(c[:, 0], c[:, 1], color=COLOR[d], lw=0.8, ls="--")
ax.set_xlabel("epoch")
ax.set_ylabel("training loss (BCE)")
ax.set_title(f"(b) $n=15$: A100, seeds 0-{seeds[-1]}; dashed: seed 0 on CPU, 4090", loc="left")
fig.subplots_adjust(wspace=0.28)
save(fig, "training")


# ---------------------------------------------------------------- sampling (from report_bench)
def read_bench(path):
    d = {}
    for line in open(path):
        key, *vals = line.split()
        d[key] = vals
    out = {k: v[0] for k, v in d.items() if len(v) == 1}
    out["counts"] = np.array([int(x) for x in d["counts"]], dtype=np.int64).reshape(-1, 2)
    out["shots"] = int(out["shots"])
    out["same"] = int(out["same_seed_same_counts"])
    out["t_sample"] = float(out["t_sample"])
    return out


SAMP = {}
rng = np.random.default_rng(2026)
for n in NS:
    prob = np.abs(REF[n]["state"]) ** 2
    marg = prob.reshape(16, -1).sum(1)
    for p in ("double", "float"):
        for d in DEVS:
            b = read_bench(os.path.join(REPORT, "data", f"{p}-{d}", f"n{n}.txt"))
            freq = np.zeros(2 ** n)
            freq[b["counts"][:, 0]] = b["counts"][:, 1]
            freq /= b["shots"]
            SAMP[(p, d, n)] = dict(tvd=0.5 * np.abs(freq - prob).sum(), same=b["same"], shots=b["shots"],
                                   fm=freq.reshape(16, -1).sum(1), t=b["t_sample"])
    S = SAMP[("double", "a100", n)]["shots"]
    noise = [0.5 * np.abs(rng.multinomial(S, prob / prob.sum()) / S - prob).sum() for _ in range(50)]
    SAMP[("ideal", n)] = float(np.mean(noise))
    SAMP[("marg", n)] = marg

fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.1), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax = axes[0]
n = 15
x = np.arange(16)
ax.bar(x - 0.2, SAMP[("marg", n)], width=0.38, color="#b8b8b8", label="exact $p(x_{0..3})$", zorder=2)
ax.bar(x + 0.2, SAMP[("double", "a100", n)]["fm"], width=0.38, color=COLOR["a100"],
       label=f"{SAMP[('double', 'a100', n)]['shots']:,} samples, A100", zorder=2)
ax.set_xticks(x)
ax.set_xticklabels([format(i, "04b") for i in x], rotation=90, fontsize=6)
ax.set_xlabel("outcome of qubits 0-3")
ax.set_ylabel("probability")
ax.set_title("(a) $n = 15$: marginal distribution of four qubits", loc="left")
ax.legend(loc="upper right")
ax = axes[1]
for d, off in zip(DEVS, (-0.3, -0.1, 0.1, 0.3)):
    ratio = [SAMP[("double", d, n)]["tvd"] / SAMP[("ideal", n)] for n in NS]
    ax.plot(NS, ratio, color=COLOR[d], marker=MARK[d], mec="white", mew=0.5, ls="none")
ax.axhline(1, color=INK2, lw=0.8, ls="--")
ax.set_ylim(0.9, 1.1)
ax.set_xlabel("qubits $n$")
ax.set_ylabel("TVD / ideal-sampler TVD")
ax.set_title("(b) full-register TVD vs. an exact sampler", loc="left")
style_legend(ax, DEVS, ncol=2, loc="upper left", columnspacing=0.6)
fig.subplots_adjust(wspace=0.25)
save(fig, "sampling")


# ================================================================ numbers.tex
def e(x, digits=1):
    """LaTeX scientific notation"""
    if x == 0:
        return "0"
    s = f"{x:.{digits}e}"
    mant, ex = s.split("e")
    return f"{mant}\\times10^{{{int(ex)}}}"


def ms(x):
    return f"{x * 1e3:.2f}" if x < 0.1 else f"{x * 1e3:.0f}"


def num(x, d=1):
    return f"{x:,.{d}f}".replace(",", "{,}")


N = {}
amp_d = max(ACC[("double", d, n)]["amp"] for d in DEVS for n in NS)
amp_f = max(ACC[("float", d, n)]["amp"] for d in GPUS for n in NS)
amp_fc = max(ACC[("float", "cpu", n)]["amp"] for n in NS)
amp_fw = max(ACC[("double", fw, n)]["amp"] for fw in ("qiskit", "pennylane") for n in NS)
N["AmpDouble"] = e(amp_d)
N["AmpFloat"] = e(amp_f)
N["AmpFloatCPU"] = e(amp_fc)
N["AmpBaselines"] = e(amp_fw)
N["DEDouble"] = e(max(ACC[("double", d, n)]["dE"] for d in DEVS for n in NS))
N["DEFloat"] = e(max(ACC[("float", d, n)]["dE"] for d in DEVS for n in NS))
N["InfidFloat"] = e(max(ACC[("float", d, n)]["infid"] for d in DEVS for n in NS))
N["GPUIdentDouble"] = "yes" if IDENT["double"] else "no"
N["GPUIdentFloat"] = "yes" if IDENT["float"] else "no"
for s in SIMS:
    k = {"a100": "A", "rtx4090": "R", "both": "B", "cpu": "C", "qiskit": "Q", "pennylane": "P"}[s]
    N[f"Lat{k}Ten"] = ms(LAT[s][0])
    N[f"Lat{k}Fif"] = ms(LAT[s][-1])
    N[f"Grad{k}Fif"] = ms(GR[s][-1])
    N[f"Grad{k}Ten"] = ms(GR[s][0])
    N[f"Thr{k}Fif"] = num(THR[(s, 15)][1024], 0)
    N[f"Thr{k}Twe"] = num(THR[(s, 12)][1024], 0)
    N[f"Layer{k}"] = f"{SLOPE[s][1] * 1e6:.0f}"
    N[f"Fixed{k}"] = f"{SLOPE[s][0] * 1e6:.0f}"
N["CrossNmOne"] = str(int(min(n for n in NS if med(tget("cpu", "single", n)) > med(tget("a100", "single", n)))) - 1)
N["SpeedLatC"] = num(LAT["cpu"][-1] / LAT["a100"][-1], 1)
N["SpeedTrainC"] = num(TR[("double", "cpu", 15, 0)]["secs"] / TR[("double", "a100", 15, 0)]["secs"], 1)
N["PredEqual"] =num(2 * min(THR[("a100", 15)][1024], THR[("rtx4090", 15)][1024]), 0)
N["PredWeighted"] = num(THR[("a100", 15)][1024] + THR[("rtx4090", 15)][1024], 0)
N["CrossN"] =str(min(n for n in NS if med(tget("cpu", "single", n)) > med(tget("a100", "single", n))))
N["ThrATweTwoFive"] = num(THR[("a100", 12)][256], 0)
N["ThrRTweTwoFive"] = num(THR[("rtx4090", 12)][256], 0)
N["ThrBTweTwoFive"] = num(THR[("both", 12)][256], 0)
N["ThrAFifSixteen"] = num(THR[("a100", 15)][16], 0)
N["ThrCFifSixtyFour"] = num(THR[("cpu", 15)][64], 0)
N["GradQFourteen"] = num(med(tget("qiskit", "grad", 14)), 1)
N["GradQFifS"] = num(med(tget("qiskit", "grad", 15)), 1)
N["LatQFourteen"] = ms(med(tget("qiskit", "single", 14)))
N["GradOverFwdA"] = num(med(tget("a100", "grad", 15)) / med(tget("a100", "single", 15)), 1)
N["GradOverFwdC"] = num(med(tget("cpu", "grad", 15)) / med(tget("cpu", "single", 15)), 1)
N["GradOverFwdP"] = num(med(tget("pennylane", "grad", 15)) / med(tget("pennylane", "single", 15)), 1)
best15 = min(GPUS, key=lambda g: med(tget(g, "batch", 15, 1024)))
N["BestBatchDev"] = LABEL[best15].replace("QC ", "")
N["ThrBestFif"] = num(THR[(best15, 15)][1024], 0)
N["SpeedThrQ"] = num(THR[(best15, 15)][1024] / THR[("qiskit", 15)][1024], 1)
N["SpeedThrP"] = num(THR[(best15, 15)][1024] / THR[("pennylane", 15)][1024], 1)
N["SpeedThrC"] = num(THR[(best15, 15)][1024] / THR[("cpu", 15)][1024], 1)
N["SpeedLatQ"] = num(LAT["qiskit"][-1] / LAT["a100"][-1], 1)
N["SpeedLatP"] = num(LAT["pennylane"][-1] / LAT["a100"][-1], 1)
N["SpeedGradP"] = num(GR["pennylane"][-1] / GR["a100"][-1], 1)
N["SpeedGradQ"] = num(GR["qiskit"][-1] / GR["a100"][-1], 0)
N["SpeedGradPCPU"] = num(GR["pennylane"][-1] / GR["cpu"][-1], 1)
# float speed-up in batched mode at n = 15, B = 1024
for g in DEVS:
    k = {"a100": "A", "rtx4090": "R", "both": "B", "cpu": "C"}[g]
    N[f"FloatGain{k}"] = num(med(tget(g, "batch", 15, 1024)) / med(tget(g, "batch", 15, 1024, prec="float")), 1)
# training
for d in DEVS:
    k = {"a100": "A", "rtx4090": "R", "both": "B", "cpu": "C"}[d]
    N[f"Train{k}Ten"] = num(TR[("double", d, 10, 0)]["secs"], 2)
    N[f"Train{k}Fif"] = num(TR[("double", d, 15, 0)]["secs"], 2)
if PLT:
    N["TrainPTen"] = num(PLT[min(PLT)]["secs"], 1)
    N["TrainPFif"] = num(PLT[max(PLT)]["secs"], 1)
    N["TrainPMax"] = str(max(PLT))
    N["SpeedTrainP"] = num(PLT[max(PLT)]["secs"] / TR[("double", "a100", max(PLT), 0)]["secs"], 0)
    N["TrainPAccMin"] = num(100 * min(r["test_acc"] for r in PLT.values()), 1)
N["TrainRuns"] = str(len(TR))
N["TrainAccMin"] = num(100 * min(r["test_acc"] for r in TR.values()), 1)
N["TrainPSDouble"] = e(max(r["e_ps"] for k, r in TR.items() if k[0] == "double"))
N["TrainPSFloat"] = e(max(r["e_ps"] for k, r in TR.items() if k[0] == "float"))
N["TrainFDDouble"] = e(max(r["e_fd"] for k, r in TR.items() if k[0] == "double"))
N["TrainFDFloat"] = e(max(r["e_fd"] for k, r in TR.items() if k[0] == "float"))
ratios = [SAMP[(p, d, n)]["tvd"] / SAMP[("ideal", n)] for p in ("double", "float") for d in DEVS for n in NS]
N["TVDRatioMin"] = f"{min(ratios):.2f}"
N["TVDRatioMax"] = f"{max(ratios):.2f}"
N["SameSeed"] = f"{sum(SAMP[(p, d, n)]['same'] for p in ('double', 'float') for d in DEVS for n in NS)}"
N["SameSeedOf"] = str(2 * len(DEVS) * len(NS))
N["Shots"] = num(SAMP[("double", "a100", 15)]["shots"], 0)
N["Reps"] = str(len(tget("a100", "single", 10)))

with open(os.path.join(HERE, "numbers.tex"), "w") as f:
    f.write("% generated by make_figures.py -- do not edit\n")
    for k, v in N.items():
        f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")


# ================================================================ tables
def inf(x):
    return "$<10^{-15}$" if x < 1e-15 else f"${e(x)}$"


def table_accuracy():
    lines = []
    for n in (10, 15):
        for p in ("double", "float"):
            for d in (DEVS if p == "double" else ["a100", "cpu"]):
                a = ACC[(p, d, n)]
                lines.append(f"{n} & {p} & {LABEL[d].replace('A100+4090', 'both GPUs')} & ${e(a['amp'])}$ & "
                             f"{inf(a['infid'])} & ${e(a['dE'])}$ \\\\")
        for fw in ("qiskit", "pennylane"):
            a = ACC[("double", fw, n)]
            lines.append(f"{n} & double & {LABEL[fw].replace(' Lightning', '')} & ${e(a['amp'])}$ & {inf(a['infid'])} & ${e(a['dE_api'])}$ \\\\")
        if n == 10:
            lines.append("\\midrule")
    return "\n".join(lines)


def table_summary():
    """n = 15, double: medians and speed-ups"""
    def row(name, key, scale=1e3, fmt="{:.2f}"):
        cells = []
        for s in SIMS:
            if key == "thr":
                v = THR[(s, 15)][1024]
                cells.append(num(v, 0))
            else:
                t = med(tget(s, key, 15))
                v = t * scale
                cells.append(num(v, 0) if v >= 100 else fmt.format(v))
        return f"{name} & " + " & ".join(cells) + " \\\\"
    rows = [row("Circuit + $\\langle H\\rangle$ (ms)", "single"),
            row("Gradient, 300 param.\\ (ms)", "grad"),
            row("Circuits/s, $B{=}1024$", "thr")]
    tr = []
    for s in SIMS:
        if s in DEVS:
            tr.append(num(TR[("double", s, 15, 0)]["secs"], 2))
        elif s == "pennylane" and 15 in PLT:
            tr.append(num(PLT[15]["secs"], 1))
        else:
            tr.append("--")
    rows.append("Training (s) & " + " & ".join(tr) + " \\\\")
    return "\n".join(rows)


with open(os.path.join(HERE, "table_accuracy.tex"), "w") as f:
    f.write("\\begin{tabular}{@{}rllccc@{}}\n\\toprule\n"
            "$n$ & prec. & simulator & max amp.\\ error & $1-F$ & $|\\Delta E|$ \\\\\n\\midrule\n"
            + table_accuracy() + "\n\\bottomrule\n\\end{tabular}\n")
with open(os.path.join(HERE, "table_summary.tex"), "w") as f:
    f.write("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
            " & QC A100 & QC 4090 & QC both & QC CPU & Qiskit Aer & PennyLane \\\\\n"
            "\\midrule\n" + table_summary() + "\n\\bottomrule\n\\end{tabular}\n")

for k, v in N.items():
    print(f"{k:16s} {v}")

