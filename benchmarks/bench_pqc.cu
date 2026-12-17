// bench_pqc.cu -- performance benchmark: parameterized quantum circuit (PQC)
//
// Circuit (hardware-efficient ansatz), default 10 qubits x 10 layers:
//     for each layer l:  for each qubit q: RY(theta[l,q,0]) then RZ(theta[l,q,1])
//                        CNOT ladder  q -> q+1  (q = 0 .. n-2)
// Observable: transverse-field Ising  H = sum_i Z_i Z_{i+1} + 0.7 sum_i X_i
// Parameters: theta_k = pi * sin(1.234 k + 0.5)   (deterministic; the NumPy
//             reference bench_pqc_reference.py uses the same formula)
//
// What is measured (median wall time over repetitions):
//   * one forward pass, three ways of writing the gates
//       - apply_gate with separate RY and RZ matrices
//       - apply_pauli_rotation (exp(-i theta P) on a full Pauli string)
//       - apply_gate with RZ*RY fused into one 2x2 matrix per qubit
//   * the "dense" approach of the original package: a full 2^n x 2^n unitary
//     per layer (kron of the 1-qubit gates) applied with QuantumState::evolve
//   * batched forward passes: B parameter sets in one QuantumState (batch dim)
//   * parameter-shift gradient (2P circuits): sequential vs one batch
//   * the same circuit on a density matrix
//   * the Circuit API: batched forward passes, adjoint gradients (Circuit::
//     value_and_grad) against the parameter-shift rule, and a training step
//     with per-sample angle-encoded inputs
//   * batched measurements on 1024 states: <H>, all <Z_q>, marginals,
//     sampling and projective measurement
// Correctness checks are printed at the end; --dump FILE writes the energy,
// gradient and final state for bench_pqc_reference.py to compare against.
//
// Build (CUDA):  nvcc -std=c++17 -O2 --extended-lambda -arch=sm_80 bench_pqc.cu -lcublas -lcusolver -o bench_pqc
// Build (CPU) :  g++ -std=c++17 -O2 -x c++ bench_pqc.cu -pthread -o bench_pqc
// or CMake target `bench_pqc`.
// Options: --qubits N  --layers L  --max-batch B  --dump FILE  --quick
//
#include "matrix.hpp"
#include "quantum_state.hpp"
#include "circuit.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace {

enum class Mode { SeparateGates, PauliRotations, FusedGates };

struct Config {
	int n = 10;
	int layers = 10;
	int max_batch = 1024;
	bool quick = false;
	std::string dump;
};

Config cfg;

int num_params() { return 2 * cfg.n * cfg.layers; }
int param_index(int l, int q, int k) { return (l * cfg.n + q) * 2 + k; }

std::vector<dtype> default_params() {
	std::vector<dtype> p((size_t)num_params());
	for (int k = 0; k < num_params(); k++) p[(size_t)k] = PI * std::sin(1.234 * k + 0.5);
	return p;
}

PauliHamiltonian tfim(int n) {
	PauliHamiltonian H(n);
	for (int i = 0; i + 1 < n; i++) {
		std::string s(n, 'I');
		s[i] = 'Z';
		s[i + 1] = 'Z';
		H.add_term(s, 1.0);
	}
	for (int i = 0; i < n; i++) {
		std::string s(n, 'I');
		s[i] = 'X';
		H.add_term(s, 0.7);
	}
	return H;
}

void sync_all() {
	auto& rt = qc::runtime();
	for (int k = 0; k < rt.num_devices(); k++) qc::device_sync(rt.device(k));
}

// 2x2 gates, column-major: {U00, U10, U01, U11}
void ry(double t, cuDtype* u) {
	double c = std::cos(t / 2), s = std::sin(t / 2);
	u[0] = cxMake(c, 0); u[1] = cxMake(s, 0); u[2] = cxMake(-s, 0); u[3] = cxMake(c, 0);
}
void rz(double f, cuDtype* u) {
	double c = std::cos(f / 2), s = std::sin(f / 2);
	u[0] = cxMake(c, -s); u[1] = cxMake(0, 0); u[2] = cxMake(0, 0); u[3] = cxMake(c, s);
}
void rz_ry(double t, double f, cuDtype* u) { // RZ(f) * RY(t)
	double c = std::cos(t / 2), s = std::sin(t / 2);
	double cf = std::cos(f / 2), sf = std::sin(f / 2);
	u[0] = cxMake(c * cf, -c * sf);  // e^{-if/2} c
	u[1] = cxMake(s * cf, s * sf);   // e^{+if/2} s
	u[2] = cxMake(-s * cf, s * sf);  // -e^{-if/2} s
	u[3] = cxMake(c * cf, c * sf);   // e^{+if/2} c
}

const Matrix& xgate() {
	static Matrix X = [] {
		Matrix m((qc::index_t)2, (qc::index_t)2);
		m.from_host({ ZERO, ONE, ONE, ZERO });
		return m;
	}();
	return X;
}

// Run the PQC for B parameter sets (rows of P) in one QuantumState.
// Returns <H> per parameter set, or nothing when `measure` is false.
std::vector<dtype> run_pqc(const std::vector<std::vector<dtype>>& P, Mode mode, const PauliHamiltonian& H,
	bool density = false, bool measure = true, std::vector<cuDtype>* state_out = nullptr) {
	const int n = cfg.n;
	const int B = (int)P.size();
	QuantumState qs(n, !density, B);
	Matrix U((qc::index_t)B, (qc::index_t)2, (qc::index_t)2);
	std::vector<cuDtype> h((size_t)B * 4);
	auto put = [&](const std::function<void(const std::vector<dtype>&, cuDtype*)>& make, int q) {
		for (int b = 0; b < B; b++) make(P[(size_t)b], h.data() + 4 * b);
		U.from_host(h);
		qs.apply_gate(U, { q });
	};
	for (int l = 0; l < cfg.layers; l++) {
		for (int q = 0; q < n; q++) {
			const int it = param_index(l, q, 0), iz = param_index(l, q, 1);
			switch (mode) {
			case Mode::SeparateGates:
				put([&](const std::vector<dtype>& p, cuDtype* u) { ry(p[(size_t)it], u); }, q);
				put([&](const std::vector<dtype>& p, cuDtype* u) { rz(p[(size_t)iz], u); }, q);
				break;
			case Mode::FusedGates:
				put([&](const std::vector<dtype>& p, cuDtype* u) { rz_ry(p[(size_t)it], p[(size_t)iz], u); }, q);
				break;
			case Mode::PauliRotations: {
				QC_REQUIRE(B == 1, "Pauli-rotation mode takes one parameter set");
				std::string s(n, 'I');
				s[q] = 'Y';
				qs.apply_pauli_rotation(s, P[0][(size_t)it] / 2); // RY(t) = exp(-i t/2 Y)
				s[q] = 'Z';
				qs.apply_pauli_rotation(s, P[0][(size_t)iz] / 2);
				break;
			}
			}
		}
		for (int q = 0; q + 1 < n; q++) qs.apply_gate(xgate(), { q + 1 }, { q });
	}
	if (state_out) *state_out = qs.input_state()->to_host();
	if (!measure) {
		sync_all();
		return {};
	}
	return qs.expectation(H);
}

// The original package's approach: one dense 2^n x 2^n unitary per layer.
Matrix cnot_ladder_dense(int n) {
	const qc::index_t N = (qc::index_t)1 << n;
	std::vector<cuDtype> h((size_t)(N * N), ZERO);
	for (qc::index_t x = 0; x < N; x++) {
		qc::index_t y = x;
		for (int q = 0; q + 1 < n; q++) {
			if ((y >> (n - 1 - q)) & 1) y ^= (qc::index_t)1 << (n - 2 - q);
		}
		h[(size_t)(y + x * N)] = ONE; // column x has a one in row y
	}
	Matrix M(N, N);
	M.from_host(h);
	return M;
}

double run_pqc_dense(const std::vector<dtype>& p, const Matrix& ladder, const PauliHamiltonian& H) {
	const int n = cfg.n;
	QuantumState qs(n, true, 1);
	std::vector<Matrix> g((size_t)n, Matrix((qc::index_t)2, (qc::index_t)2));
	std::vector<Matrix*> gp;
	for (auto& m : g) gp.push_back(&m);
	std::vector<cuDtype> u(4);
	Matrix layer;
	Matrix* lad = const_cast<Matrix*>(&ladder);
	for (int l = 0; l < cfg.layers; l++) {
		for (int q = 0; q < n; q++) {
			rz_ry(p[(size_t)param_index(l, q, 0)], p[(size_t)param_index(l, q, 1)], u.data());
			g[(size_t)q].from_host(u);
		}
		layer.kron(gp);            // qubit 0 is the leftmost factor
		qs.evolve({ &layer, lad }); // layer first, then the CNOT ladder
	}
	return qs.expectation(H)[0];
}

// Parameter-shift gradient: dE/dtheta_k = (E(theta + pi/2 e_k) - E(theta - pi/2 e_k)) / 2
std::vector<std::vector<dtype>> shifted_sets(const std::vector<dtype>& p) {
	std::vector<std::vector<dtype>> sets;
	for (size_t k = 0; k < p.size(); k++) {
		for (double s : { PI / 2, -PI / 2 }) {
			sets.push_back(p);
			sets.back()[k] += s;
		}
	}
	return sets;
}
std::vector<dtype> grad_from(const std::vector<dtype>& E) {
	std::vector<dtype> g(E.size() / 2);
	for (size_t k = 0; k < g.size(); k++) g[k] = (E[2 * k] - E[2 * k + 1]) / 2;
	return g;
}

// ---------------------------------------------------------------- timing
double median_seconds(const std::function<void()>& f, int min_reps = 5, double min_total = 0.5, int max_reps = 2000) {
	if (cfg.quick) { min_reps = 2; min_total = 0.05; }
	f(); // warm-up (allocator pools, thread pool, cuBLAS handles)
	std::vector<dtype> t;
	double total = 0;
	while ((int)t.size() < max_reps && ((int)t.size() < min_reps || total < min_total)) {
		auto a = std::chrono::steady_clock::now();
		f();
		auto b = std::chrono::steady_clock::now();
		double s = std::chrono::duration<double>(b - a).count();
		t.push_back(s);
		total += s;
	}
	std::sort(t.begin(), t.end());
	return t[t.size() / 2];
}

std::string fmt_time(double s) {
	char buf[64];
	if (s < 1e-3) std::snprintf(buf, sizeof buf, "%8.1f us", s * 1e6);
	else if (s < 1) std::snprintf(buf, sizeof buf, "%8.2f ms", s * 1e3);
	else std::snprintf(buf, sizeof buf, "%8.2f s ", s);
	return buf;
}

void row(const char* what, int batch, double s, int circuits) {
	std::printf("  %-46s %6d  %s  %s  %10.0f\n", what, batch, fmt_time(s).c_str(),
		fmt_time(s / circuits).c_str(), circuits / s);
}

void header(const char* title) {
	std::printf("\n%s\n  %-46s %6s  %11s  %11s  %10s\n", title, "", "batch", "time", "per circuit", "circuits/s");
}

int failures = 0;
void check(const char* what, double err, double tol) {
	bool ok = err <= tol;
	if (!ok) failures++;
	std::printf("  [%s] %-52s max |diff| = %.2e (tol %.0e)\n", ok ? " ok " : "FAIL", what, err, tol);
}
double max_diff(const std::vector<dtype>& a, const std::vector<dtype>& b) {
	double m = 0;
	for (size_t i = 0; i < a.size(); i++) m = std::max<double>(m, std::abs(a[i] - b[i]));
	return m;
}

// The same ansatz as a Circuit: weight(param_index(l, q, k)) angles; with
// `encode`, an RY angle-encoding layer of n input features comes first.
Circuit hea_circuit(bool encode) {
	Circuit c(cfg.n);
	if (encode) {
		std::vector<int> all;
		for (int q = 0; q < cfg.n; q++) all.push_back(q);
		c.angle_encoding(all, 'Y');
	}
	for (int l = 0; l < cfg.layers; l++) {
		for (int q = 0; q < cfg.n; q++) {
			c.ry(q, Circuit::weight(param_index(l, q, 0)));
			c.rz(q, Circuit::weight(param_index(l, q, 1)));
		}
		for (int q = 0; q + 1 < cfg.n; q++) c.cx(q, q + 1);
	}
	return c;
}

} // namespace

int main(int argc, char** argv) {
	for (int i = 1; i < argc; i++) {
		auto arg = [&](const char* name) { return std::strcmp(argv[i], name) == 0 && i + 1 < argc; };
		if (arg("--qubits")) cfg.n = std::atoi(argv[++i]);
		else if (arg("--layers")) cfg.layers = std::atoi(argv[++i]);
		else if (arg("--max-batch")) cfg.max_batch = std::atoi(argv[++i]);
		else if (arg("--dump")) cfg.dump = argv[++i];
		else if (std::strcmp(argv[i], "--quick") == 0) cfg.quick = true;
		else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
	}
	QC_REQUIRE(cfg.n >= 2 && cfg.n <= 30, "--qubits must be in [2, 30]");

	qc::runtime().print_info();
	const int n = cfg.n, L = cfg.layers, P = num_params();
	const int gates_sep = 2 * n * L + (n - 1) * L, gates_fused = n * L + (n - 1) * L;
	std::printf("\nPQC: %d qubits, %d layers, %d parameters, %d gates (%d with RZ*RY fused), observable: TFIM, %d terms\n",
		n, L, P, gates_sep, gates_fused, (int)tfim(n).size());

	const PauliHamiltonian H = tfim(n);
	const std::vector<dtype> p = default_params();
	const std::vector<std::vector<dtype>> one = { p };

	// ------------------------------------------------------------ forward pass
	header("1) One forward pass (state vector, one parameter set)");
	double t;
	t = median_seconds([&] { run_pqc(one, Mode::SeparateGates, H, false, false); });
	row("apply_gate, separate RY/RZ   (circuit only)", 1, t, 1);
	t = median_seconds([&] { run_pqc(one, Mode::SeparateGates, H); });
	row("apply_gate, separate RY/RZ   (+ <H>)", 1, t, 1);
	t = median_seconds([&] { run_pqc(one, Mode::PauliRotations, H); });
	row("apply_pauli_rotation         (+ <H>)", 1, t, 1);
	t = median_seconds([&] { run_pqc(one, Mode::FusedGates, H, false, false); });
	row("apply_gate, fused RZ*RY      (circuit only)", 1, t, 1);
	double t_fused1 = median_seconds([&] { run_pqc(one, Mode::FusedGates, H); });
	row("apply_gate, fused RZ*RY      (+ <H>)", 1, t_fused1, 1);
	double t_expect = median_seconds([&] { QuantumState qs(n, true, 1); qs.expectation(H); });
	row("<H> alone (19-term Pauli sum)", 1, t_expect, 1);

	double E_dense = 0;
	if (n <= 12) {
		Matrix ladder = cnot_ladder_dense(n);
		double t_dense = median_seconds([&] { E_dense = run_pqc_dense(p, ladder, H); }, 3, 0.5);
		row("dense 2^n x 2^n layer unitaries (old approach)", 1, t_dense, 1);
		std::printf("  -> matrix-free fused gates are %.0fx faster than dense layer unitaries\n", t_dense / t_fused1);
	}

	// ------------------------------------------------------------ batching
	header("2) Batched forward pass + <H> (B parameter sets in one QuantumState, fused gates)");
	std::vector<dtype> batch_rate;
	for (int B : { 1, 8, 64, 256, 1024, 4096 }) {
		if (B > cfg.max_batch) break;
		std::vector<std::vector<dtype>> sets((size_t)B, p);
		for (int b = 0; b < B; b++) sets[(size_t)b][0] += 1e-3 * b; // distinct parameter sets
		t = median_seconds([&] { run_pqc(sets, Mode::FusedGates, H); }, 3, 0.5);
		row("fused gates + <H>", B, t, B);
	}

	// ------------------------------------------------------------ gradient
	header("3) Parameter-shift gradient (2 x params circuits)");
	const auto sets = shifted_sets(p);
	const int C = (int)sets.size();
	std::vector<dtype> grad_seq, grad_batch;
	t = median_seconds([&] {
		std::vector<dtype> E;
		for (auto& s : sets) E.push_back(run_pqc({ s }, Mode::FusedGates, H)[0]);
		grad_seq = grad_from(E);
	}, 3, 0.5);
	row("sequential: one circuit at a time", 1, t, C);
	double t_seq = t;
	t = median_seconds([&] { grad_batch = grad_from(run_pqc(sets, Mode::FusedGates, H)); }, 3, 0.5);
	row("batched: all shifted circuits in one state", C, t, C);
	std::printf("  -> full gradient (%d circuits) in %s; batching is %.1fx faster than sequential\n",
		C, fmt_time(t).c_str(), t_seq / t);

	// ------------------------------------------------------------ density matrix
	header("4) Density matrix (2^n x 2^n state, one parameter set)");
	double E_rho = 0;
	if (2 * n <= 24) {
		t = median_seconds([&] { E_rho = run_pqc(one, Mode::FusedGates, H, true)[0]; }, 3, 0.5);
		row("fused gates + <H> on rho", 1, t, 1);
	}
	else std::printf("  skipped (%d qubits: rho would need %.1f GB)\n", n, std::ldexp(16.0, 2 * n) / 1e9);

	// ------------------------------------------------------------ Circuit API
	const Circuit circ = hea_circuit(false);
	const std::vector<dtype> w(p.begin(), p.end());
	header("5) Circuit API: batched forward + <H> (fused runs of rotations, one weight row per entry)");
	std::vector<dtype> E_circ;
	for (int B : { 1, 64, 1024 }) {
		if (B > cfg.max_batch) break;
		std::vector<dtype> wb;
		for (int b = 0; b < B; b++) { wb.insert(wb.end(), w.begin(), w.end()); wb[(size_t)b * P] += 1e-3 * b; }
		QuantumState init(n, true, B);
		t = median_seconds([&] { E_circ = circ.forward(init, { H }, wb); }, 3, 0.5);
		row("Circuit::forward", B, t, B);
	}

	header("6) Gradients with the Circuit API: adjoint differentiation vs the parameter-shift rule");
	Circuit::Gradient g_adj;
	std::vector<dtype> adj_over_fwd;
	{
		QuantumState init1(n, true, 1);
		double t_f = median_seconds([&] { circ.forward(init1, { H }, w); });
		double t_a = median_seconds([&] { g_adj = circ.value_and_grad(init1, H, w); });
		row("forward + <H> (B = 1)", 1, t_f, 1);
		row("value_and_grad: adjoint, all 200 derivatives", 1, t_a, 1);
		Circuit::Gradient g_ps;
		double t_p = median_seconds([&] { g_ps = circ.parameter_shift(init1, { H }, { 1.0 }, w); }, 2, 0.5);
		row("parameter_shift (400 shifted circuits, batched)", 1, t_p, 1);
		std::printf("  -> adjoint gradient = %.1f forward passes; %.0fx faster than the parameter-shift rule\n", t_a / t_f, t_p / t_a);
		check("adjoint vs Circuit::parameter_shift", max_diff(g_adj.sum_weights(), g_ps.sum_weights()), 1e-10);
	}
	header("   Training step: angle-encoded inputs (one sample per batch entry) + shared weights");
	{
		const Circuit enc = hea_circuit(true);
		for (int B : { 16, 64, 256, 1024 }) {
			if (B > cfg.max_batch) break;
			std::vector<dtype> x((size_t)B * n);
			for (size_t i = 0; i < x.size(); i++) x[i] = std::sin(0.37 * (double)i);
			QuantumState init(n, true, B);
			double t_f = median_seconds([&] { enc.forward(init, { H }, w, x); }, 3, 0.5);
			double t_a = median_seconds([&] { enc.value_and_grad(init, H, w, x); }, 3, 0.5);
			row("forward (loss only)", B, t_f, B);
			row("value_and_grad (d/dweights and d/dinputs)", B, t_a, B);
			adj_over_fwd.push_back(t_a / t_f);
		}
		if (!adj_over_fwd.empty()) {
			std::printf("  -> adjoint step / forward pass:");
			for (double r : adj_over_fwd) std::printf(" %.1fx", r);
			std::printf("\n");
		}
	}

	// ------------------------------------------------------------ measurements
	header("7) Batched measurements on the output states");
	{
		const int B = std::min(1024, cfg.max_batch);
		std::vector<dtype> wb;
		for (int b = 0; b < B; b++) { wb.insert(wb.end(), w.begin(), w.end()); wb[(size_t)b * P] += 1e-3 * b; }
		QuantumState qs(n, true, B);
		circ.run(qs, wb);
		std::vector<std::string> zs;
		for (int q = 0; q < n; q++) { std::string z((size_t)n, 'I'); z[(size_t)q] = 'Z'; zs.push_back(z); }
		t = median_seconds([&] { qs.expectation(H); }, 3, 0.5);
		row("<H> (19 terms)", B, t, B);
		std::vector<dtype> ez_a, ez_b;
		t = median_seconds([&] { ez_a = qs.expectation_z(); }, 3, 0.5);
		row("<Z_q> of every qubit (expectation_z)", B, t, B);
		t = median_seconds([&] { ez_b = qs.expectations(zs); }, 3, 0.5);
		row("the same as n Pauli strings (expectations)", B, t, B);
		check("expectation_z vs expectations of Z strings", max_diff(ez_a, ez_b), 1e-12);
		t = median_seconds([&] { qs.marginal_probabilities({ 0, 1, 2 }); }, 3, 0.5);
		row("marginal distribution of 3 qubits", B, t, B);
		t = median_seconds([&] { qs.sample(1000, {}, 7); }, 3, 0.5);
		row("1000 shots per state (sample)", B, t, B);
		QuantumState qm(qs);
		t = median_seconds([&] { qm.measure({ 0, 1 }, 7); }, 3, 0.5);
		row("projective measurement of 2 qubits (collapse)", B, t, B);
	}

	// ------------------------------------------------------------ correctness
	std::printf("\n8) Correctness\n");
	std::vector<cuDtype> psi;
	const double E_sep = run_pqc(one, Mode::SeparateGates, H)[0];
	const double E_rot = run_pqc(one, Mode::PauliRotations, H)[0];
	const double E_fus = run_pqc(one, Mode::FusedGates, H, false, true, &psi)[0];
	std::printf("  <H> = %.15f\n", E_fus);
	check("separate gates vs fused gates", std::abs(E_sep - E_fus), 1e-12);
	check("Pauli rotations vs fused gates", std::abs(E_rot - E_fus), 1e-12);
	if (n <= 12) check("dense layer unitaries vs fused gates", std::abs(E_dense - E_fus), 1e-10);
	if (2 * n <= 24) check("density matrix vs state vector", std::abs(E_rho - E_fus), 1e-10);
	double nrm = 0;
	for (auto& a : psi) nrm += a.x * a.x + a.y * a.y;
	check("state norm", std::abs(nrm - 1), 1e-12);
	check("gradient: batched vs sequential", max_diff(grad_batch, grad_seq), 1e-12);
	check("Circuit::forward vs fused gates (B = 1 entry)", std::abs(circ.forward(QuantumState(n, true, 1), { H }, w)[0] - E_fus), 1e-12);
	check("adjoint gradient vs parameter-shift gradient", max_diff(g_adj.sum_weights(), grad_batch), 1e-10);
	{
		const double hstep = 1e-4;
		double worst = 0;
		for (int k : { 0, P / 3, P - 1 }) {
			auto a = p, b = p;
			a[(size_t)k] += hstep;
			b[(size_t)k] -= hstep;
			auto E = run_pqc({ a, b }, Mode::FusedGates, H);
			worst = std::max(worst, std::abs((E[0] - E[1]) / (2 * hstep) - grad_batch[(size_t)k]));
		}
		check("gradient vs central finite differences (3 params)", worst, 1e-6);
	}

	if (!cfg.dump.empty()) {
		std::ofstream f(cfg.dump);
		f.precision(17);
		f << "qubits " << n << "\nlayers " << L << "\nenergy " << E_fus << "\ngradient";
		for (double g : grad_batch) f << ' ' << g;
		f << "\nstate";
		for (auto& a : psi) f << ' ' << a.x << ' ' << a.y;
		f << "\n";
		std::printf("  wrote %s (check with: python3 bench_pqc_reference.py %s)\n", cfg.dump.c_str(), cfg.dump.c_str());
	}

	std::printf("\n%s\n", failures == 0 ? "All checks passed." : "SOME CHECKS FAILED.");
	quit();
	return failures == 0 ? 0 : 1;
}
