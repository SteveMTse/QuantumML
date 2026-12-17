// report_bench.cu -- data for the QuantumCuda accuracy / performance report.
//
// Circuit: the hardware-efficient ansatz of bench_pqc.cu (RY, RZ on every
// qubit, CNOT ladder q -> q+1, L layers, theta_k = pi sin(1.234 k + 0.5)),
// observable: transverse-field Ising H = sum Z_i Z_{i+1} + 0.7 sum X_i.
//
// For each qubit count in [--nmin, --nmax] it writes to --out DIR:
//   n<N>.txt with the timings, <H>, the final state vector (one circuit),
//   exact probabilities of qubits {0,1,2,3}, and full-register sample counts.
//
// Build (from this folder):
//   nvcc -std=c++17 -O3 -arch=native -I.. -Xcompiler "/EHsc /bigobj" report_bench.cu -lcublas -lcusolver -o report_bench.exe
//   (add -DFLOAT_COMPLEX for single precision)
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

int L = 10;
int B_BATCH = 256;
long long SHOTS = 200000;

std::vector<dtype> params(int n) {
	std::vector<dtype> p((size_t)(2 * n * L));
	for (size_t k = 0; k < p.size(); k++) p[k] = (dtype)(PI * std::sin(1.234 * (double)k + 0.5));
	return p;
}

PauliHamiltonian tfim(int n) {
	PauliHamiltonian H(n);
	for (int i = 0; i + 1 < n; i++) {
		std::string s((size_t)n, 'I');
		s[(size_t)i] = 'Z';
		s[(size_t)i + 1] = 'Z';
		H.add_term(s, 1.0);
	}
	for (int i = 0; i < n; i++) {
		std::string s((size_t)n, 'I');
		s[(size_t)i] = 'X';
		H.add_term(s, 0.7);
	}
	return H;
}

Circuit hea(int n) {
	Circuit c(n);
	for (int l = 0; l < L; l++) {
		for (int q = 0; q < n; q++) {
			c.ry(q, Circuit::weight((l * n + q) * 2));
			c.rz(q, Circuit::weight((l * n + q) * 2 + 1));
		}
		for (int q = 0; q + 1 < n; q++) c.cx(q, q + 1);
	}
	return c;
}

void sync_all() {
	auto& rt = qc::runtime();
	for (int k = 0; k < rt.num_devices(); k++) qc::device_sync(rt.device(k));
}

// median wall time (seconds) after one warm-up call
double median_seconds(const std::function<void()>& f, int min_reps = 5, double min_total = 0.3, int max_reps = 200) {
	f();
	sync_all();
	std::vector<double> t;
	double total = 0;
	while ((int)t.size() < max_reps && ((int)t.size() < min_reps || total < min_total)) {
		auto a = std::chrono::steady_clock::now();
		f();
		sync_all();
		double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
		t.push_back(s);
		total += s;
	}
	std::sort(t.begin(), t.end());
	return t[t.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
	int nmin = 10, nmax = 15;
	std::string out = ".";
	for (int i = 1; i < argc; i++) {
		auto arg = [&](const char* name) { return std::strcmp(argv[i], name) == 0 && i + 1 < argc; };
		if (arg("--nmin")) nmin = std::atoi(argv[++i]);
		else if (arg("--nmax")) nmax = std::atoi(argv[++i]);
		else if (arg("--out")) out = argv[++i];
		else if (arg("--layers")) L = std::atoi(argv[++i]);
		else if (arg("--batch")) B_BATCH = std::atoi(argv[++i]);
		else if (arg("--shots")) SHOTS = std::atoll(argv[++i]);
		else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
	}
	qc::runtime().print_info();
	const bool single = sizeof(dtype) == 4;

	for (int n = nmin; n <= nmax; n++) {
		const auto p = params(n);
		const int P = (int)p.size();
		const auto H = tfim(n);
		const Circuit circ = hea(n);
		std::vector<dtype> wb;
		for (int b = 0; b < B_BATCH; b++) {
			wb.insert(wb.end(), p.begin(), p.end());
			wb[(size_t)b * P] += (dtype)(1e-3 * b); // distinct parameter sets
		}

		QuantumState init1(n, true, 1), initB(n, true, B_BATCH);
		const double t_fwd1 = median_seconds([&] { circ.forward(init1, { H }, p); });
		const double t_fwdB = median_seconds([&] { circ.forward(initB, { H }, wb); }, 3);
		const double t_grad = median_seconds([&] { circ.value_and_grad(init1, H, p); });

		QuantumState qs(n, true, 1);
		circ.run(qs, p);
		const double t_samp = median_seconds([&] { qs.sample(SHOTS, {}, 7); }, 3);
		const double E = circ.forward(init1, { H }, p)[0];
		auto psi = qs.input_state()->to_host();
		auto marg = qs.marginal_probabilities({ 0, 1, 2, 3 });
		auto cnt = qs.counts(SHOTS, {}, 12345)[0];
		auto again = qs.counts(SHOTS, {}, 12345)[0];

		char path[1024];
		std::snprintf(path, sizeof path, "%s/n%d.txt", out.c_str(), n);
		std::ofstream f(path);
		f.precision(17);
		f << "qubits " << n << "\nlayers " << L << "\nprecision " << (single ? "single" : "double")
		  << "\nbatch " << B_BATCH << "\nshots " << SHOTS
		  << "\nt_forward1 " << t_fwd1 << "\nt_forwardB " << t_fwdB << "\nt_grad " << t_grad << "\nt_sample " << t_samp
		  << "\nenergy " << E << "\nsame_seed_same_counts " << (cnt == again ? 1 : 0) << "\nmarginal";
		for (double m : marg) f << ' ' << m;
		f << "\ncounts";
		for (auto& kv : cnt) f << ' ' << kv.first << ' ' << kv.second;
		f << "\nstate";
		for (auto& a : psi) f << ' ' << (double)a.x << ' ' << (double)a.y;
		f << "\n";
		std::printf("n=%2d  forward(B=1) %.3f ms  forward(B=%d) %.3f ms  grad %.3f ms  sample(%lld) %.3f ms  <H>=%.10f\n",
			n, t_fwd1 * 1e3, B_BATCH, t_fwdB * 1e3, t_grad * 1e3, SHOTS, t_samp * 1e3, E);
	}
	quit();
	return 0;
}
