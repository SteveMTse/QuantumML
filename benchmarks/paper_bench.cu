// paper_bench.cu -- timing data for the paper (all raw samples are written,
// so that medians and interquartile ranges can be computed afterwards).
//
// Circuit: hardware-efficient ansatz of bench_pqc.cu (RY, RZ on every qubit,
// CNOT ladder, L layers, theta_k = pi sin(1.234 k + 0.5)); observable
// H = sum Z_i Z_{i+1} + 0.7 sum X_i.  Each output line is
//     <experiment> n=<n> B=<batch> L=<layers> t=<s1>,<s2>,...
// with every repetition's wall time in seconds (devices synchronized).
//
// Experiments:
//   single : one circuit + <H>, n = nmin..nmax, L = 10
//   batch  : B circuits + <H>, n in {12, 15}, B in {1, 4, ..., 1024}, L = 10
//   depth  : one circuit + <H>, n = 12, L in {1, 2, 4, ..., 64}
//   grad   : adjoint gradient of <H> w.r.t. all 2nL angles, n = nmin..nmax, L = 10
//   state  : writes the final state for n = nmin..nmax (accuracy cross-checks)
//
// Build:  nvcc -std=c++17 -O3 -arch=native -I.. -Xcompiler "/EHsc /bigobj" paper_bench.cu -lcublas -lcusolver -o paper_bench.exe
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

std::vector<dtype> params(int n, int L) {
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

Circuit hea(int n, int L) {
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

int REPS = 20;

std::vector<double> samples(const std::function<void()>& f) {
	for (int w = 0; w < 3; w++) f(); // warm-up: allocator pools, handles, caches
	sync_all();
	std::vector<double> t;
	for (int r = 0; r < REPS; r++) {
		auto a = std::chrono::steady_clock::now();
		f();
		sync_all();
		t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
	}
	return t;
}

void emit(const char* exp, int n, int B, int L, const std::vector<double>& t) {
	std::printf("%s n=%d B=%d L=%d t=", exp, n, B, L);
	for (size_t i = 0; i < t.size(); i++) std::printf("%s%.9g", i ? "," : "", t[i]);
	std::printf("\n");
	std::fflush(stdout);
}

std::vector<dtype> batch_weights(const std::vector<dtype>& p, int B) {
	std::vector<dtype> wb;
	for (int b = 0; b < B; b++) {
		wb.insert(wb.end(), p.begin(), p.end());
		wb[(size_t)b * p.size()] += (dtype)(1e-3 * b);
	}
	return wb;
}

} // namespace

int main(int argc, char** argv) {
	int nmin = 10, nmax = 15;
	std::string exps = "single,batch,depth,grad", out_state;
	for (int i = 1; i < argc; i++) {
		auto arg = [&](const char* name) { return std::strcmp(argv[i], name) == 0 && i + 1 < argc; };
		if (arg("--nmin")) nmin = std::atoi(argv[++i]);
		else if (arg("--nmax")) nmax = std::atoi(argv[++i]);
		else if (arg("--exp")) exps = argv[++i];
		else if (arg("--reps")) REPS = std::atoi(argv[++i]);
		else if (arg("--state-dir")) out_state = argv[++i];
		else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
	}
	auto want = [&](const char* e) { return ("," + exps + ",").find("," + std::string(e) + ",") != std::string::npos; };
	qc::runtime().print_info();

	if (want("single")) {
		for (int n = nmin; n <= nmax; n++) {
			const int L = 10;
			auto p = params(n, L);
			auto H = tfim(n);
			Circuit c = hea(n, L);
			QuantumState init(n, true, 1);
			emit("single", n, 1, L, samples([&] { c.forward(init, { H }, p); }));
		}
	}
	if (want("batch")) {
		for (int n : { 12, 15 }) {
			const int L = 10;
			auto p = params(n, L);
			auto H = tfim(n);
			Circuit c = hea(n, L);
			for (int B : { 1, 4, 16, 64, 256, 1024 }) {
				auto wb = batch_weights(p, B);
				QuantumState init(n, true, B);
				emit("batch", n, B, L, samples([&] { c.forward(init, { H }, wb); }));
			}
		}
	}
	if (want("depth")) {
		const int n = 12;
		auto H = tfim(n);
		for (int L : { 1, 2, 4, 8, 16, 32, 64 }) {
			auto p = params(n, L);
			Circuit c = hea(n, L);
			QuantumState init(n, true, 1);
			emit("depth", n, 1, L, samples([&] { c.forward(init, { H }, p); }));
		}
	}
	if (want("grad")) {
		for (int n = nmin; n <= nmax; n++) {
			const int L = 10;
			auto p = params(n, L);
			auto H = tfim(n);
			Circuit c = hea(n, L);
			QuantumState init(n, true, 1);
			emit("grad", n, 1, L, samples([&] { c.value_and_grad(init, H, p); }));
		}
	}
	if (want("state") && !out_state.empty()) {
		for (int n = nmin; n <= nmax; n++) {
			const int L = 10;
			auto p = params(n, L);
			Circuit c = hea(n, L);
			QuantumState qs(n, true, 1);
			c.run(qs, p);
			auto psi = qs.input_state()->to_host();
			char path[1024];
			std::snprintf(path, sizeof path, "%s/state_n%d.txt", out_state.c_str(), n);
			std::ofstream f(path);
			f.precision(17);
			for (auto& a : psi) f << (double)a.x << ' ' << (double)a.y << '\n';
		}
	}
	quit();
	return 0;
}
