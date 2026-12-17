/*
 * Runnable versions of the code in TUTORIAL.md, sections 11 to 15:
 * batched measurements, comparing states, parameterized circuits, gradients
 * and noise. Every example checks its results against values worked out by
 * hand (in the comments), and the program prints "All checks passed" at the
 * end. Sections 17 and 18 (training a PQC) are in train_pqc.cu and
 * python/examples/train_pqc.py.
 *
 * GPU : nvcc -std=c++17 -O3 -arch=sm_80 -x cu tutorial_qml.cu -lcublas -lcusolver -o tutorial_qml
 * CPU : g++  -std=c++17 -O3 -x c++ tutorial_qml.cu -pthread -o tutorial_qml
 */
#include "quantum_state.hpp"
#include "circuit.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
void check(const char* what, double err, double tol) {
	const bool ok = err <= tol;
	std::printf("  %-72s %s (error %.1e)\n", what, ok ? "ok" : "FAILED", err);
	if (!ok) g_failures++;
}
// the largest of several non-negative numbers, of mixed float / double types
template <class... T> double qmax(T... v) {
	double r = 0;
	((r = std::max(r, (double)v)), ...);
	return r;
}
double tol() { return sizeof(dtype) == 4 ? 1e-5 : 1e-12; }

Matrix gate2(cuDtype a, cuDtype b, cuDtype c, cuDtype d) {   // [[a, b], [c, d]]
	Matrix U(2, 2);
	U(0, 0, a); U(0, 1, b);
	U(1, 0, c); U(1, 1, d);
	return U;
}
const Matrix& hadamard() {
	static const dtype r = (dtype)(1 / std::sqrt(2.0));
	static const Matrix H = gate2({ r, 0 }, { r, 0 }, { r, 0 }, { -r, 0 });
	return H;
}
const Matrix& pauli_x() {
	static const Matrix X = gate2({ 0, 0 }, { 1, 0 }, { 1, 0 }, { 0, 0 });
	return X;
}
PauliHamiltonian observable(int n, const std::string& p, double c = 1.0) {
	PauliHamiltonian H(n);
	H.add_term(p, (dtype)c);
	return H;
}

// ================================================================ section 11
void example_measurements() {
	std::printf("\n=== 11. Batched measurements ===\n");
	const int n = 3, B = 4;
	QuantumState psi(n, true, B);                       // four copies of |000>
	const std::vector<dtype> th = { 0.0, 0.5, 1.0, 1.5 };
	psi.apply_pauli_rotation("YII", th);                // exp(-i th_b Y_0): cos th_b |000> + sin th_b |100>
	psi.apply_gate(pauli_x(), { 1 }, { 0 });            // CNOT 0 -> 1:      cos th_b |000> + sin th_b |110>

	// three observables for all four states: ONE pass over the batch, [B x 3]
	const std::vector<dtype> E = psi.expectations(std::vector<std::string>{ "ZII", "ZZI", "XXI" });
	double err = 0;
	for (int b = 0; b < B; b++) {
		err = qmax(err, std::abs(E[(size_t)(3 * b + 0)] - std::cos(2 * th[(size_t)b])));   // <Z_0>
		err = qmax(err, std::abs(E[(size_t)(3 * b + 1)] - 1.0));                           // <Z_0 Z_1>
		err = qmax(err, std::abs(E[(size_t)(3 * b + 2)] - std::sin(2 * th[(size_t)b])));   // <X_0 X_1>
	}
	check("expectations(): <Z0> = cos 2t, <Z0 Z1> = 1, <X0 X1> = sin 2t", err, tol());

	// <Z_q> of every qubit, [B x n]
	const std::vector<dtype> z = psi.expectation_z();
	err = 0;
	for (int b = 0; b < B; b++)
		for (int q = 0; q < n; q++) {
			const double want = q < 2 ? std::cos(2 * th[(size_t)b]) : 1.0;
			err = qmax(err, std::abs(z[(size_t)(b * n + q)] - want));
		}
	check("expectation_z(): one value per qubit and state", err, tol());

	// distribution of qubits 0 and 1, [B x 4]: P(00), P(01), P(10), P(11)
	const std::vector<dtype> pm = psi.marginal_probabilities({ 0, 1 });
	err = 0;
	for (int b = 0; b < B; b++) {
		const double c2 = std::pow(std::cos(th[(size_t)b]), 2), s2 = std::pow(std::sin(th[(size_t)b]), 2);
		err = qmax(err, std::abs(pm[(size_t)(4 * b)] - c2), std::abs(pm[(size_t)(4 * b + 3)] - s2),
			std::abs(pm[(size_t)(4 * b + 1)]) + std::abs(pm[(size_t)(4 * b + 2)]));
	}
	check("marginal_probabilities({0, 1})", err, tol());

	// shots: 4000 samples of qubit 0 per state, [B x 4000], sorted per state
	const index_t shots = 4000;
	const std::vector<index_t> s = psi.sample(shots, { 0 }, /*seed=*/7);
	err = 0;
	for (int b = 0; b < B; b++) {
		index_t ones = 0;
		for (index_t k = 0; k < shots; k++) ones += s[(size_t)(b * shots + k)];
		err = qmax(err, std::abs((double)ones / shots - std::pow(std::sin(th[(size_t)b]), 2)));
	}
	check("sample(): frequency of outcome 1 matches sin^2 t (4000 shots)", err, 0.03);

	// histogram of all qubits: basis index (qubit 0 = most significant bit) -> count
	const std::vector<std::map<index_t, index_t>> hist = psi.counts(1000, {}, 7);
	bool only_000_110 = true;
	for (auto& h : hist)
		for (auto& kv : h) only_000_110 = only_000_110 && (kv.first == 0 || kv.first == 6);
	check("counts(): only |000> (index 0) and |110> (index 6) occur", only_000_110 ? 0 : 1, 0);
	std::printf("  state 2 (t = 1.0): |000> x %lld, |110> x %lld\n",
		(long long)(hist[2].count(0) ? hist[2].at(0) : 0), (long long)(hist[2].count(6) ? hist[2].at(6) : 0));

	// projective measurement: one random outcome per state, states collapse
	QuantumState m(psi);
	const std::vector<index_t> out = m.measure({ 0 }, /*seed=*/11);
	const std::vector<dtype> z1 = m.expectation("IZI");   // qubit 1 is now known: <Z_1> = 1 - 2 * outcome
	err = 0;
	for (int b = 0; b < B; b++) err = qmax(err, std::abs(z1[(size_t)b] - (1.0 - 2.0 * (double)out[(size_t)b])));
	check("measure(): the CNOT partner agrees with every outcome", err, tol());

	// classical feed-forward: flip qubit 1 back to |0> where the outcome was 1,
	// with one batched gate (entry b of the gate acts on state b)
	Matrix fix(B, 2, 2);
	for (int b = 0; b < B; b++) {
		const bool flip = out[(size_t)b] == 1;
		fix(b, 0, 0, cuDtype{ flip ? (dtype)0 : (dtype)1, 0 });
		fix(b, 0, 1, cuDtype{ flip ? (dtype)1 : (dtype)0, 0 });
		fix(b, 1, 0, cuDtype{ flip ? (dtype)1 : (dtype)0, 0 });
		fix(b, 1, 1, cuDtype{ flip ? (dtype)0 : (dtype)1, 0 });
	}
	m.apply_gate(fix, { 1 });
	err = 0;
	for (dtype v : m.expectation("IZI")) err = qmax(err, std::abs(v - 1.0));
	check("feed-forward: a per-state correction leaves qubit 1 in |0>", err, tol());

	// post-selection: keep only the branch where qubit 0 is 1
	QuantumState ps(psi);
	const std::vector<dtype> p1 = ps.project({ 0 }, std::vector<index_t>(B, 1));
	err = 0;
	for (int b = 0; b < B; b++) err = qmax(err, std::abs(p1[(size_t)b] - std::pow(std::sin(th[(size_t)b]), 2)));
	check("project(): returns P(outcome) = sin^2 t (0 for t = 0)", err, tol());
}

// ================================================================ section 12
void example_comparing_states() {
	std::printf("\n=== 12. Comparing states and quantum information ===\n");
	const std::vector<dtype> t = { 0.0, 0.4, 0.8 };
	QuantumState a(2, true, 3);
	a.apply_pauli_rotation("YI", t);       // a_b = cos t_b |00> + sin t_b |10>
	QuantumState zero(2);                  // |00>, batch 1: broadcast against a

	const std::vector<cuDtype> ov = a.overlap(zero);         // <a_b|00> = cos t_b
	const std::vector<dtype> F = a.fidelity(zero);           // cos^2 t_b
	const std::vector<dtype> D = a.trace_distance(zero);     // sqrt(1 - F) = |sin t_b| for pure states
	double err = 0;
	for (int b = 0; b < 3; b++) {
		const double c = std::cos(t[(size_t)b]), s = std::sin(t[(size_t)b]);
		err = qmax(err, std::abs(ov[(size_t)b].x - c), std::abs(ov[(size_t)b].y), std::abs(F[(size_t)b] - c * c),
			std::abs(D[(size_t)b] - std::abs(s)));
	}
	check("overlap / fidelity / trace_distance against |00>", err, 1e-6);

	// all pairs at once, row-major [3 x 3]
	const std::vector<cuDtype> G = QuantumState::gram_matrix(a, a);   // <a_i|a_j> = cos(t_i - t_j)
	const std::vector<dtype> K = QuantumState::kernel_matrix(a, a);   // |<a_i|a_j>|^2
	err = 0;
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++) {
			const double c = std::cos(t[(size_t)i] - t[(size_t)j]);
			err = qmax(err, std::abs(G[(size_t)(3 * i + j)].x - c), std::abs(K[(size_t)(3 * i + j)] - c * c));
		}
	check("gram_matrix / kernel_matrix", err, tol());

	// a Bell state: each qubit alone is maximally mixed
	QuantumState bell(2);
	bell.apply_gate(hadamard(), { 0 });
	bell.apply_gate(pauli_x(), { 1 }, { 0 });
	QuantumState rho0 = bell.partial_trace({ 0 });            // 1-qubit density matrix I/2
	const std::vector<cuDtype> r = bell.reduced_density_matrices({ 1 });   // the same, on the host: [1][2 x 2]
	err = qmax(std::abs(r[0].x - 0.5), std::abs(r[3].x - 0.5), std::abs(r[1].x) + std::abs(r[2].x));
	err = qmax(err, std::abs(rho0.purity()[0] - 0.5));                 // tr(rho^2) = 1/2
	err = qmax(err, std::abs(rho0.von_neumann_entropy()[0] - 1.0));    // 1 bit
	err = qmax(err, std::abs(rho0.renyi_entropy(2)[0] - 1.0));         // -log2 tr(rho^2) = 1
	err = qmax(err, std::abs(bell.entanglement_entropy({ 0 })[0] - 1.0));
	err = qmax(err, std::abs(bell.purity()[0] - 1.0));                 // the whole state is pure
	check("partial trace, purity and entropies of a Bell state", err, 1e-6);
}

// ================================================================ section 13
void example_circuits() {
	std::printf("\n=== 13. Parameterized circuits ===\n");
	// --- building
	Circuit c(3);
	c.h(0).cx(0, 1).rz(2, 0.3);                    // fixed gates; 0.3 is a fixed angle
	c.ry(0, Circuit::weight(0));                   // angle w[0]
	c.rx(1, Circuit::weight(1, 2.0, 0.1));         // angle 2 * w[1] + 0.1
	c.ry(2, Circuit::input(0));                    // angle x[b][0], one per sample
	c.angle_encoding({ 0, 1, 2 }, 'Z', /*first_input=*/1, /*scale=*/0.5);   // RZ(0.5 x[b][1 + k]) on qubit k
	c.crz(0, 2, Circuit::weight(2));               // controlled rotation
	c.rzz(1, 2, Circuit::weight(3));               // exp(-i w[3]/2 Z1 Z2)
	c.pauli_rotation("XYZ", Circuit::weight(4));   // exp(-i w[4]/2 X0 Y1 Z2)
	std::printf("  %zu operations, %d weights, %d inputs\n", c.size(), c.num_weights(), c.num_inputs());
	check("num_weights() = 5 and num_inputs() = 4", std::abs(c.num_weights() - 5) + std::abs(c.num_inputs() - 4), 0);

	// --- running a batch: shared weights, one input row per sample
	const int B = 4;
	const std::vector<dtype> w = { 0.1, 0.2, 0.3, 0.4, 0.5 };
	std::vector<dtype> x((size_t)(B * c.num_inputs()));
	for (size_t i = 0; i < x.size(); i++) x[i] = (dtype)(0.1 * (double)i);
	QuantumState psi(3, true, B);                  // B copies of |000>
	c.run(psi, w, x);                              // in place
	const std::vector<PauliHamiltonian> obs = { observable(3, "ZII"), observable(3, "IXI") };
	const std::vector<dtype> vals = c.forward(QuantumState(3, true, B), obs, w, x);   // [B x 2], init untouched
	const std::vector<dtype> direct = psi.expectations(obs);
	double err = 0;
	for (size_t i = 0; i < vals.size(); i++) err = qmax(err, std::abs(vals[i] - direct[i]));
	check("forward() = run() + expectations()", err, tol());

	// --- per-sample weights: one row of num_weights values per batch entry
	std::vector<dtype> wb((size_t)(B * c.num_weights()));
	for (int b = 0; b < B; b++)
		for (int k = 0; k < c.num_weights(); k++) wb[(size_t)(b * c.num_weights() + k)] = w[(size_t)k];
	const std::vector<dtype> vals_b = c.forward(QuantumState(3, true, B), obs, wb, x);
	err = 0;
	for (size_t i = 0; i < vals.size(); i++) err = qmax(err, std::abs(vals[i] - vals_b[i]));
	check("per-sample weight rows equal to the shared row give the same result", err, tol());

	// --- the angle convention: Circuit::ry(theta) = exp(-i theta/2 Y), while
	// QuantumState::apply_pauli_rotation(P, a) = exp(-i a P)
	Circuit bell(2);
	bell.ry(0, Circuit::weight(0)).cx(0, 1);
	QuantumState s1(2), s2(2);
	bell.run(s1, { 1.2 });
	s2.apply_pauli_rotation("YI", 0.6);
	s2.apply_gate(pauli_x(), { 1 }, { 0 });
	check("ry(theta) equals apply_pauli_rotation(\"Y\", theta / 2)", std::abs(s1.fidelity(s2)[0] - 1.0), 1e-6);

	// --- a quantum kernel: encode 6 points, then all pairwise state overlaps
	Circuit enc(2);
	enc.angle_encoding({ 0, 1 }, 'Y').cz(0, 1).angle_encoding({ 0, 1 }, 'X');   // re-upload the same 2 features
	const std::vector<dtype> pts = { 0.1, 0.2, 0.5, -0.3, 1.0, 0.9, -0.7, 0.4, 0.0, 0.0, 2.0, -1.5 };   // 6 x 2
	QuantumState S(2, true, 6);
	enc.run(S, {}, pts);
	const std::vector<dtype> Kx = QuantumState::kernel_matrix(S, S);   // 6 x 6, for an SVM or kernel ridge regression
	err = 0;
	for (int i = 0; i < 6; i++) {
		err = qmax(err, std::abs(Kx[(size_t)(7 * i)] - 1.0));        // K[i][i] = 1
		for (int j = 0; j < 6; j++) err = qmax(err, std::abs(Kx[(size_t)(6 * i + j)] - Kx[(size_t)(6 * j + i)]));
	}
	check("quantum kernel matrix: unit diagonal, symmetric", err, tol());
}

// ================================================================ section 14
void example_gradients() {
	std::printf("\n=== 14. Gradients ===\n");
	// <Z_0> = cos(x + w0) and <Z_1> = cos(x + w0) cos(w1) for this circuit
	Circuit c(2);
	c.ry(0, Circuit::input(0)).ry(0, Circuit::weight(0)).ry(1, Circuit::weight(1)).cx(0, 1);
	const int B = 3;
	const std::vector<dtype> w = { 0.3, -0.8 };
	const std::vector<dtype> x = { 0.0, 0.5, 1.0 };    // one feature per sample
	const QuantumState init(2, true, B);

	// one observable: values and gradients of every sample
	const Circuit::Gradient g = c.value_and_grad(init, observable(2, "IZ"), w, x);
	double err = 0;
	for (int b = 0; b < B; b++) {
		const double a = (double)x[(size_t)b] + w[0];
		err = qmax(err, std::abs(g.values[(size_t)b] - std::cos(a) * std::cos(w[1])));
		err = qmax(err, std::abs(g.d_weights[(size_t)(2 * b + 0)] + std::sin(a) * std::cos(w[1])));   // d/dw0
		err = qmax(err, std::abs(g.d_weights[(size_t)(2 * b + 1)] + std::cos(a) * std::sin(w[1])));   // d/dw1
		err = qmax(err, std::abs(g.d_inputs[(size_t)b] + std::sin(a) * std::cos(w[1])));              // d/dx
	}
	check("value_and_grad(): values, d/dweights and d/dinputs per sample", err, tol());

	// a loss over several observables: L = sum_b (<Z_0>_b + 2 <Z_1>_b - y_b)^2
	// dL/d<O_k>_b is the "upstream" vector; vjp() returns dL/dw in one sweep
	const std::vector<PauliHamiltonian> obs = { observable(2, "ZI"), observable(2, "IZ") };
	const std::vector<dtype> y = { 0.5, 0.0, -0.5 };
	const std::vector<dtype> v = c.forward(init, obs, w, x);   // [B x 2]
	std::vector<dtype> up((size_t)(2 * B));
	for (int b = 0; b < B; b++) {
		const double r = v[(size_t)(2 * b)] + 2 * v[(size_t)(2 * b + 1)] - y[(size_t)b];
		up[(size_t)(2 * b)] = (dtype)(2 * r);          // dL/d<Z_0>_b
		up[(size_t)(2 * b + 1)] = (dtype)(4 * r);      // dL/d<Z_1>_b
	}
	const Circuit::Gradient gv = c.vjp(init, obs, up, w, x);
	const Circuit::Gradient gp = c.parameter_shift(init, obs, up, w, x);
	const std::vector<dtype> dw = gv.sum_weights(), dwp = gp.sum_weights();   // shared weights: sum over the batch
	err = 0;
	double fd_err = 0;
	for (int k = 0; k < 2; k++) {
		err = qmax(err, std::abs(dw[(size_t)k] - dwp[(size_t)k]));
		// finite differences of L
		auto L = [&](double dk) {
			std::vector<dtype> ww = w;
			ww[(size_t)k] += (dtype)dk;
			const std::vector<dtype> vv = c.forward(init, obs, ww, x);
			double s = 0;
			for (int b = 0; b < B; b++) s += std::pow(vv[(size_t)(2 * b)] + 2 * vv[(size_t)(2 * b + 1)] - y[(size_t)b], 2);
			return s;
		};
		const double h = sizeof(dtype) == 4 ? 1e-2 : 1e-6;
		fd_err = qmax(fd_err, std::abs((L(h) - L(-h)) / (2 * h) - dw[(size_t)k]));
	}
	check("vjp() (adjoint) = parameter_shift()", err, tol());
	check("vjp() = finite differences of the loss", fd_err, sizeof(dtype) == 4 ? 2e-2 : 1e-7);

	// density matrices without noise: the adjoint method works too
	const Circuit::Gradient gd = c.value_and_grad(QuantumState(2, false, B), observable(2, "IZ"), w, x);
	err = 0;
	for (size_t i = 0; i < gd.d_weights.size(); i++) err = qmax(err, std::abs(gd.d_weights[i] - g.d_weights[i]));
	check("adjoint gradient on density matrices = on state vectors", err, tol());
}

// ================================================================ section 15
void example_noise() {
	std::printf("\n=== 15. Noise ===\n");
	const double theta = 1.1, gamma = 0.3, p = 0.2;
	Circuit c(1);
	c.ry(0, Circuit::weight(0)).amplitude_damping(0, gamma);
	// exact: <Z> = 1 - 2 (1 - gamma) sin^2(theta/2)
	const double exact = 1 - 2 * (1 - gamma) * std::pow(std::sin(theta / 2), 2);

	// density matrices: the channel is applied exactly
	const std::vector<dtype> zd = c.forward(QuantumState(1, false, 1), { observable(1, "Z") }, { (dtype)theta });
	check("amplitude damping on a density matrix: exact <Z>", std::abs(zd[0] - exact), tol());

	// state vectors: quantum trajectories; average many batch entries
	const int T = 20000;
	c.set_seed(5);                                  // reproducible draws
	const std::vector<dtype> zt = c.forward(QuantumState(1, true, T), { observable(1, "Z") }, { (dtype)theta });
	double mean = 0;
	for (dtype v : zt) mean += v / T;
	check("the same with 20000 trajectories (statistical error ~0.01)", std::abs(mean - exact), 0.03);

	// a channel from your own Kraus operators: bit flip with probability p
	const dtype a = (dtype)std::sqrt(1 - p), b = (dtype)std::sqrt(p);
	Circuit k(1);
	k.kraus({ gate2({ a, 0 }, { 0, 0 }, { 0, 0 }, { a, 0 }), gate2({ 0, 0 }, { b, 0 }, { b, 0 }, { 0, 0 }) }, { 0 });
	Circuit bf(1);
	bf.bit_flip(0, (dtype)p);
	const std::vector<dtype> zk = k.forward(QuantumState(1, false), { observable(1, "Z") });
	const std::vector<dtype> zb = bf.forward(QuantumState(1, false), { observable(1, "Z") });
	check("kraus({sqrt(1-p) I, sqrt(p) X}) = bit_flip(p): <Z> = 1 - 2p", std::abs(zk[0] - zb[0]) + std::abs(zk[0] - (1 - 2 * p)), tol());

	// gradients of a noisy circuit: the parameter-shift rule on density matrices
	const Circuit::Gradient g = c.parameter_shift(QuantumState(1, false), { observable(1, "Z") }, { 1 }, { (dtype)theta });
	check("parameter shift through the channel: d<Z>/dtheta = -(1 - gamma) sin theta",
		std::abs(g.d_weights[0] + (1 - gamma) * std::sin(theta)), tol());
}

} // namespace

int main() {
	qc::runtime().print_info();
	example_measurements();
	example_comparing_states();
	example_circuits();
	example_gradients();
	example_noise();
	std::printf("\n%s\n", g_failures == 0 ? "All checks passed" : "SOME CHECKS FAILED");
	return g_failures == 0 ? 0 : 1;
}
