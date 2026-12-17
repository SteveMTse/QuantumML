// train_pqc.cu -- a complete example: training a parameterized quantum circuit
// (PQC) classifier with adjoint gradients and Adam.
//
// The task: the "two moons" data set, two interleaved half circles in the
// plane, one per class. A 4-qubit circuit reads the two coordinates of a point
// (angle encoding, repeated before every layer: "data re-uploading"), and the
// class probability is p = sigmoid(a * <Z_0> + b), with a and b two classical
// parameters trained together with the circuit weights. The loss is the
// binary cross-entropy.
//
// What the example shows, step by step (see TUTORIAL.md, section 17):
//   1. a reproducible data set and a train/test split;
//   2. a Circuit whose angles are input features (Circuit::input) and
//      trainable weights (Circuit::weight);
//   3. a whole mini-batch evaluated as one batched QuantumState;
//   4. the chain rule through a classical head: dL/d<Z_0> per sample is the
//      "upstream" vector of Circuit::vjp, which returns dL/dweights in one
//      adjoint sweep;
//   5. a check of that gradient against the parameter-shift rule and against
//      finite differences of the loss;
//   6. Adam, shuffled mini-batches, accuracy on held-out data, and a picture of
//      the learned decision regions.
//
// Build (CUDA):  nvcc -std=c++17 -O2 --extended-lambda -arch=native -I $INC train_pqc.cu -lcublas -lcusolver -o train_pqc
// Build (CPU) :  g++ -std=c++17 -O2 -I $INC -x c++ train_pqc.cu -pthread -o train_pqc
// or the CMake target `train_pqc`.
// Options: --qubits N (default 4)  --layers L (3)  --epochs E (40)  --batch B (32)
//          --lr X (0.05)  --seed S (0)
// Exit code 0 when the test accuracy reaches 85%.
//
#include "quantum_state.hpp"
#include "circuit.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct Options {
	int qubits = 4, layers = 3, epochs = 40, batch = 32;
	double lr = 0.05;
	unsigned seed = 0;
};

// ------------------------------------------------------------ 1. data
struct Dataset {
	std::vector<dtype> x;   // [size x 2], row-major: one sample per row
	std::vector<int> y;      // labels 0 / 1
	int size() const { return (int)y.size(); }
};

// Two moons with Gaussian noise, rescaled to roughly [-1, 1] x [-1, 1].
Dataset make_moons(int n, double noise, std::mt19937_64& rng) {
	std::uniform_real_distribution<double> U(0, 3.14159265358979323846);
	std::normal_distribution<double> N(0, noise);
	std::bernoulli_distribution coin(0.5);
	Dataset d;
	for (int i = 0; i < n; i++) {
		const double t = U(rng);
		const int label = coin(rng) ? 1 : 0;
		double x0 = label == 0 ? std::cos(t) : 1 - std::cos(t);
		double x1 = label == 0 ? std::sin(t) : 0.5 - std::sin(t);
		x0 += N(rng);
		x1 += N(rng);
		d.x.push_back((x0 - 0.5) / 1.5);
		d.x.push_back((x1 - 0.25) / 0.75);
		d.y.push_back(label);
	}
	return d;
}

// ------------------------------------------------------------ 2. the circuit
// Every layer: RY(1.5 * x_{q mod 2}) on each qubit (data re-uploading), then
// trainable RY and RZ on each qubit, then a ring of CZ gates.
Circuit make_circuit(const Options& o) {
	Circuit c(o.qubits);
	int k = 0;
	for (int l = 0; l < o.layers; l++) {
		for (int q = 0; q < o.qubits; q++) c.ry(q, Circuit::input(q % 2, 1.5));
		for (int q = 0; q < o.qubits; q++) {
			c.ry(q, Circuit::weight(k++));
			c.rz(q, Circuit::weight(k++));
		}
		for (int q = 0; q < o.qubits; q++) c.cz(q, (q + 1) % o.qubits);
	}
	return c;
}

// ------------------------------------------------------------ 3. the model
// Parameters: the circuit weights, then the classical scale a and bias b.
struct Model {
	Circuit circuit;
	PauliHamiltonian Z0;     // the measured observable
	std::vector<dtype> w;   // circuit weights
	double a = 2.0, b = 0.0; // classical head: logit = a * <Z_0> + b
	int num_params() const { return (int)w.size() + 2; }
};

double sigmoid(double t) { return 1.0 / (1.0 + std::exp(-t)); }

// rows `idx` of the data set as a flat [B x 2] input array
std::vector<dtype> gather(const Dataset& d, const std::vector<int>& idx) {
	std::vector<dtype> x;
	for (int i : idx) { x.push_back(d.x[(size_t)(2 * i)]); x.push_back(d.x[(size_t)(2 * i + 1)]); }
	return x;
}

// <Z_0> for every sample in `idx`, as ONE batched simulation
std::vector<dtype> expect_z0(const Model& m, const Dataset& d, const std::vector<int>& idx) {
	QuantumState init(m.circuit.num_qubits(), true, (int)idx.size());   // |0...0> for each sample
	return m.circuit.forward(init, { m.Z0 }, m.w, gather(d, idx));       // [B x 1]
}

struct LossGrad {
	double loss = 0;
	std::vector<dtype> grad;   // [num_params]
};

// mean binary cross-entropy over `idx`, and its gradient
LossGrad loss_and_grad(const Model& m, const Dataset& d, const std::vector<int>& idx) {
	const int B = (int)idx.size();
	const std::vector<dtype> x = gather(d, idx);
	QuantumState init(m.circuit.num_qubits(), true, B);

	// Forward pass and the per-sample derivative of the loss with respect to
	// the circuit output: L = mean_b BCE(sigmoid(a z_b + b), y_b), so
	// dL/dz_b = (p_b - y_b) * a / B. Circuit::vjp needs this "upstream"
	// vector; it recomputes z_b on the way, so the forward pass is not wasted
	// work but is used for the loss value.
	const std::vector<dtype> z = m.circuit.forward(init, { m.Z0 }, m.w, x);
	LossGrad out;
	out.grad.assign((size_t)m.num_params(), 0.0);
	std::vector<dtype> upstream((size_t)B);
	double da = 0, db = 0;
	for (int s = 0; s < B; s++) {
		const double p = sigmoid(m.a * z[(size_t)s] + m.b);
		const int y = d.y[(size_t)idx[(size_t)s]];
		out.loss -= (y ? std::log(p + 1e-12) : std::log(1 - p + 1e-12)) / B;
		const double dlogit = (p - y) / B;   // d BCE / d logit
		upstream[(size_t)s] = dlogit * m.a;  // d L / d z_s
		da += dlogit * z[(size_t)s];
		db += dlogit;
	}
	// One adjoint sweep gives sum_s upstream_s * d z_s / d w for all weights.
	const Circuit::Gradient g = m.circuit.vjp(init, { m.Z0 }, upstream, m.w, x);
	const std::vector<dtype> gw = g.sum_weights();   // weights are shared by the batch
	std::copy(gw.begin(), gw.end(), out.grad.begin());
	out.grad[m.w.size()] = da;
	out.grad[m.w.size() + 1] = db;
	return out;
}

double accuracy(const Model& m, const Dataset& d) {
	std::vector<int> all((size_t)d.size());
	std::iota(all.begin(), all.end(), 0);
	const std::vector<dtype> z = expect_z0(m, d, all);
	int correct = 0;
	for (int i = 0; i < d.size(); i++) correct += (sigmoid(m.a * z[(size_t)i] + m.b) > 0.5) == (d.y[(size_t)i] == 1);
	return (double)correct / d.size();
}

// ------------------------------------------------------------ Adam
struct Adam {
	double lr, beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
	std::vector<dtype> m, v;
	long t = 0;
	explicit Adam(int n, double lr_) : lr(lr_), m((size_t)n, 0), v((size_t)n, 0) {}
	// returns the update to subtract from the parameters
	std::vector<dtype> step(const std::vector<dtype>& g) {
		t++;
		std::vector<dtype> d(g.size());
		for (size_t i = 0; i < g.size(); i++) {
			m[i] = beta1 * m[i] + (1 - beta1) * g[i];
			v[i] = beta2 * v[i] + (1 - beta2) * g[i] * g[i];
			const double mh = m[i] / (1 - std::pow(beta1, (double)t));
			const double vh = v[i] / (1 - std::pow(beta2, (double)t));
			d[i] = lr * mh / (std::sqrt(vh) + eps);
		}
		return d;
	}
};

void apply_update(Model& m, const std::vector<dtype>& d) {
	for (size_t k = 0; k < m.w.size(); k++) m.w[k] -= d[k];
	m.a -= d[m.w.size()];
	m.b -= d[m.w.size() + 1];
}

// ------------------------------------------------------------ 5. gradient check
// The analytic gradient against (i) the parameter-shift rule run through the
// same chain rule, and (ii) central finite differences of the loss itself.
void check_gradient(Model m, const Dataset& d, int& failures) {
	std::vector<int> idx(16);
	std::iota(idx.begin(), idx.end(), 0);
	const LossGrad lg = loss_and_grad(m, d, idx);

	// (i) parameter shift: the same upstream vector, a different method
	const int B = (int)idx.size();
	const std::vector<dtype> x = gather(d, idx);
	QuantumState init(m.circuit.num_qubits(), true, B);
	const std::vector<dtype> z = expect_z0(m, d, idx);
	std::vector<dtype> up((size_t)B);
	for (int s = 0; s < B; s++) up[(size_t)s] = (sigmoid(m.a * z[(size_t)s] + m.b) - d.y[(size_t)idx[(size_t)s]]) / B * m.a;
	const std::vector<dtype> ps = m.circuit.parameter_shift(init, { m.Z0 }, up, m.w, x).sum_weights();
	double e_ps = 0;
	for (size_t k = 0; k < ps.size(); k++) e_ps = std::max(e_ps, std::abs((double)ps[k] - (double)lg.grad[k]));

	// (ii) finite differences of the loss for a few parameters (weights and the head)
	double e_fd = 0;
	const double h = sizeof(dtype) == 4 ? 1e-2 : 1e-5;
	for (int k : { 0, 5, (int)m.w.size() - 1, (int)m.w.size(), (int)m.w.size() + 1 }) {
		Model p = m, q = m;
		std::vector<dtype> dp((size_t)m.num_params(), 0.0);
		dp[(size_t)k] = -h;   // apply_update subtracts
		apply_update(p, dp);
		dp[(size_t)k] = h;
		apply_update(q, dp);
		const double fd = (loss_and_grad(p, d, idx).loss - loss_and_grad(q, d, idx).loss) / (2 * h);
		e_fd = std::max(e_fd, std::abs(fd - (double)lg.grad[(size_t)k]));
	}
	std::printf("gradient check on 16 samples: adjoint vs parameter shift %.1e, vs finite differences %.1e\n", e_ps, e_fd);
	const bool single = sizeof(dtype) == 4;   // built with FLOAT_COMPLEX (QC_FLOAT in CMake)
	if (e_ps > (single ? 1e-4 : 1e-10) || e_fd > (single ? 2e-2 : 1e-6)) failures++;
}

// ------------------------------------------------------------ 6. decision regions
// The predicted class on a 24 x 48 grid over [-1.4, 1.4]^2, evaluated as one
// batch of 1152 states; 'o' / '+' mark the two classes, 'O' / '#' training
// points.
void draw(const Model& m, const Dataset& train) {
	const int R = 24, C = 48;
	Dataset grid;
	for (int r = 0; r < R; r++)
		for (int c = 0; c < C; c++) {
			grid.x.push_back(-1.4 + 2.8 * c / (C - 1));
			grid.x.push_back(1.4 - 2.8 * r / (R - 1));
			grid.y.push_back(0);
		}
	std::vector<int> all((size_t)grid.size());
	std::iota(all.begin(), all.end(), 0);
	const std::vector<dtype> z = expect_z0(m, grid, all);
	std::vector<std::string> pic((size_t)R, std::string((size_t)C, ' '));
	for (int i = 0; i < R * C; i++) pic[(size_t)(i / C)][(size_t)(i % C)] = sigmoid(m.a * z[(size_t)i] + m.b) > 0.5 ? '+' : '.';
	for (int i = 0; i < train.size(); i += 3) {
		const int c = (int)std::lround((train.x[(size_t)(2 * i)] + 1.4) / 2.8 * (C - 1));
		const int r = (int)std::lround((1.4 - train.x[(size_t)(2 * i + 1)]) / 2.8 * (R - 1));
		if (r >= 0 && r < R && c >= 0 && c < C) pic[(size_t)r][(size_t)c] = train.y[(size_t)i] ? '#' : 'O';
	}
	std::printf("\ndecision regions ('.' class 0, '+' class 1; training points 'O' class 0, '#' class 1):\n");
	for (auto& line : pic) std::printf("  |%s|\n", line.c_str());
}

} // namespace

int main(int argc, char** argv) {
	Options o;
	for (int i = 1; i < argc; i++) {
		auto arg = [&](const char* name) { return std::strcmp(argv[i], name) == 0 && i + 1 < argc; };
		if (arg("--qubits")) o.qubits = std::atoi(argv[++i]);
		else if (arg("--layers")) o.layers = std::atoi(argv[++i]);
		else if (arg("--epochs")) o.epochs = std::atoi(argv[++i]);
		else if (arg("--batch")) o.batch = std::atoi(argv[++i]);
		else if (arg("--lr")) o.lr = std::atof(argv[++i]);
		else if (arg("--seed")) o.seed = (unsigned)std::atoi(argv[++i]);
		else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
	}
	QC_REQUIRE(o.qubits >= 2 && o.layers >= 1 && o.batch >= 1, "train_pqc: bad options");
	qc::runtime().print_info();

	// 1. data
	std::mt19937_64 rng(o.seed);
	const Dataset train = make_moons(300, 0.1, rng), test = make_moons(200, 0.1, rng);

	// 2-3. model: small random weights, so the circuit starts close to the identity
	Model m{ make_circuit(o), PauliHamiltonian(o.qubits), {} };
	m.Z0.add_term("Z" + std::string((size_t)(o.qubits - 1), 'I'), 1.0);
	std::normal_distribution<double> init(0.0, 0.1);
	m.w.resize((size_t)m.circuit.num_weights());
	for (auto& v : m.w) v = init(rng);
	std::printf("model: %d qubits, %d layers, %d circuit weights + 2 classical, %zu operations\n",
		o.qubits, o.layers, m.circuit.num_weights(), m.circuit.size());
	std::printf("data: %d training and %d test points (two moons, noise 0.1)\n", train.size(), test.size());

	int failures = 0;
	check_gradient(m, train, failures);

	// 6. training: shuffled mini-batches, Adam
	Adam opt(m.num_params(), o.lr);
	std::vector<int> order((size_t)train.size());
	std::iota(order.begin(), order.end(), 0);
	const auto t0 = std::chrono::steady_clock::now();
	std::printf("\n%6s %10s %10s %10s\n", "epoch", "loss", "train acc", "test acc");
	for (int epoch = 1; epoch <= o.epochs; epoch++) {
		std::shuffle(order.begin(), order.end(), rng);
		double loss = 0;
		int batches = 0;
		for (int s = 0; s < train.size(); s += o.batch) {
			std::vector<int> idx(order.begin() + s, order.begin() + std::min(train.size(), s + o.batch));
			const LossGrad lg = loss_and_grad(m, train, idx);
			apply_update(m, opt.step(lg.grad));
			loss += lg.loss;
			batches++;
		}
		if (epoch == 1 || epoch % 5 == 0 || epoch == o.epochs)
			std::printf("%6d %10.4f %10.3f %10.3f\n", epoch, loss / batches, accuracy(m, train), accuracy(m, test));
	}
	const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	const double acc = accuracy(m, test);
	std::printf("\ntrained in %.2f s (%d epochs); test accuracy %.1f%%; head a = %.3f, b = %.3f\n",
		secs, o.epochs, 100 * acc, m.a, m.b);
	draw(m, train);
	if (acc < 0.85) failures++;
	std::printf("\n%s\n", failures == 0 ? "OK" : "FAILED (gradient check or accuracy below 85%)");
	return failures == 0 ? 0 : 1;
}
