/*
 * Runnable versions of the code shown in TUTORIAL.md.
 *
 * GPU : nvcc -std=c++17 -O3 -arch=sm_80 -x cu tutorial_examples.cu -lcublas -lcusolver -o tutorial
 * CPU : g++  -std=c++17 -O3 -x c++ tutorial_examples.cu -pthread -o tutorial
 */
#include "matrix.hpp"
#include "quantum_state.hpp"

using std::cout;
using std::endl;

// ---------------------------------------------------------------- section 3
void example_matrix_basics() {
	cout << "\n=== Matrix basics ===\n";
	Matrix A(2, 2);                      // 2 x 2, zero-filled
	A(0, 0, cuDtype{ 1, 0 });            // set elements
	A(0, 1, cuDtype{ 2, 0 });
	A(1, 0, cuDtype{ 3, 0 });
	A(1, 1, cuDtype{ 4, 0 });

	Matrix B(2, 2, cuDtype{ 1, 1 });     // every entry = 1 + i
	Matrix Bt(3, 2, 2);                  // batch of three 2 x 2 matrices
	Bt.identity();

	cuDtype a01 = A.at(0, 1);            // read one element
	cout << "A(0,1) = " << a01.x << " + " << a01.y << "i\n";
	cout << "shape of Bt: (" << Bt.batch() << ", " << Bt.rows() << ", " << Bt.cols() << ")\n";

	std::vector<cuDtype> h = A.to_host(); // column-major copy
	cout << "A as column-major list: ";
	for (auto& v : h) cout << v.x << " ";
	cout << "\n";
	cout << A;
}

// ---------------------------------------------------------------- section 4
void example_broadcasting() {
	cout << "\n=== Broadcasting ===\n";
	Matrix col(1, 3, 1);                 // shape (1, 3, 1)
	Matrix row(1, 1, 4);                 // shape (1, 1, 4)
	for (int i = 0; i < 3; i++) col(i, 0, cuDtype{ (dtype)i, 0 });
	for (int j = 0; j < 4; j++) row(0, j, cuDtype{ (dtype)(10 * j), 0 });

	Matrix grid = col + row;             // (1, 3, 4): grid(i, j) = i + 10 j
	cout << "grid(2, 3) = " << grid.at(2, 3).x << "\n";

	Matrix batch(5, 3, 4, cuDtype{ 1, 0 });
	Matrix scaled = batch * grid;        // (5,3,4) * (1,3,4) -> (5,3,4)
	Matrix shifted = scaled - cuDtype{ 1, 0 }; // scalar broadcast
	cout << "shifted(4, 2, 3) = " << shifted.at(4, 2, 3).x << "\n";

	scaled += grid;                      // in-place, broadcast
	scaled *= cuDtype{ 0.5, 0 };
	cout << "scaled(0, 1, 1) = " << scaled.at(0, 1, 1).x << "\n";
}

// ---------------------------------------------------------------- section 5
void example_linear_algebra() {
	cout << "\n=== Linear algebra ===\n";
	Matrix U(64, 32, 32);                // a batch of 64 random 32x32 matrices
	U.random(-1, 1, 42);
	Matrix v(32, 1);
	v.random(0, 1, 7);

	Matrix Uv = U & v;                   // batched product, v broadcast: (64, 32, 1)
	Matrix UH = adjoint(U);              // conjugate transpose (batched)
	Matrix G = UH & U;                   // (64, 32, 32)

	Matrix lazy;
	lazy.fast_transpose(U);              // no copy: just a flag read by the next product
	Matrix G2 = lazy & U;
	cout << "lazy adjoint error: " << (G - G2).max_abs() << "\n";

	Matrix chain;
	chain.matmul({ &U, &U, &U, &v });    // evaluated as U*(U*(U*v)): optimal order
	cout << "chain shape: (" << chain.batch() << ", " << chain.rows() << ", " << chain.cols() << ")\n";

	Matrix X;
	X.solve(U, Uv);                      // solves U_b X_b = (U v)_b for every b
	cout << "solve error: " << (X - v).max_abs() << "\n";

	Matrix I2(2, 2), Z(2, 2);
	I2.identity();
	Z(0, 0, ONE);
	Z(1, 1, cuDtype{ -1, 0 });
	Matrix ZIZ;
	ZIZ.kron({ &Z, &I2, &Z });           // 8 x 8
	cout << "trace(Z x I x Z) = " << ZIZ.trace()[0].x << "\n";

	auto n1 = U.norm1();                 // one value per batch entry
	auto nf = U.norm_fro();
	cout << "||U_0||_1 = " << n1[0] << ", ||U_0||_F = " << nf[0] << "\n";

	Matrix H = G;                        // Hermitian
	Matrix w, V;
	H.eigh(w, V);                        // eigenvalues (64, 32, 1), eigenvectors (64, 32, 32)
	cout << "smallest eigenvalue of G_0: " << w.at(0, 0, 0).x << "\n";
}

// ---------------------------------------------------------------- section 6
void example_exponentials() {
	cout << "\n=== Matrix exponentials ===\n";
	const int n = 6;
	PauliHamiltonian Hp(n);
	for (int q = 0; q + 1 < n; q++) {
		std::string zz(n, 'I'), x(n, 'I');
		zz[q] = 'Z'; zz[q + 1] = 'Z'; x[q] = 'X';
		Hp.add_term(zz, 1.0);
		Hp.add_term(x, 0.7);
	}
	Matrix H = Hp.to_matrix();            // 64 x 64 dense Hamiltonian

	Matrix U1 = H, U2 = H;
	U1.matrix_exp(cuDtype{ 0, -1 });      // exp(-iH) via eigen-decomposition (H Hermitian)
	U2.fast_matrix_exp(cuDtype{ 0, -1 }); // exp(-iH) via scaling & squaring Pade
	cout << "eigen vs Pade: " << (U1 - U2).max_abs() << "\n";

	Matrix psi(64, 1);
	psi(0, 0, ONE);
	Matrix out;
	out.expm_multiply(H, cuDtype{ 0, -1 }, psi); // exp(-iH) psi without forming exp(-iH)
	cout << "expm_multiply vs dense: " << (out - (U2 & psi)).max_abs() << "\n";

	Matrix batchH(16, 64, 64);            // 16 Hamiltonians H * s_b
	for (int b = 0; b < 16; b++) batchH.set_batch(b, H * cuDtype{ 0.1 * b, 0 });
	batchH.fast_matrix_exp(cuDtype{ 0, -1 }); // 16 exponentials in one call
	cout << "batched expm shape: (" << batchH.batch() << ", " << batchH.rows() << ", " << batchH.cols() << ")\n";
}

// ---------------------------------------------------------------- section 7
void example_quantum_state() {
	cout << "\n=== QuantumState ===\n";
	const int n = 24;                     // 2^24 amplitudes = 256 MiB
	QuantumState psi(n);                  // |00...0>

	Matrix H(2, 2, cuDtype{ 1 / std::sqrt(2.0), 0 });
	H(1, 1, cuDtype{ -1 / std::sqrt(2.0), 0 });
	Matrix X(2, 2);
	X(0, 1, ONE);
	X(1, 0, ONE);

	psi.apply_gate(H, { 0 });             // Hadamard on qubit 0
	for (int q = 1; q < n; q++) psi.apply_gate(X, { q }, { q - 1 }); // CNOT chain -> GHZ state

	std::string zz(n, 'I');
	zz[0] = 'Z';
	zz[n - 1] = 'Z';
	cout << "GHZ <Z_0 Z_" << n - 1 << "> = " << psi.expectation(zz)[0] << "\n";
	cout << "P(|0...0>) = " << std::norm(std::complex<double>(psi.amplitude(0, 0).x, psi.amplitude(0, 0).y)) << "\n";

	psi.apply_pauli_rotation(std::string(n, 'X'), 0.3); // exp(-0.3 i X...X)

	PauliHamiltonian Hising(n);
	for (int q = 0; q + 1 < n; q++) {
		std::string t(n, 'I');
		t[q] = 'Z'; t[q + 1] = 'Z';
		Hising.add_term(t, 1.0);
		std::string x(n, 'I');
		x[q] = 'X';
		Hising.add_term(x, 0.5);
	}
	psi.evolve_hamiltonian(Hising, 0.2);  // exp(-0.2 i H) |psi>, matrix-free
	cout << "<H> = " << psi.expectation(Hising)[0] << ", norm = " << psi.norms()[0] << "\n";
}

void example_batched_states() {
	cout << "\n=== Batches of states / density matrices ===\n";
	const int n = 10;
	QuantumState states(n, true, 8);      // 8 independent 10-qubit states
	Matrix Ry(8, 2, 2);                   // a different 1-qubit gate per state
	for (int b = 0; b < 8; b++) {
		double t = 0.2 * b;
		Ry(b, 0, 0, cuDtype{ std::cos(t), 0 });
		Ry(b, 0, 1, cuDtype{ -std::sin(t), 0 });
		Ry(b, 1, 0, cuDtype{ std::sin(t), 0 });
		Ry(b, 1, 1, cuDtype{ std::cos(t), 0 });
	}
	states.apply_gate(Ry, { 3 });         // gate b acts on state b
	std::string z3(n, 'I');
	z3[3] = 'Z';
	auto ez = states.expectation(z3);     // one value per state: cos(0.4 b)
	cout << "<Z_3> per state:";
	for (double e : ez) cout << " " << e;
	cout << "\n";

	QuantumState rho(4, false);           // density matrix |0000><0000|
	Matrix Hd(2, 2, cuDtype{ 1 / std::sqrt(2.0), 0 });
	Hd(1, 1, cuDtype{ -1 / std::sqrt(2.0), 0 });
	rho.apply_gate(Hd, { 0 });            // rho -> H rho H^dagger
	cout << "density <X_0> = " << rho.expectation("XIII")[0] << "\n";
}

void example_dense_state_api() {
	cout << "\n=== Dense (original) API ===\n";
	const int n = 4;
	const index_t N = 1 << n;
	QuantumState state(n);
	Matrix G = Matrix::pauli("XXII") + Matrix::pauli("IZZI");
	Matrix U = G;
	U.matrix_exp(cuDtype{ 0, -0.5 });     // U = exp(-0.5 i G)
	state.evolve({ &U });                 // |psi> <- U |psi>
	Matrix O(N, N);
	O(0, 0, ONE);                         // projector |0000><0000|
	cout << "<O> = " << state.expectedValue(&O) << "\n";
}

int main() {
	initialize();
	example_matrix_basics();
	example_broadcasting();
	example_linear_algebra();
	example_exponentials();
	example_quantum_state();
	example_batched_states();
	example_dense_state_api();
	quit();
	return 0;
}
