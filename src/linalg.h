// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Dense linear algebra for PCA denoising and ROI clustering without BLAS / LAPACK.
// Double precision, row-major, one thread each.
#pragma once

#include <atomic>

namespace neo2p::la {

// G (nb x nb, both triangles) = X X^T, X nb x n.
void gram(const double* X, int nb, int n, double* G);

// The eigenvectors of the k largest eigenvalues of the symmetric A (nb x nb, both triangles; overwritten), as the
// columns of U (nb x k), their eigenvalues in w (k), both in ascending order as LAPACK's dsyevr (range 'I',
// nb - k + 1 .. nb) gives them. Householder tridiagonalisation, bisection by Sturm counts, inverse iteration
// (reorthogonalised within clusters, as LAPACK's dstein), the reflectors applied back. Returns how many (k).
// cancel (may be null): looked at in the tridiagonalisation's steps; set, it returns 0.
int topEigen(double* A, int nb, int k, double* U, double* w, const std::atomic<bool>* cancel = nullptr);

// out (rows x cols) = op(A) B, with op(A) rows x inner and B inner x cols.
// A is stored as inner x rows when transposeA is true. Output must not alias either input.
void multiply(const double* A, const double* B, double* out, int rows, int inner, int cols, bool transposeA);

// R (nb x n) = U (U^T X), U nb x k, X nb x n; C is k x n scratch.
void project(const double* U, int nb, int k, const double* X, int n, double* C, double* R);

}  // namespace neo2p::la
