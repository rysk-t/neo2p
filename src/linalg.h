// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// The few dense linear algebra steps of the denoise (suite2p's pca_denoise, pipeline.cpp) without a library
// (2026-11-14): the MKL / Accelerate builds call BLAS / LAPACK for them, the others these. Double precision,
// row-major, one thread each.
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

// R (nb x n) = U (U^T X), U nb x k, X nb x n; C is k x n scratch.
void project(const double* U, int nb, int k, const double* X, int n, double* C, double* R);

}  // namespace neo2p::la
