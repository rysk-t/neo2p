// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

// Intel MKL's LAPACKE on macOS. Only the one routine the viewer's suite2p port calls, LAPACKE_dsyevr, is provided,
// over Accelerate's Fortran dsyevr_ (ILP64 off: lapack_int is 32-bit, as MKL's default).
// Row-major input: a symmetric matrix stored row-major with uplo 'U' is, in column-major, the same memory with
// uplo 'L'. The eigenvectors come back column-major and are transposed into the row-major Z (n x m, ldz).
#pragma once
// Accelerate's new LAPACK interface (const char* arguments), as mkl_cblas.h: without it the old CLAPACK prototypes
// (char*) are taken when this header comes first, and the call below with a const uplo does not compile.
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include "per_thread.h"
#include <Accelerate/Accelerate.h>
#include <cstddef>
#include <vector>

typedef int lapack_int;
#define LAPACK_ROW_MAJOR 101
#define LAPACK_COL_MAJOR 102

inline lapack_int LAPACKE_dsyevr(int layout, char jobz, char range, char uplo, lapack_int n, double* a, lapack_int lda,
                                 double vl, double vu, lapack_int il, lapack_int iu, double abstol, lapack_int* m,
                                 double* w, double* z, lapack_int ldz, lapack_int* isuppz) {
    if (layout != LAPACK_ROW_MAJOR) return -1;  // only the row-major call is used
    const bool vectors = jobz == 'V' || jobz == 'v';
    const char uplo_cm = (uplo == 'U' || uplo == 'u') ? 'L' : 'U';  // row-major upper == column-major lower
    const int m_want = iu - il + 1;
    NEO2P_THREAD_LOCAL(std::vector<double>, zc);
    NEO2P_THREAD_LOCAL(std::vector<double>, work);
    NEO2P_THREAD_LOCAL(std::vector<int>, iwork);
    if (vectors) zc.resize(size_t(n) * size_t(m_want));
    else if (zc.empty()) zc.resize(1);
    int n_ = n, lda_ = lda, il_ = il, iu_ = iu, ldz_ = n, m_ = 0, info = 0;
    double vl_ = vl, vu_ = vu, abstol_ = abstol;
    // Workspace query (lwork = -1), then the call; reuse thread-local scratch across blocks.
    double wq = 0;
    int iwq = 0, lwork_ = -1, liwork_ = -1;
    dsyevr_(&jobz, &range, &uplo_cm, &n_, a, &lda_, &vl_, &vu_, &il_, &iu_, &abstol_, &m_, w, zc.data(), &ldz_, isuppz,
            &wq, &lwork_, &iwq, &liwork_, &info);
    const size_t needW = size_t(wq > 1 ? wq : 1), needI = size_t(iwq > 1 ? iwq : 1);
    if (work.size() < needW) work.resize(needW);
    if (iwork.size() < needI) iwork.resize(needI);
    lwork_ = int(work.size());
    liwork_ = int(iwork.size());
    dsyevr_(&jobz, &range, &uplo_cm, &n_, a, &lda_, &vl_, &vu_, &il_, &iu_, &abstol_, &m_, w, zc.data(), &ldz_, isuppz,
            work.data(), &lwork_, iwork.data(), &liwork_, &info);
    *m = m_;
    if (vectors)
        for (lapack_int i = 0; i < n; ++i)  // row-major z: z[i * ldz + k]
            for (lapack_int k = 0; k < m_; ++k) z[size_t(i) * size_t(ldz) + size_t(k)] = zc[size_t(k) * size_t(n) + size_t(i)];
    return info;
}
