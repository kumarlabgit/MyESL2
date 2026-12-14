#pragma once

// Port of /claude/MyESL/src/eppVector.c — per-group wrapper that applies
// epp() to each group slice of v. Used by gl_logisticr's proximal step.

#include <armadillo>
#include <cstdlib>
#include <cstring>
#include "epph.hpp"

// Phase A arma-returning version (matches MyESL source semantics).
static inline arma::vec eppVector(arma::vec& v_in, const arma::uvec& ind, int k, int n,
                                  arma::vec rho, double p) {
    double *x;
    x = (double*) std::malloc(n*sizeof(double));
    double* v = v_in.memptr();
    int i, *iter_step;
    double c0, c;
    double *px, *pv;

    iter_step=(int *)std::malloc(sizeof(int)*2);

    c0=0;
    for(i=0; i<k; i++){

        px=x+(int)ind[i];
        pv=v+(int)ind[i];

        gl_logr_epph::epp(px, &c, iter_step, pv, (int)(ind[i+1]-ind[i]), rho[i], p, c0);
    }
    arma::vec x_vec(&x[0], n);
    std::free(x);
    std::free(iter_step);
    return x_vec;
}

// In-place overloads used by gl_logisticr's proximal step.
//
// ind has k+1 elements: group i is [ind[i], ind[i+1]). The groups must be
// ordered and disjoint (ind non-decreasing) and cover [0, n); the callers
// check this when they build ind. x may alias v (both solvers pass the trial
// point in x and get the projection back in place): each group's v segment
// is copied into `scratch` before epp() writes the same x segment, and no
// other group reads that segment.
//
// epp() never reads x before writing it (epp1/epp2 only write it, eppO zeroes
// it first, eplb fills it from v before any read) and never reads c or
// iter_step, and c0 is always 0. So every group's result depends only on its
// v segment, rho[i] and p, and splitting the work per group gives the same
// values as running epp() over whole-vector buffers. epp() may modify its v
// argument (eppO flips signs and normally restores them), which now lands in
// the scratch copy instead of the caller's buffer.
//
// Empty groups are skipped. They own no elements, but eplb (q >= 1e6) still
// writes x[0] from v[0] when n == 0: with x aliasing v that stray write would
// clobber the next group's input, and for a trailing empty group it ran past
// the end of x. Before aliasing, the next group always overwrote it, so
// skipping gives the same values.

// Largest group length in ind; sizes the scratch buffers below.
static inline int eppVector_max_group_len(const int* ind, int k) {
    int max_len = 0;
    for (int i = 0; i < k; i++) {
        int len = ind[i+1] - ind[i];
        if (len > max_len) max_len = len;
    }
    return max_len;
}

// Double overload. scratch must hold eppVector_max_group_len(ind, k) doubles.
static inline void eppVector_inplace(double* x, const double* v, const int* ind,
                                     int k, const double* rho, double p,
                                     double* scratch) {
    int iter_step[2] = {0, 0};
    double c = 0;
    double c0 = 0;
    for (int i = 0; i < k; i++) {
        int start = ind[i];
        int len = ind[i+1] - start;
        if (len <= 0) continue;
        std::memcpy(scratch, v + start, static_cast<size_t>(len) * sizeof(double));
        gl_logr_epph::epp(x + start, &c, iter_step, scratch, len, rho[i], p, c0);
    }
}

// Float overload. epp() is double-only, so each group's v segment is widened
// into a group-sized double buffer and the result narrowed back into x.
// scratch must hold 2 * eppVector_max_group_len(ind, k) doubles.
static inline void eppVector_inplace(float* x, const float* v, const int* ind,
                                     int k, const double* rho, double p,
                                     double* scratch) {
    int iter_step[2] = {0, 0};
    double c = 0;
    double c0 = 0;
    for (int i = 0; i < k; i++) {
        int start = ind[i];
        int len = ind[i+1] - start;
        if (len <= 0) continue;
        double* vd = scratch;
        double* xd = scratch + len;
        for (int j = 0; j < len; j++) vd[j] = static_cast<double>(v[start + j]);
        gl_logr_epph::epp(xd, &c, iter_step, vd, len, rho[i], p, c0);
        for (int j = 0; j < len; j++) x[start + j] = static_cast<float>(xd[j]);
    }
}
