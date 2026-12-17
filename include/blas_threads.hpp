#pragma once
// OpenBLAS thread control. fp32 products round differently with each OpenBLAS
// thread count, so MyESL2 runs OpenBLAS on one thread: results then never
// depend on --threads or on the machine's core count.
//  - At startup, use_one_thread_by_default() sets one thread, unless the
//    environment names a count (OPENBLAS_NUM_THREADS, GOTO_NUM_THREADS or
//    OMP_NUM_THREADS, all read by OpenBLAS). Runs that solve one lambda point at
//    a time (--threads 1, a single --lambda, --nfolds) then use that count.
//  - While the lambda grid runs in parallel, GridBlasThreads holds OpenBLAS at
//    one thread per worker whatever the environment says: each worker runs its
//    own solver, and OpenBLAS threads inside every worker would put
//    workers x cores threads on the cores.
// Where the count lives depends on how OpenBLAS was built:
//  - pthreads builds (the bundled Linux and Windows libraries) keep one count
//    for the process, set by openblas_set_num_threads().
//  - OpenMP builds (the bundled macOS library) ignore that count outside OpenMP
//    regions, and take the calling thread's omp_get_max_threads() instead.
//    single_on_this_thread() sets the calling thread's OpenMP count to 1; the
//    main thread calls it at startup and each grid worker before its first
//    solve. The OpenMP runtime is reached through dlsym, since MyESL2 does not
//    link it.

#include <cstdlib>
#ifndef _WIN32
#include <dlfcn.h>
#endif

extern "C" {
    void openblas_set_num_threads(int num_threads);
    int  openblas_get_num_threads(void);
    int  openblas_get_parallel(void);  // 0 sequential, 1 pthreads, 2 OpenMP
}

namespace blas_threads {

// On an OpenMP build, one OpenBLAS thread for calls made from this thread.
inline void single_on_this_thread() {
#ifndef _WIN32
    using set_fn = void (*)(int);
    static const set_fn omp_set = openblas_get_parallel() == 2
        ? reinterpret_cast<set_fn>(dlsym(RTLD_DEFAULT, "omp_set_num_threads"))
        : nullptr;
    if (omp_set) omp_set(1);
#endif
}

// Whether the environment names an OpenBLAS thread count.
inline bool count_from_environment() {
    for (const char* name : {"OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS"}) {
        const char* v = std::getenv(name);
        if (v && *v) return true;
    }
    return false;
}

// Call once from main(), before any BLAS call.
inline void use_one_thread_by_default() {
    if (count_from_environment()) return;
    openblas_set_num_threads(1);
    single_on_this_thread();
}

class GridBlasThreads {
public:
    GridBlasThreads() : saved_(openblas_get_num_threads()) { openblas_set_num_threads(1); }
    ~GridBlasThreads() { openblas_set_num_threads(saved_); }
    GridBlasThreads(const GridBlasThreads&) = delete;
    GridBlasThreads& operator=(const GridBlasThreads&) = delete;

    // Call at the start of each grid worker thread, before any BLAS call.
    static void worker_single() { single_on_this_thread(); }

private:
    int saved_;
};

}  // namespace blas_threads
