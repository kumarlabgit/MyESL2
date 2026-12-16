#pragma once
// One OpenBLAS thread per solver while the lambda grid runs in parallel.
//
// Each grid worker runs its own solver, so OpenBLAS starting its own threads
// inside every worker would put workers x cores threads on the cores (users
// used to be told to set OPENBLAS_NUM_THREADS=1 to prevent it). Where the count
// lives depends on how OpenBLAS was built:
//  - pthreads builds (the bundled Linux and Windows libraries) keep one count
//    for the process. GridBlasThreads sets it to 1 from the thread that starts
//    the workers, and puts back the count it found once they are joined.
//  - OpenMP builds (the bundled macOS library) ignore that count outside OpenMP
//    regions, and take the calling thread's omp_get_max_threads() instead. Each
//    worker calls worker_single() first, which sets its own OpenMP count to 1.
//    The OpenMP runtime is reached through dlsym, since MyESL2 does not link it.
// The sequential path keeps every OpenBLAS thread.

#ifndef _WIN32
#include <dlfcn.h>
#endif

extern "C" {
    void openblas_set_num_threads(int num_threads);
    int  openblas_get_num_threads(void);
    int  openblas_get_parallel(void);  // 0 sequential, 1 pthreads, 2 OpenMP
}

namespace blas_threads {

class GridBlasThreads {
public:
    GridBlasThreads() : saved_(openblas_get_num_threads()) { openblas_set_num_threads(1); }
    ~GridBlasThreads() { openblas_set_num_threads(saved_); }
    GridBlasThreads(const GridBlasThreads&) = delete;
    GridBlasThreads& operator=(const GridBlasThreads&) = delete;

    // Call at the start of each grid worker thread, before any BLAS call.
    static void worker_single() {
#ifndef _WIN32
        using set_fn = void (*)(int);
        static const set_fn omp_set = openblas_get_parallel() == 2
            ? reinterpret_cast<set_fn>(dlsym(RTLD_DEFAULT, "omp_set_num_threads"))
            : nullptr;
        if (omp_set) omp_set(1);
#endif
    }

private:
    int saved_;
};

}  // namespace blas_threads
