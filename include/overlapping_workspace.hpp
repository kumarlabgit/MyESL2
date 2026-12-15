#pragma once

#include <vector>

// Scratch for overlapping()'s dual solver (overlapping_fp32/fp64.hpp), kept by
// the caller for a whole solve. A solve calls overlapping() once per iteration
// and line-search step; allocating these buffers on every call made each one
// past glibc's mmap threshold (main() fixes it at 1 MiB) a fresh mapping to
// fault in, 2-11% of an olsg solve. overlapping_gd/agd hand the buffers to
// their _body functions as __restrict parameters: the compiler knew fresh
// malloc()s alias nothing, and without that promise the solve ran ~6% slower.
template <typename T>
struct OverlappingWorkspace {
    std::vector<T>   u, y, xnew, Ynew, xS, YS, Yp;
    std::vector<int> zeroGroupFlag, entrySignFlag;
};
