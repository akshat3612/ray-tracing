---
geometry: margin=0.9in
header-includes:
  - \usepackage{graphicx}
  - \usepackage{float}
---

# Project 2, Milestone 2: Ray Tracing with OpenMP and CUDA

**Name:** Akshat Singhania\
**CNET ID:** singhania\
**Date:** February 2026

## Algorithmic Approach

### OpenMP (Multicore)

The OpenMP implementation parallelizes the outer ray loop across threads. Each thread receives:

- **Private PCG32 RNG:** Each thread initializes its own `pcg32_random_t` state with the same seed but a unique stream index (`omp_get_thread_num()`), ensuring independent, non-overlapping random sequences with no synchronization overhead.
- **Private grid:** Each thread allocates a local 1000x1000 grid to accumulate brightness values without synchronization. After the parallel loop, local grids are merged into the shared grid inside an `omp_critical` section.
- **Rejected ray count:** Accumulated per-thread and reduced via `reduction(+:rejected_rays)`.

This eliminates all synchronization from the hot loop. The tradeoff is memory: ~8 MB per thread for its local grid.

### CUDA (GPU)

The CUDA implementation maps the ray tracing loop onto a grid of 512 blocks $\times$ 256 threads per block (131,072 threads total). Each thread processes rays in a strided loop: thread `idx` handles rays `idx, idx+stride, idx+2*stride, ...`, distributing the 1 billion rays evenly.

- **PRNG:** cuRAND generator via `curand_init(seed, idx, 0, &state)`. The subsequence parameter ensures each thread starts at a different position in the PRNG's period (separated by $2^{67}$ values), avoiding correlations.
- **Grid updates:** `atomicAdd(&G[i*n + j], b)` ensures thread-safe accumulation on the shared device grid.
- **Host vs. device:** The host handles argument parsing, memory allocation, device$\leftrightarrow$host transfers, and file I/O. The entire ray tracing computation runs on the device in a single kernel launch.
- **Rejected ray counting:** Each thread maintains a local counter and performs a single `atomicAdd` at the end to minimize global memory contention.

### Optimizations (All Versions)

- Precomputed loop invariants ($|C|^2$, $R^2 - |C|^2$, $1/R$)
- Eliminated redundant `sqrt` in normal computation (using $1/R$)
- Early rejection: sphere intersection test before window bounds check

## Validation

The three images below show the rendered sphere for: (1) serial, (2) OpenMP with $n_t = 32$, and (3) CUDA. All three produce visually identical results, confirming correctness.

| Serial | OpenMP ($n_t = 32$) | CUDA |
|:-------------------:|:-------------------:|:-------------------:|
| ![Serial](Ray_Traced_Sphere_Serial.png){height=30%,width=30%} | ![OpenMP](Ray_Traced_Sphere_Parallel_OMP.png){height=30%,width=30%} | ![CUDA](Ray_Traced_Sphere_Rendering_Local.png){height=30%,width=30%} |

## Results

### Caslake (Intel Cascade Lake)

| Run Type | PRNG | Cores/Block Size | Time (s) | Speedup | Time in PRNG (s) |
|----------|------|-----------------|----------|---------|-----------------|
| Serial | PCG32 | 1 core | 283.54 | 1.0x | 18.16 |
| Multicore | PCG32 | 4 threads | 72.86 | 3.9x | -- |
| Multicore | PCG32 | 8 threads | 36.46 | 7.8x | -- |
| Multicore | PCG32 | 16 threads | 18.29 | 15.5x | -- |
| Multicore | PCG32 | 32 threads | 9.25 | 30.7x | -- |
| Multicore | PCG32 | 48 threads | 6.28 | 45.2x | -- |

### GPU (Tesla V100)

| Run Type | PRNG | Block Config | Time (s) | Speedup vs Serial |
|----------|------|-------------|----------|-------------------|
| GPU | cuRAND (xorwow) | 512 blocks $\times$ 256 threads | 1.20 | 236.3x |

### Apple M4 Pro (Local)

| Run Type | PRNG | Cores/Block Size | Time (s) | Speedup | Time in PRNG (s) |
|----------|------|-----------------|----------|---------|-----------------|
| Serial | PCG32 | 1 core | 137.25 | 1.0x | 17.42 |
| Multicore | PCG32 | 4 threads | 40.26 | 3.4x | -- |
| Multicore | PCG32 | 8 threads | 21.41 | 6.4x | -- |
| Multicore | PCG32 | 12 threads | 16.86 | 8.1x | -- |

## Summary

- The problem exhibits near-linear scaling with OpenMP due to the parallel nature of Monte Carlo ray tracing — each ray is independent with no inter-thread communication in the hot loop. 

- The GPU achieves a 236x speedup over serial, processing 1 billion rays in 1.2 seconds. 

- PRNG time accounts for roughly 6% of serial execution time.
