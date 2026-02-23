---
geometry: margin=0.75in
header-includes:
  - \usepackage{graphicx}
  - \usepackage{float}
---

# HW2 Final Report — Monte Carlo Ray Tracing on GPUs

**Akshat Singhania** | singhania@uchicago.edu  
MPCS 51087 — High Performance Computing | University of Chicago

---

## 1. Introduction

This report presents final performance results for Monte Carlo ray tracing of a sphere,
benchmarked across serial CPU, multicore CPU (OpenMP), and three NVIDIA GPUs using CUDA.

**Simulation Parameters (fixed across all runs):**
- 1 billion rays (`nrays = 10^9`)
- Light source at `(4, 4, -1)`, sphere center at `(0, 12, 0)`, radius `R = 6`
- Window: `W_y = 2`, `W_max = 2`
- RNG: `cuRAND XORWOW` (device-side) / `PCG32` (CPU)
- Grid sizes: 1000×1000 and 100×100

**Hardware tested:**

| Platform | Architecture | CUDA Cores | DP:SP Ratio | Memory |
|----------|-------------|------------|-------------|--------|
| NVIDIA A100 | Ampere (sm_80) | 6912 | 1:2 | 40 GB HBM2e |
| NVIDIA V100 | Volta (sm_70) | 5120 | 1:2 | 16 GB HBM2 |
| NVIDIA RTX 6000 | Turing (sm_75) | 4608 | 1:32 | 24 GB GDDR6 |
| CPU (Cascade Lake) | x86-64 AVX-512 | 48 cores | 1:1 | 192 GB DDR4 |

---

## 2. Performance Results

### Table 1: Single Precision (SP) Results

| Processor | Grid | Total Time (s) | Kernel Time (s) | Blocks/TPB | Cores | Samples |
|-----------|------|---------------|-----------------|------------|---------------|---------|
| A100 | 1000^2 | 0.1380 | 0.1343 | 512/1024 | 524,288 | 7,464,085,823  |
| A100 | 100^2 | 0.1354 | 0.1344 | 512/1024 | 524,288 | 7,464,116,460 | 
| V100 | 1000^2 | 0.2760 | 0.2721 | 1024/1024 | 1,048,576 | 7,463,975,620 |
| V100 | 100^2 | 0.2734 | 0.2723 | 1024/1024 | 1,048,576 | 7,464,116,841 | 
| RTX6000 | 1000^2 | 0.6388 | 0.6353 | 1024/256 | 262,144 | 7,463,974,329 |
| RTX6000 | 100^2 | 0.6363 | 0.6353 | 1024/256 | 262,144 | 7,463,756,967 |
| Caslake Serial | 1000^2 | 288.00 | 288.00 | — | 1 | 7,464,147,584 |
| Caslake Serial | 100^2 | 287.50 | 287.50 | — | 1 | 7,464,055,626 |
| Caslake OMP-48 | 1000^2 | 6.00 | 6.00 | — | 48 | 7,464,101,371 |
| Caslake OMP-48 | 100^2 | 6.00 | 6.00 | — | 48 | 7,464,172,160 |
| 4 x V100 | 1000^2 | 0.0868 | 0.0829 | 1024/1024 | — | 7,463,957,757 |
| 4 x V100 | 100^2 | 0.0830 | 0.0809 | 1024/1024 | — | 7,464,079,309 |

### Table 2: Double Precision (DP) Results

| Processor | Grid | Total Time (s) | Kernel Time (s) | Blocks/TPB | Cores | Samples |
|-----------|------|---------------|-----------------|------------|---------------|---------|
| A100 | 1000^2 | 0.2714 | 0.2650 | 512/512 | 262,144 | 7,464,302,457 |
| A100 | 100^2 | 0.2677 | 0.2666 | 1024/512 | 524,288 | 7,464,153,430 |
| V100 | 1000^2 | 0.5540 | 0.5478 | 1024/1024 | 1,048,576 | 7,463,833,099 |
| V100 | 100^2 | 0.5490 | 0.5478 | 1024/1024 | 1,048,576 | 7,464,389,751 |
| RTX6000 | 1000^2 | 7.9344 | 7.9283 | 1024/128 | 131,072 | 7,463,886,856 |
| RTX6000 | 100^2 | 7.9288 | 7.9277 | 1024/128 | 131,072 | 7,463,984,221 |
| Caslake Serial | 1000^2 | 282.01 | 282.01 | — | 1 | 7,464,185,223 |
| Caslake Serial | 100^2 | 279.98 | 279.98 | — | 1 | 7,464,014,308 |
| Caslake OMP-48 | 1000^2 | 6.09 | 6.09 | — | 48 | 7,464,342,423 |
| Caslake OMP-48 | 100^2 | 5.92 | 5.92 | — | 48 | 7,464,226,081 |
| 4 x V100 | 1000^2 | 0.1734 | 0.1655 | 1024/1024 | 4194304 | 7463847771 |
| 4 x V100 | 100^2 | 0.1517 | 0.1505 | 1024/1024 | 4194304 | 7464288724 |

---

## 3. Solution Images
Ray-traced sphere renderings from the V100 double-precision kernel:
Ray-traced sphere renderings (DP) across all platforms (1 billion rays each).
Left: 100×100 grid. Right: 1000×1000 grid.
| 100×100 Grid | 1000×1000 Grid |

### A100

![](Ray_Traced_Sphere_A100_DP_100.png){ width=45% }\ ![](Ray_Traced_Sphere_A100_DP_1000.png){ width=45% }

### V100

![](Ray_Traced_Sphere_V100_DP_100.png){ width=45% }\ ![](Ray_Traced_Sphere_V100_DP_1000.png){ width=45% }

### RTX 6000

![](Ray_Traced_Sphere_RTX6000_DP_100.png){ width=45% }\ ![](Ray_Traced_Sphere_RTX6000_DP_1000.png){ width=45% }

### Caslake Serial

![](Ray_Traced_Sphere_CASLAKE_SERIAL_DP_100.png){ width=45% }\ ![](Ray_Traced_Sphere_CASLAKE_SERIAL_DP_1000.png){ width=45% }

### Caslake Parallel (OMP-48)

![](Ray_Traced_Sphere_CASLAKE_OMP_DP_100.png){ width=45% }\ ![](Ray_Traced_Sphere_CASLAKE_OMP_DP_1000.png){ width=45% }

### MPI + CUDA (4× V100)

![](Ray_Traced_Sphere_MPI_CUDA_100.png){ width=45% }\ ![](Ray_Traced_Sphere_MPI_CUDA_1000.png){ width=45% }

The 100×100 grids show visible pixelation while the 1000×1000 grids produce smooth sphere
renderings with correct diffuse shading from the point light source at (4, 4, -1). Both grid
sizes are produced from 1 billion rays; the grid resolution only affects the output binning,
not the computation time (confirmed by the near-identical kernel times across grid sizes).

---

## 4. Key Optimizations & Analysis

### A100 (Ampere, sm_80)

- **Best SP config:** 512 blocks × 1024 TPB = 524,288 threads
- **Best DP config:** 512 blocks × 512 TPB = 262,144 threads
- SP kernel time of 0.134s is the fastest across all GPUs — **2,100× faster than serial CPU**
- DP is exactly ~2× slower than SP, consistent with A100's 1:2 DP:SP FP throughput ratio
- The A100's 2 TB/s HBM2e bandwidth and 6912 CUDA cores make it ideal for this compute-heavy workload

### V100 (Volta, sm_70)

- **Best SP config:** 1024 blocks × 1024 TPB = 1,048,576 threads
- **Best DP config:** 1024 blocks × 1024 TPB = 1,048,576 threads
- V100 benefits from maximizing occupancy — the largest thread count wins
- SP: 0.272s, DP: 0.548s — clean 2× ratio matches V100's 1:2 DP:SP specification
- ~1,000× speedup over serial CPU

### RTX 6000 (Turing, sm_75)

- **Best SP config:** 1024 blocks × 256 TPB = 262,144 threads
- **Best DP config:** 1024 blocks × 128 TPB = 131,072 threads
- SP performance is respectable at 0.635s (~460× over serial)
- **DP is catastrophically slow at ~7.93s** — barely faster than 48-thread OMP (6s)
- The RTX 6000 is unsuitable for double-precision scientific computing

### Multi-GPU (4× V100, MPI + CUDA)
- SP: 0.083s kernel — **3.3× speedup** over single V100 (0.272s), near-linear scaling
- DP: 0.166s kernel — **3.3× speedup** over single V100 (0.548s)
- Slight sub-linear scaling (3.3× instead of 4×) due to MPI_Reduce overhead and load imbalance

### General CUDA Optimizations Applied

1. **Grid-stride loop** — fixed thread grid processes all rays; decouples thread count from problem size
2. **Single `curand_init` per thread** — called once, not per ray. `curand_init` is ~100× more expensive than generating a number
3. **Precomputed constants** — `inv_R`, `grid_scaling`, `R2_minus_C_C_2` hoisted outside the inner loop
4. **`atomicAdd` for grid writes** — collision rate is low with 1M grid cells across 1B rays
5. **Unique RNG sequences** — `curand_init(seed, threadIdx, 0, &state)` ensures each thread draws from a non-overlapping subsequence (separated by 2^67 values)

### Grid Size Effect

The 100×100 and 1000×1000 grids produce nearly identical kernel times across all GPUs.
This confirms the workload is entirely **compute-bound** (trig functions, sqrt, rejection sampling).
The grid write via `atomicAdd` constitutes a negligible fraction of total work.

### CPU Baseline

- **Serial:** ~282–292s across SP/DP
- **OMP 48 threads:** ~6s (47× speedup — near-linear scaling on Cascade Lake)
- CPU uses PCG32 RNG with thread-local grid copies reduced via `omp critical` — no false sharing
- SP and DP times are nearly identical on CPU since Cascade Lake AVX-512 handles both efficiently

---

## 5. Multi-GPU Implementation (MPI + CUDA)

An MPI+CUDA version was implemented for multi-GPU execution:

- Each MPI rank is assigned one GPU via `cudaSetDevice(rank % num_devices)`
- Total rays are split evenly: `nrays_local = nrays_total / nprocs` (last rank gets remainder)
- **Unique RNG streams per rank:** `curand_init(seed, idx + rank * nblocks * ntpb, 0, &state)` — ensures no two ranks share cuRAND sequences
- After kernel execution, `MPI_Reduce(MPI_SUM)` aggregates per-rank grids and sample counts on rank 0
- Wall time reported as `MPI_MAX` across all ranks (slowest rank = actual wall time)

**Compilation:**
```bash
nvcc -arch=sm_XX -O3 raytracing_dp_mpi.cu -o raytrace_mpi -lmpi
```

**Execution:**
```bash
mpirun -np 4 ./raytrace_mpi 1000000000 1000 1024 1024
```

---

## 6. Build & Run Instructions

### Single GPU
```bash
module load cuda/12.6
nvcc -arch=sm_70 -O3 raytracing_sp.cu -o raytrace_sp   # single precision
nvcc -arch=sm_70 -O3 raytracing_dp.cu -o raytrace_dp   # double precision
./raytrace_sp 1000000000 1000 512 1024
# args: nrays ngrid nblocks ntpb
```

### CPU (OpenMP)
```bash
gcc -O3 -fopenmp raytracing_omp_dp.c pcg_basic.c -o ray_omp -lm
./ray_omp 1000000000 1000 48
# args: nrays ngrid nthreads
```

### Multi-GPU (MPI + CUDA)
```bash
module load cuda/12.6 openmpi
nvcc -arch=sm_70 -O3 raytracing_dp_mpi.cu -o raytrace_mpi -lmpi

mpirun -np 4 ./raytrace_mpi 1000000000 1000 512 256
```

### Slurm (sbatch)
```bash
sbatch ray_v100_sp.sbatch    # submits V100 SP benchmark sweep
sbatch ray_a100_dp.sbatch    # submits A100 DP benchmark sweep
```

---

## 7. Files

| File | Description |
|------|-------------|
| `raytracing_sp.cu` | CUDA single-precision ray tracer |
| `raytracing_dp.cu` | CUDA double-precision ray tracer |
| `raytracing_sp_mpi.cu` | MPI+CUDA single-precision (multi-GPU) |
| `raytracing_dp_mpi.cu` | MPI+CUDA double-precision (multi-GPU) |
| `raytracing_omp_sp.c` | OpenMP CPU ray tracer (single precision) |
| `raytracing_omp_dp.c` | OpenMP CPU ray tracer (double precision) |
| `ray_*.sbatch` | Slurm job scripts for each GPU/precision combo |
| `results_*.txt` | Raw benchmark output |
| `Makefile` | Build all targets |
