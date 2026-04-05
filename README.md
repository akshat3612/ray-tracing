# Monte Carlo Ray Tracing

**Akshat Singhania**

A Monte Carlo ray tracer rendering a reflective sphere under Lambertian shading, implemented progressively from serial C through OpenMP, CUDA (single and double precision), and MPI+CUDA multi-GPU. Benchmarked on Midway3 across NVIDIA A100, V100, and RTX 6000 GPUs with 1 billion rays on a 1000×1000 grid.

---

## Build

### Milestone 1 (Serial)

```bash
gcc-15 -O3 -march=native -Wall -ffast-math raytracing.c timer.c pcg_basic.c -lm -o ray
```

### Milestone 2 (Serial + OpenMP + CUDA)

```bash
# Serial
gcc-15 -O3 -march=native -Wall -ffast-math raytracing_serial.c pcg_basic.c -lm -o ray

# OpenMP
gcc-15 -O3 -march=native -Wall -ffast-math -fopenmp raytracing_omp.c pcg_basic.c -lm -o ray_omp

# CUDA
nvcc -arch=compute_70 -O3 raytracing_gpu.cu -o ray_gpu
```

### Final (Multi-precision + MPI+CUDA)

```bash
module load cuda/12.6 gcc/13.2.0

make ARCH=sm_70 gpu       # V100
make ARCH=sm_80 gpu       # A100
make ARCH=sm_75 gpu       # RTX 6000
make cpu                  # OpenMP (SP + DP)
make mpi                  # MPI + CUDA
make clean                # remove binaries
```

---

## Run

### Milestone 1

```bash
./ray L_x L_y L_z W_y W_max C_x C_y C_z R
./ray 4 4 -1 2 2 0 12 0 6          # benchmark
sbatch ray_tracing.sbatch            # Midway3 Caslake
python3 snapshot.py                  # render output image
```

### Milestone 2

```bash
# Serial
./ray 4 4 -1 2 2 0 12 0 6

# OpenMP
export OMP_NUM_THREADS=32
./ray_omp 4 4 -1 2 2 0 12 0 6 32

# CUDA
./ray_gpu 4 4 -1 2 2 0 12 0 6

# SLURM
sbatch ray_tracing.sbatch

# Visualization
python3 snapshot.py
```

### Final

```bash
# Single GPU: ./binary <nrays> <ngrid> <nblocks> <ntpb>
./raytrace_sp 1000000000 1000 512 1024
./raytrace_dp 1000000000 1000 512 512

# CPU OpenMP: ./binary <nrays> <ngrid> <nthreads>
./ray_omp_dp 1000000000 1000 48

# Multi-GPU: mpirun -np <ngpus> ./binary <nrays> <ngrid> <nblocks> <ntpb>
mpirun -np 4 ./raytrace_dp_mpi 1000000000 1000 1024 1024

# Visualization
python3 snapshot.py
```

---

## SLURM

```bash
sbatch ray_tracing.sbatch            # Milestone 1 & 2
sbatch ray_v100_sp.sbatch            # Final benchmark sweep
sbatch snap_v100_dp_1000.sbatch      # Final snapshot generation
```

---

## Files

| File | Description |
|------|-------------|
| `raytracing.c` | Milestone 1 serial implementation |
| `raytracing_serial.c` | Milestone 2 serial implementation |
| `raytracing_omp.c` | Milestone 2 OpenMP implementation |
| `raytracing_gpu.cu` | Milestone 2 CUDA implementation |
| `raytracing_sp.cu` / `raytracing_dp.cu` | Final single-GPU (SP / DP) |
| `raytracing_sp_mpi.cu` / `raytracing_dp_mpi.cu` | Final MPI+CUDA multi-GPU (SP / DP) |
| `raytracing_omp_sp.c` / `raytracing_omp_dp.c` | Final OpenMP CPU (SP / DP) |
| `pcg_basic.c` / `pcg_basic.h` | PCG32 RNG for CPU |
| `timer.c` / `timer.h` | Wall clock timing utility |
| `snapshot.py` | Generate sphere PNG from binary grid |
| `ray_*.sbatch` | Benchmark sweep SLURM jobs |
| `snap_*.sbatch` | Snapshot generation SLURM jobs |
| `results_*.txt` | Raw benchmark output |
| `HW2_Final_A_Singhania.md` | Full report (pandoc → PDF) |
| `Makefile` | Build all targets |
