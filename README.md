# Project 2, Milestone 1: Serial Ray Tracing

**Akshat Singhania**

## Build

```bash
gcc-15 -O3 -march=native -Wall -ffast-math raytracing.c timer.c pcg_basic.c -lm -o ray
```

## Run

```bash
./ray L_x L_y L_z W_y W_max C_x C_y C_z R
./ray 4 4 -1 2 2 0 12 0 6          # benchmark
sbatch ray_tracing.sbatch            # Midway3 Caslake
python3 snapshot.py                  # render output image
```

## Files

| File | Description |
|------|-------------|
| `raytracing.c` | Main ray tracing implementation |
| `pcg_basic.c/h` | PCG32 random number generator |
| `timer.c/h` | Wall clock timing utility |
| `snapshot.py` | Matplotlib visualization script |
| `ray_tracing.sbatch` | SLURM batch script for Caslake |



# Project 2, Milestone 2: Ray Tracing with OpenMP and CUDA

**Akshat Singhania**

## Build

```bash
# Serial
gcc-15 -O3 -march=native -Wall -ffast-math raytracing_serial.c pcg_basic.c -lm -o ray

# OpenMP
gcc-15 -O3 -march=native -Wall -ffast-math -fopenmp raytracing_omp.c pcg_basic.c -lm -o ray_omp

# CUDA
nvcc -arch=compute_70 -O3 raytracing_gpu.cu -o ray_gpu
```

## Run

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

## Files

| File | Description |
|------|-------------|
| `raytracing_serial.c` | Serial implementation |
| `raytracing_omp.c` | OpenMP parallel implementation |
| `raytracing_gpu.cu` | CUDA GPU implementation |
| `pcg_basic.c/h` | PCG32 random number generator (CPU) |
| `timer.c/h` | Wall clock timing utility |
| `snapshot.py` | Matplotlib visualization script |
| `ray_tracing.sbatch` | SLURM batch script |



# Project 2 (Final) — Monte Carlo Ray Tracing (CUDA)

**Akshat Singhania** 

## Build

```bash
module load cuda/12.6 gcc/13.2.0

make ARCH=sm_70 gpu       # V100
make ARCH=sm_80 gpu       # A100
make ARCH=sm_75 gpu       # RTX 6000
make cpu                  # OpenMP (SP + DP)
make mpi                  # MPI + CUDA
make clean                # remove binaries
```

## Run

```bash
# Single GPU: ./binary <nrays> <ngrid> <nblocks> <ntpb>
./raytrace_sp 1000000000 1000 512 1024
./raytrace_dp 1000000000 1000 512 512

# CPU OpenMP: ./binary <nrays> <ngrid> <nthreads>
./ray_omp_dp 1000000000 1000 48

# Multi-GPU: mpirun -np <ngpus> ./binary <nrays> <ngrid> <nblocks> <ntpb>
mpirun -np 4 ./raytrace_dp_mpi 1000000000 1000 1024 1024

# Generate snapshot
python3 snapshot.py
```

## Slurm

```bash
sbatch ray_v100_sp.sbatch        # benchmark sweep
sbatch snap_v100_dp_1000.sbatch  # snapshot generation
```

## Files

| File | Description |
|------|-------------|
| `raytracing_sp.cu` / `raytracing_dp.cu` | CUDA single-GPU (SP / DP) |
| `raytracing_sp_mpi.cu` / `raytracing_dp_mpi.cu` | MPI+CUDA multi-GPU (SP / DP) |
| `raytracing_omp_sp.c` / `raytracing_omp_dp.c` | OpenMP CPU (SP / DP) |
| `pcg_basic.c` / `pcg_basic.h` | PCG32 RNG for CPU |
| `snapshot.py` | Generate sphere PNG from binary grid |
| `ray_*.sbatch` | Benchmark sweep jobs |
| `snap_*.sbatch` | Snapshot generation jobs |
| `results_*.txt` | Raw benchmark output |
| `HW2_Final_A_Singhania.md` | Full report (pandoc → PDF) |
| `Makefile` | Build all targets |
