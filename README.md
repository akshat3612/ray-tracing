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
gcc -O3 -march=native -Wall -ffast-math raytracing_serial.c timer.c pcg_basic.c -lm -o ray

# OpenMP
gcc -O3 -march=native -Wall -ffast-math -fopenmp raytracing_omp.c timer.c pcg_basic.c -lm -o ray_omp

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
