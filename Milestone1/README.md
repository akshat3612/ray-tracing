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
