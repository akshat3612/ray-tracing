#!/bin/bash
#SBATCH --mail-user=singhania@rcc.uchicago.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name=project2_cpu_dp
#SBATCH --error=/home/singhania/hpc/project2_final/out/%j.%N.stderr
#SBATCH --chdir=/home/singhania/hpc/project2_final
#SBATCH --account=mpcs51087
#SBATCH --partition=caslake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=25:00
#SBATCH --output=results_cpu_dp.txt

# load module
module load gcc/13.2.0

# Compile
gcc -O3 -march=native -Wall -ffast-math -fopenmp raytracing_omp_dp.c pcg_basic.c -lm -o ray_omp_dp

echo "Running OMP Ray_Tracing with 1 Thread (Serial) 1000x1000 grid"
./ray_omp_dp 1000000000 1000 1

echo "Running OMP Ray_Tracing with 1 Thread (Serial) 100x100 grid"
./ray_omp_dp 1000000000 100 1


echo "Running OMP Ray_Tracing with 48 Thread (OMP) 1000x1000 grid"
./ray_omp_dp 1000000000 1000 48

echo "Running OMP Ray_Tracing with 48 Thread (OMP) 100x100 grid"
./ray_omp_dp 1000000000 100 48