#!/bin/bash
#
#SBATCH --mail-user=singhania@rcc.uchicago.edu
#SBATCH --mail-type=ALL
<<<<<<< HEAD
#SBATCH --job-name=hpc_raytracing_project2_milestone1
#SBATCH --output=/home/singhania/hpc/project2/out/%j.%N.stdout
#SBATCH --error=/home/singhania/hpc/project2/out/%j.%N.stderr
#SBATCH --chdir=/home/singhania/hpc/project2
=======
#SBATCH --job-name=hpc_raytracing_project2_milestone2
#SBATCH --output=/home/singhania/hpc/project2_2/out/%j.%N.stdout
#SBATCH --error=/home/singhania/hpc/project2_2/out/%j.%N.stderr
#SBATCH --chdir=/home/singhania/hpc/project2_2
>>>>>>> 7a335f1 (Milestone 2: OpenMP and CUDA ray tracing)
#SBATCH --account=mpcs51087
#SBATCH --partition=caslake
#SBATCH --nodes=1
#SBATCH --ntasks=1
<<<<<<< HEAD
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --time=15:00

echo "Running Serial Ray_Tracing"
./ray 4 4 -1 2 2 0 12 0 6
=======
#SBATCH --cpus-per-task=32
#SBATCH --threads-per-core=1
#SBATCH --time=15:00

module load gcc/12.2.0

gcc -O3 -march=native -Wall -ffast-math -fopenmp raytracing_omp.c pcg_basic.c -lm -o ray_omp

gcc -O3 -march=native -Wall -ffast-math -fopenmp raytracing_serial.c pcg_basic.c -lm -o ray_serial

echo "Running Serial Ray_Tracing"
./ray_serial 4 4 -1 2 2 0 12 0 6 1

echo "Running OMP Ray_Tracing with 4 Threads"
./ray_omp 4 4 -1 2 2 0 12 0 6 4

echo "Running OMP Ray_Tracing with 8 Threads"
./ray_omp 4 4 -1 2 2 0 12 0 6 8

echo "Running OMP Ray_Tracing with 16 Threads"
./ray_omp 4 4 -1 2 2 0 12 0 6 16

echo "Running OMP Ray_Tracing with 32 Threads"
./ray_omp 4 4 -1 2 2 0 12 0 6 32

# echo "Running OMP Ray_Tracing with 48 Threads"
# ./ray_omp 4 4 -1 2 2 0 12 0 6 48
>>>>>>> 7a335f1 (Milestone 2: OpenMP and CUDA ray tracing)

echo "Done!"
