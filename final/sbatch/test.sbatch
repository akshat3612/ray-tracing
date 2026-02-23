#!/bin/bash
#SBATCH --mail-user=singhania@rcc.uchicago.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name=raytrace_v100_dp_mpi
#SBATCH --error=/home/singhania/hpc/project2_final/out/%j.%N.stderr
#SBATCH --chdir=/home/singhania/hpc/project2_final
#SBATCH --partition=gpu
#SBATCH --account=mpcs51087
#SBATCH --time=00:30:00
#SBATCH --constraint=v100
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --output=test.txt

# --- Multi-GPU configurations to test ---
# Each MPI rank gets one GPU

module load cuda/12.6
module load openmpi

# Compile
nvcc -arch=sm_70 -O3 hello.cu -o hello_mpi -lmpi

mpirun -np 4 ./hello_mpi 
