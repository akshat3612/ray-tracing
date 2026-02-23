#!/bin/bash
#SBATCH --mail-user=singhania@rcc.uchicago.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name=snap_a100_dp_1000
#SBATCH --error=/home/singhania/hpc/project2_final/out/%j.%N.stderr
#SBATCH --output=/home/singhania/hpc/project2_final/out/%j.%N.stdout
#SBATCH --chdir=/home/singhania/hpc/project2_final
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --account=mpcs51087
#SBATCH --time=00:05:00
#SBATCH --constraint=a100

module load cuda/12.6
module load gcc/13.2.0

# Compile
nvcc -allow-unsupported-compiler -arch=sm_80 -O3 raytracing_dp.cu -o raytrace_dp

# Run: 512 blocks x 512 TPB, 1000x1000 grid
./raytrace_dp 1000000000 1000 512 512

echo "Done: A100 DP 1000x1000"
