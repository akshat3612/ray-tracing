#!/bin/bash
#SBATCH --mail-user=singhania@rcc.uchicago.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name=raytrace_v100_sp_mpi
#SBATCH --error=/home/singhania/hpc/project2_final/out/%j.%N.stderr
#SBATCH --chdir=/home/singhania/hpc/project2_final
#SBATCH --partition=gpu
#SBATCH --account=mpcs51087
#SBATCH --time=00:10:00
#SBATCH --constraint=v100
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --output=results_v100_sp_mpi.txt

# Each MPI rank gets one GPU

module load cuda/12.6
module load openmpi

# Compile
nvcc -arch=sm_70 -O3 raytracing_sp_mpi.cu -o raytrace_sp_mpi -lmpi

echo "Running for 1000^2 Grid"
mpirun -np 4 ./raytrace_sp_mpi 1000000000 1000 1024 1024
echo ""
echo "----------------------------------------"
echo ""
echo "Running for 100^2 Grid"
mpirun -np 4 ./raytrace_sp_mpi 1000000000 100 1024 1024
            
