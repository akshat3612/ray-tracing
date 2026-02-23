#!/bin/bash
#SBATCH --mail-user=singhania@rcc.uchicago.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name=project2_raytrace_rtx6000_sp
#SBATCH --error=/home/singhania/hpc/project2_final/out/%j.%N.stderr
#SBATCH --chdir=/home/singhania/hpc/project2_final
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --account=mpcs51087
#SBATCH --time=00:10:00
#SBATCH --constraint=rtx6000
#SBATCH --output=results_rtx6000_sp.txt

# load module
module load cuda/12.6

# Compile
nvcc -arch=sm_75 -O3 raytracing_sp.cu -o raytrace

# Run all block/thread combinations
echo "Running for 1000^2 Grid"
for blocks in 128 256 512 1024; do
    for threads in 128 256 512 1024; do
        echo "----------------------------------------"
        echo "Blocks: $blocks  Threads: $threads"
        ./raytrace 1000000000 1000 $blocks $threads
        echo ""
    done
done

echo ""
echo "Running for 100^2 Grid"
for blocks in 128 256 512 1024; do
    for threads in 128 256 512 1024; do
        echo "----------------------------------------"
        echo "Blocks: $blocks  Threads: $threads"
        ./raytrace 1000000000 100 $blocks $threads
        echo ""
    done
done