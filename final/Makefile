# Makefile for Project 2 — Monte Carlo Ray Tracing
# Usage:
#   make all          — build all GPU and CPU targets
#   make gpu          — build single-GPU targets only
#   make mpi          — build multi-GPU (MPI) targets only
#   make cpu          — build CPU target only
#   make clean        — remove binaries

# ---- Configuration ----
# Set ARCH based on your GPU:
#   V100  = sm_70
#   A100  = sm_80
#   RTX6000 = sm_75
ARCH ?= sm_70

NVCC      = nvcc
NVCCFLAGS = -arch=$(ARCH) -O3

GCC       = gcc
GCCFLAGS  = -O3 -fopenmp

# MPI flags (auto-detected from mpicc)
MPI_CFLAGS  = $(shell mpicc --showme:compile 2>/dev/null)
MPI_LDFLAGS = $(shell mpicc --showme:link 2>/dev/null)

# ---- Targets ----
GPU_TARGETS = raytrace_sp raytrace_dp
MPI_TARGETS = raytrace_sp_mpi raytrace_dp_mpi
CPU_TARGETS = ray_omp

.PHONY: all gpu mpi cpu clean

all: gpu mpi cpu

gpu: $(GPU_TARGETS)

mpi: $(MPI_TARGETS)

cpu: $(CPU_TARGETS)

# Single GPU
raytrace_sp: raytracing_sp.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

raytrace_dp: raytracing_dp.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

# Multi-GPU (MPI + CUDA)
raytrace_sp_mpi: raytracing_sp_mpi.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(MPI_CFLAGS) $(MPI_LDFLAGS)

raytrace_dp_mpi: raytracing_dp_mpi.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(MPI_CFLAGS) $(MPI_LDFLAGS)

# CPU (OpenMP)
ray_omp: raytracing_omp_dp.c pcg_basic.c
	$(GCC) $(GCCFLAGS) $^ -o $@ -lm

clean:
	rm -f $(GPU_TARGETS) $(MPI_TARGETS) $(CPU_TARGETS)
