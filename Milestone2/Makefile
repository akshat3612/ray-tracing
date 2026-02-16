CC = gcc
NVCC = nvcc
CFLAGS = -O3 -march=native -Wall -ffast-math
OMPFLAGS = -fopenmp
NVCCFLAGS = -arch=compute_70 -O3
LDFLAGS = -lm

SERIAL = ray_serial
OMP = ray_omp
GPU = ray_gpu

ARGS = 4 4 -1 2 2 0 12 0 6

all: $(SERIAL) $(OMP) $(GPU)

$(SERIAL): raytracing_serial.c timer.c pcg_basic.c
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(OMP): raytracing_omp.c timer.c pcg_basic.c
	$(CC) $(CFLAGS) $(OMPFLAGS) $^ $(LDFLAGS) -o $@

$(GPU): raytracing_gpu.cu
	$(NVCC) $(NVCCFLAGS) $^ -o $@

cpu: $(SERIAL) $(OMP)

run-serial: $(SERIAL)
	./$(SERIAL) $(ARGS)

run-omp: $(OMP)
	OMP_NUM_THREADS=32 ./$(OMP) $(ARGS) 32

run-gpu: $(GPU)
	./$(GPU) $(ARGS)

run-all: run-serial run-omp run-gpu


clean:
	rm -f $(SERIAL) $(OMP) $(GPU) ray_traced.bin *.png

.PHONY: all cpu run-serial run-omp run-gpu run-all clean
