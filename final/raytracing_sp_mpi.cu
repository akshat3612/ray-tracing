#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <assert.h>
#include <cuda.h>
#include <curand_kernel.h>
#include <mpi.h>

__global__ void processRays(float *G, unsigned long long *sample_count, long nrays, int ngrid, long seed,int rank) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // Ray-Tracing Parameters (Hardwired)
    const float light_source_x = 4.0;
    const float light_source_y = 4.0;
    const float light_source_z = -1.0;
    const float W_y = 2.0;
    const float W_max = 2.0;
    const float C_x = 0.0;
    const float C_y = 12.0;
    const float C_z = 0.0;
    const float R = 6.0;

    // Precomputations
    const float grid_scaling = ngrid / (W_max * 2);
    const float C_C = (C_x * C_x) + (C_y * C_y) + (C_z * C_z);
    const float R2_minus_C_C_2 = R * R - C_C;
    const float inv_R = 1.0 / R;

    // Use rank_offset to ensure each rank's threads get unique RNG sequences
    // Rank 0 threads: sequences [0, stride), Rank 1: [stride, 2*stride), etc.
    curandState state;
    curand_init(seed, idx + rank * stride, 0, &state);
    unsigned long long local_sample_count = 0;

    for (long iter = idx; iter < nrays; iter += stride) {

        float W_x, W_z, V_x, V_y, V_z, t_coeff, V_C;
        do {
            float phi = curand_uniform(&state) * M_PI;
            float cos_theta = curand_uniform(&state) * 2.0 - 1.0;
            local_sample_count++;
            float sin_theta = sqrtf(1.0 - cos_theta * cos_theta);

            V_x = sin_theta * cosf(phi);
            V_y = sin_theta * sinf(phi);
            V_z = cos_theta;

            V_C = (V_x * C_x) + (V_y * C_y) + (V_z * C_z);
            t_coeff = (V_C * V_C) + R2_minus_C_C_2;

            float y = W_y / V_y;
            W_x = y * V_x;
            W_z = y * V_z;

        } while (t_coeff < 0 || fabsf(W_x) > W_max || fabsf(W_z) > W_max);

        float t = V_C - sqrtf(t_coeff);

        // Compute I
        float I_x = t * V_x;
        float I_y = t * V_y;
        float I_z = t * V_z;

        // Compute N
        float x_diff = I_x - C_x;
        float y_diff = I_y - C_y;
        float z_diff = I_z - C_z;

        float N_x = x_diff * inv_R;
        float N_y = y_diff * inv_R;
        float N_z = z_diff * inv_R;

        // Compute S
        x_diff = light_source_x - I_x;
        y_diff = light_source_y - I_y;
        z_diff = light_source_z - I_z;
        float inv_L_mins_I_mag = 1.0 / sqrtf(x_diff * x_diff + y_diff * y_diff + z_diff * z_diff);

        float S_x = x_diff * inv_L_mins_I_mag;
        float S_y = y_diff * inv_L_mins_I_mag;
        float S_z = z_diff * inv_L_mins_I_mag;

        // Compute b
        float S_N = (S_x * N_x) + (S_y * N_y) + (S_z * N_z);
        float b = fmaxf(0.0, S_N);

        int i = (int)((W_x + W_max) * grid_scaling);
        int j = (int)((W_z + W_max) * grid_scaling);

        atomicAdd(&G[i * ngrid + j], b);
    }
    atomicAdd(sample_count, local_sample_count);
}

int main(int argc, char **argv) {

    int rank, nprocs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc < 5) {
        if (rank == 0)
            fprintf(stderr, "Usage: mpirun -np N ./raytrace_mpi nrays ngrid nblocks ntpb\n");
        MPI_Finalize();
        return 1;
    }

    const long nrays_total = atol(argv[1]);
    const int ngrid = atoi(argv[2]);
    const int nblocks = atoi(argv[3]);
    const int ntpb = atoi(argv[4]);
    const int grid_size = ngrid * ngrid;

    cudaEvent_t start_total, stop_total;    /* timers */
    cudaEvent_t start_kernel, stop_kernel;    /* timers */
    float elapsed_time_kernel;
    float elapsed_time_total;
    long seed = time(NULL);

    // Assign one GPU per MPI rank
    int num_devices;
    cudaGetDeviceCount(&num_devices);
    cudaSetDevice(rank % num_devices);

    // Split rays evenly across ranks; last rank gets the remainder
    long nrays_per_rank = nrays_total / nprocs;
    long nrays_local = (rank == nprocs - 1) ? nrays_total - nrays_per_rank * (nprocs - 1) : nrays_per_rank;

    cudaEventCreate(&start_total);    cudaEventCreate(&stop_total);
    cudaEventCreate(&start_kernel);    cudaEventCreate(&stop_kernel);
    
    /* launch and time code execution */
    cudaEventRecord(start_total, 0);

    float *G;  /* host pointers */
    unsigned long long *sample_count;

    float *G_d;       /* device pointers */
    unsigned long long *sample_count_d;

    /* allocate host memory */
    assert (cudaMallocHost((void **) &G, ngrid*ngrid*sizeof(float)) == cudaSuccess);
    assert (cudaMallocHost((void **) &sample_count, sizeof(unsigned long long)) == cudaSuccess);

    /* initialize Grid matrix to 0 */
    for (int i = 0; i < ngrid; ++i){
        for (int j = 0; j < ngrid; ++j){
            G[ngrid*i + j] = 0;
        }
    }
    *sample_count = 0;

    /* allocate memory on device */
    assert (cudaMalloc((void **) &G_d, ngrid*ngrid*sizeof(float)) == cudaSuccess);
    assert (cudaMalloc((void **) &sample_count_d, sizeof(unsigned long long)) == cudaSuccess);

    /* copy host data to device pointers */
    assert(cudaMemcpy(G_d,G,ngrid*ngrid*sizeof(float),cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(sample_count_d,sample_count,sizeof(unsigned long long),cudaMemcpyHostToDevice) == cudaSuccess);
  
    /* launch and time kernel code */
    cudaEventRecord(start_kernel, 0);

    processRays<<<nblocks,ntpb>>>(G_d,sample_count_d,nrays_local,ngrid,seed,rank);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));

    cudaEventRecord(stop_kernel, 0);
    cudaEventSynchronize(stop_kernel);
    cudaEventElapsedTime(&elapsed_time_kernel, start_kernel, stop_kernel);

    assert(cudaMemcpy(G,G_d,ngrid*ngrid*sizeof(float),cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(sample_count,sample_count_d,sizeof(unsigned long long),cudaMemcpyDeviceToHost) == cudaSuccess);

    cudaEventRecord(stop_total, 0);
    cudaEventSynchronize(stop_total);
    cudaEventElapsedTime(&elapsed_time_total, start_total, stop_total);

    // --- MPI Reduction ---
    // Sum all local grids into global grid on rank 0
    float *G_global = NULL;
    unsigned long long global_sample_count = 0;

    if (rank == 0){
        G_global = (float *)malloc(grid_size * sizeof(float));
    }

    MPI_Reduce(G, G_global, grid_size, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(sample_count, &global_sample_count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    // Collect max kernel time across ranks
    float max_kernel_time, max_total_time;
    MPI_Reduce(&elapsed_time_kernel, &max_kernel_time, 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&elapsed_time_total, &max_total_time, 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);

    // Rank 0 writes output
    if (rank == 0) {
        printf("Number of Rays : %li\n", nrays_total);
        printf("Window resolution : %i\n", ngrid);
        printf("Number of Blocks : %i\n", nblocks);
        printf("Threads/Block : %i\n", ntpb);
        printf("MPI Ranks : %i\n", nprocs);
        printf("Kernel time (max): %f(s)\n", max_kernel_time / 1000);
        printf("Total time (max): %f(s)\n", max_total_time / 1000);
        printf("Number of Sample Rays: %llu\n", global_sample_count);

        FILE *datafile = fopen("ray_traced.bin", "wb");
        for (int i = 0; i < ngrid; i++)
            fwrite(&G_global[i * ngrid], sizeof(float), ngrid, datafile);
        fclose(datafile);

        free(G_global);
    }

    // Cleanup
    cudaFreeHost(G);
    cudaFreeHost(sample_count);
    cudaFree(G_d);
    cudaFree(sample_count_d);
    cudaEventDestroy(start_kernel);
    cudaEventDestroy(stop_kernel);
    cudaEventDestroy(start_total);
    cudaEventDestroy(stop_total);

    MPI_Finalize();
    return 0;
}
