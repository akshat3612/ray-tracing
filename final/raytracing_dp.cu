#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <assert.h>
#include <cuda.h>
#include <curand_kernel.h>

__global__ void processRays(double *G,unsigned long long *sample_count,long nrays,int ngrid,long seed) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // global thread index
    int stride = blockDim.x * gridDim.x;              // total number of threads (512x256)

    // Ray-Tracing Parameters (Hardwired)
    const double light_source_x = 4.0;
    const double light_source_y = 4.0;
    const double light_source_z = -1.0;
    const double W_y = 2.0;
    const double W_max = 2.0;
    const double C_x = 0.0;
    const double C_y = 12.0;
    const double C_z = 0.0;
    const double R = 6.0;

    // Precomputations            
    const double grid_scaling = ngrid / (W_max * 2);
    const double C_C = (C_x * C_x) + (C_y * C_y) + (C_z * C_z);
    const double R2_minus_C_C_2 = R * R - C_C;
    const double inv_R = 1.0 / R;

    curandState state;
    curand_init(seed, idx, 0, &state);
    unsigned long long local_sample_count = 0;

    for (long iter = idx; iter < nrays; iter += stride) {
        // each thread processes rays[i], then jumps by stride

        double W_x, W_z, V_x, V_y, V_z, t_coeff, V_C;
        do{
            // Random Sampling of vector V
            double phi = curand_uniform_double(&state) * M_PI;
            double cos_theta = curand_uniform_double(&state) * 2.0 - 1.0;
            local_sample_count++;
            double sin_theta = sqrt(1 - cos_theta * cos_theta);

            V_x = sin_theta * cos(phi);
            V_y = sin_theta * sin(phi);
            V_z = cos_theta;

            V_C = (V_x * C_x) + (V_y * C_y) + (V_z * C_z);
            t_coeff = (V_C * V_C) + R2_minus_C_C_2;

            // Vector W
            double y = W_y / V_y;
            W_x = y * V_x;
            W_z = y * V_z;

            // printf("phi : %f\n",phi);
            // printf("cos(theta) = %f\n",cos_theta );
            // printf("V_x = %f\n", V_x);
            // printf("V_y = %f\n", V_y);
            // printf("V_z = %f\n", V_z);
            // printf("W_x: %f\n",W_x);
            // printf("W_z: %f\n",W_z);
            // printf("t: %f\n",t_coeff);
            // printf("\n");
        // } while(W_x < -W_max || W_x > W_max || W_z < -W_max || W_z > W_max || t_coeff < 0 );
        } while(t_coeff < 0 || fabs(W_x) > W_max || fabs(W_z) > W_max );

        double t = V_C - sqrt(t_coeff);

        // Compute I
        double I_x = t * V_x;
        double I_y = t * V_y;
        double I_z = t * V_z; 

        // Compute N
        double x_diff = I_x - C_x;
        double y_diff = I_y - C_y;
        double z_diff = I_z - C_z;
        // double I_mins_C_mag = sqrt(x_diff*x_diff + y_diff*y_diff + z_diff*z_diff);

        double N_x = x_diff * inv_R;
        double N_y = y_diff * inv_R;
        double N_z = z_diff * inv_R;

        // Compute S
        x_diff = light_source_x - I_x;
        y_diff = light_source_y - I_y;
        z_diff = light_source_z - I_z;
        double inv_L_mins_I_mag = 1 / sqrt(x_diff*x_diff + y_diff*y_diff + z_diff*z_diff);

        double S_x = x_diff * inv_L_mins_I_mag;
        double S_y = y_diff * inv_L_mins_I_mag;
        double S_z = z_diff * inv_L_mins_I_mag;

        // Compute b
        double S_N = (S_x * N_x) + (S_y * N_y) + (S_z * N_z);
        double b = max(0.0,S_N);

        int i = (W_x + W_max) * grid_scaling;
        int j = (W_z + W_max) * grid_scaling;

        // G[i*ngrid + j] += b;
        atomicAdd(&G[i*ngrid + j], b);
    }
    atomicAdd(sample_count, local_sample_count);
}

int main(int argc, char **argv){

    if(argc < 4){
        fprintf(stderr, "Usage: ./raytrace nrays ngrid nblocks ntpb\n");
        return 1;
    }

    const long nrays = atol(argv[1]);
    const int ngrid = atoi(argv[2]);
    const int nblocks = atoi(argv[3]);
    const int ntpb = atoi(argv[4]);

    cudaEvent_t start_total, stop_total;    /* timers */
    cudaEvent_t start_kernel, stop_kernel;    /* timers */
    float elapsed_time_kernel;
    float elapsed_time_total;
    long seed = time(NULL);

    printf("Number of Rays : %li\n",nrays);
    printf("Window resolution : %i\n",ngrid);
    printf("Number of Blocks : %i\n",nblocks);
    printf("Threads/Block : %i\n",ntpb);    

    cudaEventCreate(&start_total);    cudaEventCreate(&stop_total);
    cudaEventCreate(&start_kernel);    cudaEventCreate(&stop_kernel);

    /* launch and time code execution */
    cudaEventRecord(start_total, 0);

    double *G;  /* host pointers */
    unsigned long long *sample_count;

    double *G_d;       /* device pointers */
    unsigned long long *sample_count_d;

    /* allocate host memory */
    assert (cudaMallocHost((void **) &G, ngrid*ngrid*sizeof(double)) == cudaSuccess);
    assert (cudaMallocHost((void **) &sample_count, sizeof(unsigned long long)) == cudaSuccess);

    /* initialize Grid matrix to 0 */
    for (int i = 0; i < ngrid; ++i){
        for (int j = 0; j < ngrid; ++j){
            G[ngrid*i + j] = 0;
        }
    }
    *sample_count = 0;

    /* allocate memory on device */
    assert (cudaMalloc((void **) &G_d, ngrid*ngrid*sizeof(double)) == cudaSuccess);
    assert (cudaMalloc((void **) &sample_count_d, sizeof(unsigned long long)) == cudaSuccess);

    /* copy host data to device pointers */
    assert(cudaMemcpy(G_d,G,ngrid*ngrid*sizeof(double),cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(sample_count_d,sample_count,sizeof(unsigned long long),cudaMemcpyHostToDevice) == cudaSuccess);
  
    /* launch and time kernel code */
    cudaEventRecord(start_kernel, 0);

    processRays<<<nblocks,ntpb>>>(G_d,sample_count_d,nrays,ngrid,seed);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));

    cudaEventRecord(stop_kernel, 0);
    cudaEventSynchronize(stop_kernel);
    cudaEventElapsedTime(&elapsed_time_kernel, start_kernel, stop_kernel);

    assert(cudaMemcpy(G,G_d,ngrid*ngrid*sizeof(double),cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(sample_count,sample_count_d,sizeof(unsigned long long),cudaMemcpyDeviceToHost) == cudaSuccess);

    cudaEventRecord(stop_total, 0);
    cudaEventSynchronize(stop_total);
    cudaEventElapsedTime(&elapsed_time_total, start_total, stop_total);

    printf("Kernel time: %f(s)\n",elapsed_time_kernel/1000);
    printf("Total time: %f(s)\n",elapsed_time_total/1000);
    
    FILE *datafile = fopen("ray_traced.bin","wb");
    for(int i = 0; i < ngrid; i++){
        fwrite(&G[i*ngrid], sizeof(double), ngrid, datafile);
    }

    printf("Number of Sample Rays: %llu\n", *sample_count);
    // printf("Total Time Taken: %f seconds\n", tf-ts);

    cudaFreeHost(G);    cudaFreeHost(sample_count);
    cudaFree(G_d);  cudaFree(sample_count_d);
    cudaEventDestroy(start_kernel);    cudaEventDestroy(stop_kernel);
    cudaEventDestroy(start_total);    cudaEventDestroy(stop_total);

    return 0;
}
