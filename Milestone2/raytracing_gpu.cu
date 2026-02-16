#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <assert.h>
#include <cuda.h>
#include <curand_kernel.h>

#define THREADS_PER_BLOCK 256
#define BLOCKS 512
#define n 1000
#define N_rays 1000000000L

__global__ void processRays(double *G,unsigned long long *rejected_rays,double light_source_x,double light_source_y,double light_source_z,
                            double W_y,double W_max,double C_x,double C_y,double C_z,double R,long seed) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // global thread index
    int stride = blockDim.x * gridDim.x;              // total number of threads (512x256)
    // Precomputations            
    const double grid_scaling = n / (W_max * 2);
    const double C_C = (C_x * C_x) + (C_y * C_y) + (C_z * C_z);
    const double R2_minus_C_C_2 = R * R - C_C;
    const double inv_R = 1.0 / R;

    curandState state;
    curand_init(seed, idx, 0, &state);
    unsigned long long local_rejected = 0;

    for (int iter = idx; iter < N_rays; iter += stride) {
        // each thread processes rays[i], then jumps by stride

        double W_x, W_z, V_x, V_y, V_z, t_coeff, V_C;
        do{
            // Random Sampling of vector V
            double phi = curand_uniform_double(&state) * M_PI;
            double cos_theta = curand_uniform_double(&state) * 2.0 - 1.0;
            local_rejected++;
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

        G[i*n + j] += b;
    }
    atomicAdd(rejected_rays, local_rejected);
}

int main(int argc, char **argv){

    if(argc < 9){
        fprintf(stderr, "Usage: ./ray L_x L_y L_z W_y W_max C_x C_y C_z R\n");
        return 1;
    }

    const double light_source_x = atof(argv[1]);
    const double light_source_y = atof(argv[2]);
    const double light_source_z = atof(argv[3]);
    const double W_y = atof(argv[4]);
    const double W_max = atof(argv[5]);
    const double C_x = atof(argv[6]);
    const double C_y = atof(argv[7]);
    const double C_z = atof(argv[8]);
    const double R = atof(argv[9]);
    cudaEvent_t start, stop;    /* timers */
    float elapsed_time;
    long seed = time(NULL);

    printf("Light Source at (%0.2f, %0.2f, %0.2f)\n",light_source_x, light_source_y, light_source_z);
    printf("Window position (on y-axis at) : %0.2f\n",W_y);
    printf("Window size : %0.2f\n",W_max);
    printf("Sphere position at (%0.2f, %0.2f, %0.2f)\n",C_x, C_y, C_z);
    printf("Sphere Radius : %0.2f\n",R);
    printf("Window resolution : %i\n",n);
    printf("Number of Rays : %li\n",N_rays);

    // https://www.pcg-random.org/using-pcg-c-basic.html
    // PCG Random Number Generator
    // pcg32_random_t rng_global;
    // pcg32_srandom_r(&rng_global, time(NULL) ^ (intptr_t)&printf, 37u);

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // double (*G)[n] = calloc(n * n, sizeof(double));

    double *G;  /* host pointers */
    unsigned long long *rejected_rays;

    double *G_d;       /* device pointers */
    unsigned long long *rejected_rays_d;

    /* allocate host memory */
    assert (cudaMallocHost((void **) &G, n*n*sizeof(double)) == cudaSuccess);
    assert (cudaMallocHost((void **) &rejected_rays, sizeof(unsigned long long)) == cudaSuccess);

    /* initialize Grid matrix to 0 */
    for (int i=0;i<n;++i){
        for (int j=0;j<n;++j){
            G[n*i+j] = 0;
        }
    }
    *rejected_rays = 0;

    /* allocate memory on device */
    assert (cudaMalloc((void **) &G_d, n*n*sizeof(double)) == cudaSuccess);
    assert (cudaMalloc((void **) &rejected_rays_d, sizeof(unsigned long long)) == cudaSuccess);

    /* copy host data to device pointers */
    assert(cudaMemcpy(G_d,G,n*n*sizeof(double),cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(rejected_rays_d,rejected_rays,sizeof(unsigned long long),cudaMemcpyHostToDevice) == cudaSuccess);
  
    /* launch and time kernel code */
    cudaEventRecord( start, 0 ); 

    processRays<<<BLOCKS,THREADS_PER_BLOCK>>>(G_d,rejected_rays_d,light_source_x,light_source_y,light_source_z,
                                                W_y,W_max,C_x,C_y,C_z,R,seed);

    cudaEventRecord( stop, 0 );
    cudaEventSynchronize( stop );
    cudaEventElapsedTime( &elapsed_time, start, stop );

    assert(cudaMemcpy(G,G_d,n*n*sizeof(double),cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(rejected_rays,rejected_rays_d,sizeof(unsigned long long),cudaMemcpyDeviceToHost) == cudaSuccess);

    printf(" time elapsed: %f(s)\n",elapsed_time/1000.);
    
    FILE *datafile = fopen("ray_traced.bin","wb");
    for(int i = 0; i < n; i++){
        fwrite(&G[i*n], sizeof(double), n, datafile);
    }

    printf("Number of Rejected Rays: %li\n", *rejected_rays-N_rays);
    // printf("Total Time Taken: %f seconds\n", tf-ts);

    cudaFreeHost(G);
    cudaFreeHost(rejected_rays);
    cudaFree(G_d);  cudaFree(rejected_rays_d);
    cudaEventDestroy( start );
    cudaEventDestroy( stop );

    return 0;
}
