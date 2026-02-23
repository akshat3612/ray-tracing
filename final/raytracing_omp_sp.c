#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include "omp.h"
#include "pcg_basic.h"

int main(int argc, char **argv){

    if(argc < 3){
        fprintf(stderr, "Usage: ./ray nrays ngrid nThreads\n");
        return 1;
    }

    long N_rays = 1000000000;
    int n = 1000;

    N_rays = atol(argv[1]);  // nrays
    n = atoi(argv[2]);   // ngrid
    
    int nthreads = atoi(argv[3]);
    omp_set_num_threads(nthreads);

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

    printf("Window resolution : %i\n",n);
    printf("Number of Rays : %li\n",N_rays);

    const float ts = omp_get_wtime();

    float (*G)[n] = calloc(n * n, sizeof(float));

    long rejected_rays = 0;

    // Precomputations
    const float grid_scaling = n / (W_max * 2);
    const float C_C = (C_x * C_x) + (C_y * C_y) + (C_z * C_z);
    const float R2_minus_C_C_2 = R * R - C_C;
    const float inv_R = 1.0 / R;
    const float phi_bound = M_PI / 4294967295.0;
    const float cos_bound = 2.0 / 4294967295.0;

    #pragma omp parallel default(none) shared(grid_scaling,C_C,R2_minus_C_C_2,inv_R,phi_bound,cos_bound,N_rays,light_source_x, light_source_y, light_source_z, W_y,W_max,C_x, C_y, C_z,n,G) reduction(+:rejected_rays)
    {
        //Each thread gets its own PRNG Sequence
        pcg32_random_t rng_local;
        pcg32_srandom_r(&rng_local, time(NULL) ^ (intptr_t)&printf, omp_get_thread_num());
        float (*G_local)[n] = calloc(n * n, sizeof(float));

        #pragma omp for
        for(int iter = 0; iter < N_rays; iter++){
            // if(iter % 1000000 == 0)printf("Iteration : %i\n",iter/1000000);
            float W_x, W_z, V_x, V_y, V_z, t_coeff, V_C;
            do{
                // Random Sampling of vector V
                float phi = pcg32_random_r(&rng_local) * phi_bound;
                float cos_theta = pcg32_random_r(&rng_local) * cos_bound - 1;
                rejected_rays++;

                float sin_theta = sqrt(1 - cos_theta * cos_theta);

                V_x = sin_theta * cos(phi);
                V_y = sin_theta * sin(phi);
                V_z = cos_theta;

                V_C = (V_x * C_x) + (V_y * C_y) + (V_z * C_z);
                t_coeff = (V_C * V_C) + R2_minus_C_C_2;

                // Vector W
                float y = W_y / V_y;
                W_x = y * V_x;
                W_z = y * V_z;

            } while(t_coeff < 0 || fabs(W_x) > W_max || fabs(W_z) > W_max );

            float t = V_C - sqrt(t_coeff);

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
            float inv_L_mins_I_mag = 1 / sqrt(x_diff*x_diff + y_diff*y_diff + z_diff*z_diff);

            float S_x = x_diff * inv_L_mins_I_mag;
            float S_y = y_diff * inv_L_mins_I_mag;
            float S_z = z_diff * inv_L_mins_I_mag;

            // Compute b
            float S_N = (S_x * N_x) + (S_y * N_y) + (S_z * N_z);
            float b = fmax(0,S_N);

            int i = (W_x + W_max) * grid_scaling;
            int j = (W_z + W_max) * grid_scaling;

            G_local[i][j] += b; 
        }

        #pragma omp critical
        {
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    G[i][j] += G_local[i][j];
        }
        free(G_local);

    }

    const float tf = omp_get_wtime();
    printf("Number of Sampled Rays: %li\n", rejected_rays);
    printf("Total Time Taken: %f seconds\n", tf-ts);

    FILE *datafile = fopen("ray_traced.bin","wb");
    for(int i = 0; i < n; i++){
        fwrite(G[i], sizeof(float), n, datafile);
    }

    free(G);

    return 0;
}