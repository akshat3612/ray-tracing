#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include "omp.h"
#include "pcg_basic.h"

int main(int argc, char **argv){

    if(argc < 10){
        fprintf(stderr, "Usage: ./ray L_x L_y L_z W_y W_max C_x C_y C_z R nThreads\n");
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
    const int n = 1000;
    const long N_rays = (long)1e9; 
    const int nthreads = atof(argv[10]);
    omp_set_num_threads(nthreads);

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

    const double ts = omp_get_wtime();

    double (*G)[n] = calloc(n * n, sizeof(double));

    long rejected_rays = 0;

    // Precomputations
    const double grid_scaling = n / (W_max * 2);
    const double C_C = (C_x * C_x) + (C_y * C_y) + (C_z * C_z);
    const double R2_minus_C_C_2 = R * R - C_C;
    const double inv_R = 1.0 / R;
    const double phi_bound = M_PI / 4294967295.0;
    const double cos_bound = 2.0 / 4294967295.0;

    #pragma omp parallel default(none) shared(grid_scaling,C_C,R2_minus_C_C_2,inv_R,phi_bound,cos_bound,N_rays,light_source_x, light_source_y, light_source_z, W_y,W_max,C_x, C_y, C_z,n,G) reduction(+:rejected_rays)
    {
        //Each thread gets its own PRNG Sequence
        pcg32_random_t rng_local;
        pcg32_srandom_r(&rng_local, time(NULL) ^ (intptr_t)&printf, omp_get_thread_num());
        double (*G_local)[n] = calloc(n * n, sizeof(double));

        #pragma omp for
        for(int iter = 0; iter < N_rays; iter++){
            // if(iter % 1000000 == 0)printf("Iteration : %i\n",iter/1000000);
            double W_x, W_z, V_x, V_y, V_z, t_coeff, V_C;
            do{
                // Random Sampling of vector V
                double phi = pcg32_random_r(&rng_local) * phi_bound;
                double cos_theta = pcg32_random_r(&rng_local) * cos_bound - 1;
                rejected_rays++;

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
            double b = fmax(0,S_N);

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

    FILE *datafile = fopen("ray_traced.bin","wb");
    for(int i = 0; i < n; i++){
        fwrite(G[i], sizeof(double), n, datafile);
    }

    const double tf = omp_get_wtime();
    printf("Number of Rejected Rays: %li\n", rejected_rays-N_rays);
    printf("Total Time Taken: %f seconds\n", tf-ts);

    free(G);

    return 0;
}