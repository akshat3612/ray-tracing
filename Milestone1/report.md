---
geometry: margin=0.9in
header-includes:
  - \usepackage{graphicx}
  - \usepackage{float}
---

# Project 2, Milestone 1: Serial Ray Tracing

**Name:** Akshat Singhania  
**CNET ID:** singhania

**Date:** February 2026

## Overview

Serial Monte Carlo ray tracer rendering a reflective sphere with Lambertian shading. Traces 1 billion view rays through a 1000×1000 window grid.

## Implementation

- **PRNG:** PCG32 (period 2^64, 2^63 streams) — chosen over `rand()` for longer period and better statistical quality across 7+ billion total samples.
- **Sampling:** phi uniform in [0, pi], cos(theta) uniform in [-1, 1] for unbiased sphere sampling.
- **Optimizations:** Precomputed loop invariants (|C|^2, R^2 - |C|^2, 1/R), eliminated redundant `sqrt` in normal computation, raw PCG32 output with float normalization, `-ffast-math` for sincos merging.

## Benchmark Parameters

| Parameter | Variable | Value |
|-----------|----------|-------|
| Light source | L | (4, 4, -1) |
| Window position | W_Y | 2 |
| Window size | W_max | 2 |
| Sphere center | C | (0, 12, 0) |
| Sphere radius | R | 6 |
| Grid resolution | n | 1000 |
| Number of rays | N_rays | 1,000,000,000 |

## Results

| Description | Value |
|-------------|-------|
| PRNG | PCG32 (pcg-c-basic) |
| Language | C |
| Compiler Options | `gcc-15 -O3 -march=native -Wall -ffast-math -lm` |
| Rejected Rays | 6,464,263,065 (~6.5x) |
| **Serial Time (Caslake)** | **327.62 seconds** |
| **Serial Time (Apple M4 Pro)** | **147.45 seconds** |

## Rendered Output

![Ray-Traced Sphere Rendering](Ray_Traced_Sphere_Rendering.png)
