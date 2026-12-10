// gpu-matmul-metal — host program.
//
// Fills two N x N matrices with deterministic pseudo-random values,
// multiplies them three ways, times each way, and checks the GPU answers
// against the CPU answer:
//
//   cpu   : plain triple loop on the CPU (the honest baseline)
//   naive : one GPU thread per output element
//   tiled : 16x16 threadgroup tiles with fast on-chip memory
//
// Usage:  matmul <cpu|naive|tiled|bench> <N> [iters]
// Output: one CSV line per run: mode,N,seconds,gflops,max_abs_diff
//         max_abs_diff is -1.0 when no CPU reference was computed.
//
// Exit code is 0 on success, 2 if a GPU result mismatches the CPU
// reference beyond tolerance, 1 on usage/hardware errors.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static double now_seconds(void) {
    static mach_timebase_info_data_t info = {0, 0};
    if (info.denom == 0) mach_timebase_info(&info);
    uint64_t t = mach_absolute_time();
    return (double)t * (double)info.numer / (double)info.denom / 1e9;
}

// Deterministic fill so every run (and every machine) sees the same data.
static void fill_random(float* x, size_t n, unsigned seed) {
    srand(seed);
    for (size_t i = 0; i < n; ++i) {
        x[i] = 2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f;  // in [-1, 1)
    }
}

// CPU reference: ikj loop order (row-friendly, much faster than ijk).
static void matmul_cpu(const float* A, const float* B, float* C, uint32_t N) {
    memset(C, 0, (size_t)N * N * sizeof(float));
    for (uint32_t i = 0; i < N; ++i) {
        const float* arow = A + (size_t)i * N;
        float* crow = C + (size_t)i * N;
        for (uint32_t k = 0; k < N; ++k) {
            float a = arow[k];
            const float* brow = B + (size_t)k * N;
            for (uint32_t j = 0; j < N; ++j) {
                crow[j] += a * brow[j];
            }
        }
    }
}

static float max_abs_diff(const float* X, const float* Y, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(X[i] - Y[i]);
        if (d > m) m = d;
    }
    return m;
}

static double gflops(uint32_t N, double seconds) {
    return 2.0 * (double)N * N * N / seconds / 1e9;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "usage: matmul <cpu|naive|tiled|bench> <N> [iters]\n");
            return 1;
        }
        const char* mode = argv[1];
        uint32_t N = (uint32_t)atoi(argv[2]);
        int iters = (argc > 3) ? atoi(argv[3]) : 3;
        if (N == 0 || iters < 1) { fprintf(stderr, "bad N or iters\n"); return 1; }

        int do_cpu   = strcmp(mode, "cpu")   == 0 || strcmp(mode, "bench") == 0;
        int do_naive = strcmp(mode, "naive") == 0 || strcmp(mode, "bench") == 0;
        int do_tiled = strcmp(mode, "tiled") == 0 || strcmp(mode, "bench") == 0;
        if (!do_cpu && !do_naive && !do_tiled) {
            fprintf(stderr, "unknown mode: %s\n", mode);
            return 1;
        }

        size_t elems = (size_t)N * N;
        float* A = malloc(elems * sizeof(float));
        float* B = malloc(elems * sizeof(float));
        float* Cref = malloc(elems * sizeof(float));
        float* Cgpu = malloc(elems * sizeof(float));
        if (!A || !B || !Cref || !Cgpu) { fprintf(stderr, "alloc failed\n"); return 1; }
        fill_random(A, elems, 42u);
        fill_random(B, elems, 7u);

        int have_ref = 0;
        if (do_cpu || do_naive || do_tiled) {
            // CPU reference is needed for verification of any GPU mode.
            double best = 1e30;
            int ref_iters = do_cpu ? iters : 1;
            for (int it = 0; it < ref_iters; ++it) {
                double t0 = now_seconds();
                matmul_cpu(A, B, Cref, N);
                double dt = now_seconds() - t0;
                if (dt < best) best = dt;
            }
            have_ref = 1;
            if (do_cpu) {
                printf("cpu,%u,%.6f,%.3f,-1.0\n", N, best, gflops(N, best));
            }
        }

        if (do_naive || do_tiled) {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device) { fprintf(stderr, "no Metal device\n"); return 1; }

            // Compile the shaders from source at runtime — no separate
            // Metal toolchain step needed.
            NSString* path = @"src/matmul.metal";
            NSString* src = [NSString stringWithContentsOfFile:path
                                                      encoding:NSUTF8StringEncoding
                                                         error:nil];
            if (!src) { fprintf(stderr, "cannot read %s (run from repo root)\n", [path UTF8String]); return 1; }
            NSError* err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
            if (!lib) {
                fprintf(stderr, "shader compile failed: %s\n",
                        [[err localizedDescription] UTF8String]);
                return 1;
            }

            id<MTLCommandQueue> queue = [device newCommandQueue];
            id<MTLBuffer> bufA = [device newBufferWithBytes:A length:elems * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufB = [device newBufferWithBytes:B length:elems * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufC = [device newBufferWithLength:elems * sizeof(float)
                                                     options:MTLResourceStorageModeShared];
            if (!queue || !bufA || !bufB || !bufC) { fprintf(stderr, "buffer alloc failed\n"); return 1; }

            const char* kernels[2] = {"matmul_naive", "matmul_tiled"};
            int want[2] = {do_naive, do_tiled};
            int bad = 0;

            for (int ki = 0; ki < 2; ++ki) {
                if (!want[ki]) continue;
                id<MTLFunction> fn = [lib newFunctionWithName:
                    [NSString stringWithUTF8String:kernels[ki]]];
                id<MTLComputePipelineState> pipe =
                    [device newComputePipelineStateWithFunction:fn error:&err];
                if (!pipe) {
                    fprintf(stderr, "pipeline failed: %s\n",
                            [[err localizedDescription] UTF8String]);
                    return 1;
                }

                double best = 1e30;
                for (int it = 0; it < iters + 1; ++it) {  // +1 warmup, not timed
                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:pipe];
                    [enc setBuffer:bufA offset:0 atIndex:0];
                    [enc setBuffer:bufB offset:0 atIndex:1];
                    [enc setBuffer:bufC offset:0 atIndex:2];
                    [enc setBytes:&N length:sizeof(N) atIndex:3];
                    // Always launch FULL 16x16 threadgroups (rounded up),
                    // never a partial "nonuniform" group: the tiled kernel
                    // needs all 256 threads alive to fill the shared tiles.
                    // Threads outside the matrix load 0 and write nothing.
                    NSUInteger groups = (N + 15) / 16;
                    MTLSize gridGroups = MTLSizeMake(groups, groups, 1);
                    MTLSize group = MTLSizeMake(16, 16, 1);
                    [enc dispatchThreadgroups:gridGroups
                        threadsPerThreadgroup:group];
                    [enc endEncoding];
                    double t0 = now_seconds();
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    double dt = now_seconds() - t0;
                    if (it > 0 && dt < best) best = dt;
                }

                memcpy(Cgpu, [bufC contents], elems * sizeof(float));
                float diff = have_ref ? max_abs_diff(Cref, Cgpu, elems) : -1.0f;
                const char* label = (ki == 0) ? "naive" : "tiled";
                printf("%s,%u,%.6f,%.3f,%.6f\n", label, N, best, gflops(N, best), diff);

                // Tolerance: float rounding differences grow with N; a
                // mismatch here means a real bug, not rounding.
                float tol = 1e-3f * sqrtf((float)N);
                if (have_ref && diff > tol) {
                    fprintf(stderr, "MISMATCH %s N=%u max_abs_diff=%g tol=%g\n",
                            label, N, diff, tol);
                    bad = 1;
                }
            }
            if (bad) return 2;
        }

        free(A); free(B); free(Cref); free(Cgpu);
        return 0;
    }
}
