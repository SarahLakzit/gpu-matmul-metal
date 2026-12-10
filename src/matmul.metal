// gpu-matmul-metal — matrix multiplication kernels for Apple GPUs (Metal).
//
// Two versions of the same math, C = A x B for square N x N float matrices:
//
//   matmul_naive : each GPU thread computes one output element by itself.
//                  Simple, correct, but every thread re-reads the same data
//                  from slow global memory.
//
//   matmul_tiled : a group of 16x16 threads cooperates. Each group loads a
//                  16x16 tile of A and B into fast on-chip "threadgroup"
//                  memory once, then all 256 threads reuse it. This is the
//                  classic GPU optimization: fewer slow memory trips.
//
#include <metal_stdlib>
using namespace metal;

constant uint TILE = 16;

kernel void matmul_naive(device const float* A [[buffer(0)]],
                         device const float* B [[buffer(1)]],
                         device float*       C [[buffer(2)]],
                         constant uint&      N [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= N || col >= N) return;
    float acc = 0.0f;
    for (uint k = 0; k < N; ++k) {
        acc += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

kernel void matmul_tiled(device const float* A [[buffer(0)]],
                         device const float* B [[buffer(1)]],
                         device float*       C [[buffer(2)]],
                         constant uint&      N [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]],
                         uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup float As[TILE][TILE];
    threadgroup float Bs[TILE][TILE];

    uint row = gid.y;
    uint col = gid.x;
    float acc = 0.0f;

    uint ntiles = (N + TILE - 1) / TILE;
    for (uint t = 0; t < ntiles; ++t) {
        uint a_col = t * TILE + tid.x;
        uint b_row = t * TILE + tid.y;
        // Guarded loads: threads outside the matrix load 0 (edge tiles).
        As[tid.y][tid.x] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[tid.y][tid.x] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < TILE; ++k) {
            acc += As[tid.y][k] * Bs[k][tid.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < N && col < N) C[row * N + col] = acc;
}
