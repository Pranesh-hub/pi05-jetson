// The feed-forward part of a backbone layer in true 8-bit, on the tensor cores (sm_87).      build: python build.py
//
//   quant : fp16 tokens -> 8-bit, every token divided by its own largest value
//   gated : out = gelu(X G) * (X U)         down : out = residual + X D
// Weights: 8-bit with one scale per output. Nothing is expanded; 1 byte per weight is read from the RAM.
// Tokens and weights are both stored in the order in which the kernel reads them, in tiles of 64 rows (tokens or outputs) x 32 inputs = 2 KB:
//   block of 128 words = 16 rows x 32 inputs: word = ((row & 7) * 4 + (input >> 2 & 3)) * 4 + e, so that every thread loads its 4 words with one instruction.
//   tokens: e = (row >> 3 & 1) + 2 * (input >> 4 & 1), the four parts of an mma operand;  weights: e = 2 * (output >> 3 & 1) + (input >> 4 & 1), the operands of two mma
// so a tile is one run of memory, and the 32 threads of a warp always read 32 different banks of the shared memory.
// Blocks of the same weights and different tokens are neighbours (blockIdx.x), so that they run together and share the weights through the L2 cache.
// Fragment layout: PTX ISA, "Matrix Fragments for mma.m16n8k32", .s8.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#define PHASES                                                              // the ring position is fixed at compile time: no address calculations
#define VARIANTS V(2, 3) V(3, 3) V(1, 4) V(1, 6)                             // V(WR, D): WR x 64 tokens per block, D chunks of 32 inputs in flight

static __device__ __forceinline__ void mma8(int *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void fetch16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src));
}
// Ask for the weights of the next product while the memory has nothing to do: they are then in the L2 cache (4 MB) when they are needed. Nobody waits for it, and no result depends on it.
#ifndef AHEAD
#define AHEAD 32
#endif
static __device__ __forceinline__ void ahead(const uint8_t *next, int from, int to, int me, int all) {
    for (int i = from + me; i < to; i += all) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(next + (size_t)i * AHEAD));
}
template <int N> static __device__ __forceinline__ void wait_all_but() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// FAST_TANH=1: tanh with the instruction of the GPU, relative error about 2^-11, like the rounding to fp16. For vision and the expert; in the backbone it was slower.
#ifndef FAST_TANH
#define FAST_TANH 0
#endif
template <bool FAST> static __device__ __forceinline__ float gelu(float x) {
    float t = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    if constexpr (FAST) asm("tanh.approx.f32 %0, %0;" : "+f"(t)); else t = tanhf(t);
    return 0.5f * x * (1.f + t);
}

#define HALF (WR > 2 ? u >> 7 : i >> 7)
#define REST (WR > 2 ? u & 127 : tid + (i & 127))
template <int N> struct Int { static constexpr int value = N; };

template <int WR, int D, int MODE>                                           // 0 gated, 1 down, 2 add: h (fp32) += X D * gate, for the action expert, 3: part gridDim.z of X D, summed as integers (exact in any order), 4: out = gelu<FAST_TANH && (WR == 1 || MODE == 4)>(X W + bias), 5: h (fp32) += X W + bias, 6: out = X W, 7: out = X W + bias
__global__ void ffn8(const uint8_t *X, const float *rx, const uint8_t *W0, const float *s0, const uint8_t *W1, const float *s1, const half *res, half *out, int S, int K, int N) {
    constexpr bool GATED = MODE == 0;
    __shared__ __align__(16) uint32_t w[D][2][512], x[D][WR][512];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, grp = lane >> 2, tig = lane & 3, wr = warp >> 1, wc = warp & 1, chunks = K / 32 / (MODE == 3 ? gridDim.z : 1);
    const int row0 = (blockIdx.x * WR + wr) * 64, n0 = blockIdx.y * (GATED ? 64 : 128), tiles = (S + 63) / 64, parts = MODE == 3 ? gridDim.z : 1;
    const bool active = row0 < S; const size_t skip = MODE == 3 ? (size_t)blockIdx.z * chunks * 2048 : 0; (void)parts;
    const uint8_t *src0 = W0 + (size_t)(n0 >> 6) * K * 64, *src1 = (GATED ? W1 : W0) + (size_t)((n0 >> 6) + (GATED ? 0 : 1)) * K * 64;
    int acc[2][4][4][4];                                                     // [half][8 outputs][16 tokens][fragment]
#pragma unroll
    for (int i = 0; i < 128; i++) (&acc[0][0][0][0])[i] = 0;

    auto issue = [&](int c) {
        if (c < chunks) {
            const int l = c % D;
#pragma unroll
            for (int i = 0; i < 256; i += 64 * WR) {
                const int u = tid + i;
                if (u < 256) fetch16(&w[l][HALF][REST * 4], (HALF ? src1 : src0) + skip + (size_t)c * 2048 + REST * 16);
            }
#pragma unroll
            for (int i = 0; i < 128 * WR; i += 64 * WR) {
                const int u = tid + i, t = blockIdx.x * WR + HALF; (void)u;
                if (t < tiles) fetch16(&x[l][HALF][REST * 4], X + (size_t)t * K * 64 + skip + (size_t)c * 2048 + REST * 16);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
#ifdef PHASES
    auto issue_at = [&](int c, auto phase) {
        constexpr int l = decltype(phase)::value;
        if (c < chunks) {
#pragma unroll
            for (int i = 0; i < 256; i += 64 * WR) {
                const int u = tid + i;
                if (u < 256) fetch16(&w[l][HALF][REST * 4], (HALF ? src1 : src0) + skip + (size_t)c * 2048 + REST * 16);
            }
#pragma unroll
            for (int i = 0; i < 128 * WR; i += 64 * WR) {
                const int u = tid + i, t = blockIdx.x * WR + HALF; (void)u;
                if (t < tiles) fetch16(&x[l][HALF][REST * 4], X + (size_t)t * K * 64 + skip + (size_t)c * 2048 + REST * 16);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
#endif
#pragma unroll
    for (int i = 0; i < D - 1; i++) issue(i);
#ifdef PHASES   // the ring position is a constant in every copy of the loop body: no address calculations
    auto body = [&](int c, auto phase) {
        constexpr int l = decltype(phase)::value;
        wait_all_but<D - 2>();                                               // chunk c is here
        __syncthreads();                                                     // .. for all threads, and nobody needs chunk c - 1 any more
        issue_at(c + D - 1, Int<(l + D - 1) % D>());
        if (!active) return;
        uint32_t a[4][4];
#pragma unroll
        for (int f = 0; f < 4; f++) {
            const uint4 v = *(const uint4 *)&x[l][wr][f * 128 + lane * 4]; a[f][0] = v.x; a[f][1] = v.y; a[f][2] = v.z; a[f][3] = v.w;
        }
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const uint4 v = *(const uint4 *)&w[l][m][(wc * 4 + j) * 64 + lane * 4];
#pragma unroll
                for (int f = 0; f < 4; f++) mma8(acc[m][j][f], a[f], v.x, v.y);
#pragma unroll
                for (int f = 0; f < 4; f++) mma8(acc[m][j + 1][f], a[f], v.z, v.w);
            }
    };
    for (int c = 0; c < chunks; c += D) {
        body(c, Int<0>());
        if (c + 1 < chunks) body(c + 1, Int<1>());
        if (c + 2 < chunks) body(c + 2, Int<2>());
        if constexpr (D > 3) if (c + 3 < chunks) body(c + 3, Int<3 % D>());
        if constexpr (D > 4) if (c + 4 < chunks) body(c + 4, Int<4 % D>());
        if constexpr (D > 5) if (c + 5 < chunks) body(c + 5, Int<5 % D>());
    }
#else
    for (int c = 0; c < chunks; c++) {
        wait_all_but<D - 2>();                                               // chunk c is here
        __syncthreads();                                                     // .. for all threads, and nobody needs chunk c - 1 any more
        issue(c + D - 1);
        if (!active) continue;
        const int l = c % D;
        uint32_t a[4][4];
#pragma unroll
        for (int f = 0; f < 4; f++) {
            const uint32_t *p = &x[l][wr][f * 128 + lane];                   // + 32: inputs 16 .. 31,  + 64: 8 tokens further
            a[f][0] = p[0]; a[f][1] = p[64]; a[f][2] = p[32]; a[f][3] = p[96];
        }
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t *p = &w[l][m][(wc * 4 + j) * 64 + lane];
                const uint32_t b0 = p[0], b1 = p[32];
#pragma unroll
                for (int f = 0; f < 4; f++) mma8(acc[m][j][f], a[f], b0, b1);
            }
    }
#endif
    if constexpr (WR > 1) {                                                  // many tokens: few registers matter more (with the way below, the backbone took 98 instead of 81 ms)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int f = 0; f < 4; f++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int y = row0 + f * 16 + grp + 8 * r, n = n0 + wc * 32 + j * 8 + tig * 2;
                if (y >= S) continue;
                const float q = rx[y];
                const int *g = &acc[0][j][f][2 * r], *u = &acc[1][j][f][2 * r];
                const size_t to = (size_t)y * N + n;
                auto two = [](const float *at) { return *(const float2 *)at; };             // pairs: one load instead of two
                const float2 sa = MODE == 3 ? float2{} : two(s0 + n), sb = MODE == 3 ? float2{} : GATED ? two(s1 + n) : two(s0 + n + 64);
                constexpr bool EXTRA = MODE == 2 || MODE == 4 || MODE == 5 || MODE == 7, SUM = MODE == 2 || MODE == 5;
                const float *ep = (const float *)res + n; const float2 ea = EXTRA ? two(ep) : float2{}, eb = EXTRA ? two(ep + 64) : float2{};
                float *hp = (float *)out + to; const float2 ha = SUM ? two(hp) : float2{}, hb = SUM ? two(hp + 64) : float2{};
                if (GATED) {
                    *(half2 *)(out + to) = __floats2half2_rn(gelu<FAST_TANH && (WR == 1 || MODE == 4)>(g[0] * q * sa.x) * (u[0] * q * sb.x), gelu<FAST_TANH && (WR == 1 || MODE == 4)>(g[1] * q * sa.y) * (u[1] * q * sb.y));
                } else if (MODE == 6) {
                    *(half2 *)(out + to) = __floats2half2_rn(g[0] * q * sa.x, g[1] * q * sa.y);
                    *(half2 *)(out + to + 64) = __floats2half2_rn(u[0] * q * sb.x, u[1] * q * sb.y);
                } else if (MODE == 7) {
                    *(half2 *)(out + to) = __floats2half2_rn(g[0] * q * sa.x + ea.x, g[1] * q * sa.y + ea.y);
                    *(half2 *)(out + to + 64) = __floats2half2_rn(u[0] * q * sb.x + eb.x, u[1] * q * sb.y + eb.y);
                } else if (MODE == 4) {
                    *(half2 *)(out + to) = __floats2half2_rn(gelu<FAST_TANH && (WR == 1 || MODE == 4)>(g[0] * q * sa.x + ea.x), gelu<FAST_TANH && (WR == 1 || MODE == 4)>(g[1] * q * sa.y + ea.y));
                    *(half2 *)(out + to + 64) = __floats2half2_rn(gelu<FAST_TANH && (WR == 1 || MODE == 4)>(u[0] * q * sb.x + eb.x), gelu<FAST_TANH && (WR == 1 || MODE == 4)>(u[1] * q * sb.y + eb.y));
                } else if (MODE == 5) {
                    *(float2 *)hp = make_float2(ha.x + (g[0] * q * sa.x + ea.x), ha.y + (g[1] * q * sa.y + ea.y));
                    *(float2 *)(hp + 64) = make_float2(hb.x + (u[0] * q * sb.x + eb.x), hb.y + (u[1] * q * sb.y + eb.y));
                } else if (MODE == 2) {                                      // res: the gate (fp32, one per output), out: the running sum h (fp32)
                    *(float2 *)hp = make_float2(ha.x + (g[0] * q * sa.x * ea.x), ha.y + (g[1] * q * sa.y * ea.y));
                    *(float2 *)(hp + 64) = make_float2(hb.x + (u[0] * q * sb.x * eb.x), hb.y + (u[1] * q * sb.y * eb.y));
                } else {
                    const float2 v = __half22float2(*(const half2 *)(res + to)), z = __half22float2(*(const half2 *)(res + to + 64));
                    *(half2 *)(out + to) = __floats2half2_rn(v.x + g[0] * q * sa.x, v.y + g[1] * q * sa.y);
                    *(half2 *)(out + to + 64) = __floats2half2_rn(z.x + u[0] * q * sb.x, z.y + u[1] * q * sb.y);
                }
            }
    } else {
    // The results. Everything that is read here is read in one go and only then used: loads that wait for each other cost more time than all the products (25 Dec: 279 -> 251 us per expert layer).
    constexpr bool EXTRA = MODE == 2 || MODE == 4 || MODE == 5 || MODE == 7, SUM = MODE == 2 || MODE == 5, FT = FAST_TANH && (WR == 1 || MODE == 4);
    auto two = [](const float *at) { return *(const float2 *)at; };                         // pairs: one load instead of two
    float q[8]; float2 sa[4], sb[4], ea[4], eb[4];
    const int n1 = n0 + wc * 32 + tig * 2, y0 = row0 + grp; const float *ep = (const float *)res + n1;
#pragma unroll
    for (int e = 0; e < 8; e++) q[e] = MODE != 3 && y0 + e * 8 < S ? rx[y0 + e * 8] : 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        if (MODE != 3) { sa[j] = two(s0 + n1 + j * 8); sb[j] = GATED ? two(s1 + n1 + j * 8) : two(s0 + n1 + j * 8 + 64); }
        if (EXTRA) { ea[j] = two(ep + j * 8); eb[j] = two(ep + j * 8 + 64); }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float2 ha[8], hb[8];                                                 // what is there already
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int y = y0 + e * 8; const size_t to = (size_t)y * N + n1 + j * 8;
            if ((SUM || MODE == 1) && y < S) {
                if (SUM) { ha[e] = two((const float *)out + to); hb[e] = two((const float *)out + to + 64); }
                else { const half2 a = *(const half2 *)(res + to), b = *(const half2 *)(res + to + 64); ha[e] = __half22float2(a); hb[e] = __half22float2(b); }
            }
        }
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int y = y0 + e * 8, f = e >> 1, r = e & 1; const size_t to = (size_t)y * N + n1 + j * 8;
            if (y >= S) continue;
            const int *g = &acc[0][j][f][2 * r], *u = &acc[1][j][f][2 * r];
            const float gx = g[0] * q[e] * sa[j].x, gy = g[1] * q[e] * sa[j].y, ux = u[0] * q[e] * sb[j].x, uy = u[1] * q[e] * sb[j].y;
            if (MODE == 3) {                                                 // every part has its own sums, finish_kernel adds them up
                int *h = (int *)out + (size_t)blockIdx.z * S * N + to;
                *(int2 *)h = make_int2(g[0], g[1]); *(int2 *)(h + 64) = make_int2(u[0], u[1]);
            } else if (GATED) {
                *(half2 *)(out + to) = __floats2half2_rn(gelu<FT>(gx) * ux, gelu<FT>(gy) * uy);
            } else if (MODE == 6) {
                *(half2 *)(out + to) = __floats2half2_rn(gx, gy); *(half2 *)(out + to + 64) = __floats2half2_rn(ux, uy);
            } else if (MODE == 7) {
                *(half2 *)(out + to) = __floats2half2_rn(gx + ea[j].x, gy + ea[j].y); *(half2 *)(out + to + 64) = __floats2half2_rn(ux + eb[j].x, uy + eb[j].y);
            } else if (MODE == 4) {
                *(half2 *)(out + to) = __floats2half2_rn(gelu<FT>(gx + ea[j].x), gelu<FT>(gy + ea[j].y)); *(half2 *)(out + to + 64) = __floats2half2_rn(gelu<FT>(ux + eb[j].x), gelu<FT>(uy + eb[j].y));
            } else if (MODE == 5) {
                *(float2 *)((float *)out + to) = make_float2(ha[e].x + (gx + ea[j].x), ha[e].y + (gy + ea[j].y)); *(float2 *)((float *)out + to + 64) = make_float2(hb[e].x + (ux + eb[j].x), hb[e].y + (uy + eb[j].y));
            } else if (MODE == 2) {                                          // res: the gate (fp32, one per output), out: the running sum h (fp32)
                *(float2 *)((float *)out + to) = make_float2(ha[e].x + (gx * ea[j].x), ha[e].y + (gy * ea[j].y)); *(float2 *)((float *)out + to + 64) = make_float2(hb[e].x + (ux * eb[j].x), hb[e].y + (uy * eb[j].y));
            } else {
                *(half2 *)(out + to) = __floats2half2_rn(ha[e].x + gx, ha[e].y + gy); *(half2 *)(out + to + 64) = __floats2half2_rn(hb[e].x + ux, hb[e].y + uy);
            }
        }
    }
    }
}

// the sums of the 4 parts of MODE 3, exact in any order
// Two steps of the action expert at once: the T tokens of the second step stand 64 rows after those of the first, so that both share every load of the weights in ffn8. Block i -> its row
static __device__ __forceinline__ int row_of(int i, int T) { return i < T ? i : i + 64 - T; }
static __device__ __forceinline__ int four(const int *sum, size_t part, size_t i) { return sum[i] + sum[part + i] + sum[2 * part + i] + sum[3 * part + i]; }
// h (fp32) += sums * scales * gate
__global__ void finish_kernel(int *sum, const float *rx, const float *s, const float *gate, float *h, int S, int N, int T, int ms) {      // T: tokens of one step, ms: from the gate of the first step to that of the second
    const int y = row_of(blockIdx.y, T), n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    const size_t i = (size_t)y * N + n; h[i] += four(sum, (size_t)S * N, i) * rx[y] * s[n] * gate[(y != (int)blockIdx.y ? ms : 0) + n];
}

// one block per token
__global__ void quant_kernel(const half *x, uint8_t *q, float *rx, int K, int T, const uint8_t *next, int lines) {
    __shared__ float top[8];
    const int t = row_of(blockIdx.x, T), tid = threadIdx.x; ahead(next, 0, lines, blockIdx.x * 256 + tid, gridDim.x * 256); const half *p = x + (size_t)t * K; float m = 0.f;
#pragma unroll 4
    for (int k = tid * 8; k < K; k += 2048) {
        const uint4 v = *(const uint4 *)(p + k); const half2 *h = (const half2 *)&v;
#pragma unroll
        for (int i = 0; i < 4; i++) { const float2 f = __half22float2(h[i]); m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y))); }
    }
#pragma unroll
    for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
    if (!(tid & 31)) top[tid >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) m = fmaxf(m, top[i]);
    m = fmaxf(m, 1e-6f);
    if (!tid) rx[t] = m / 127.f;
    const float inv = 127.f / m; const int r = t & 63;
    uint32_t *o = (uint32_t *)(q + (size_t)(t >> 6) * K * 64);
#pragma unroll 4
    for (int k = tid * 8; k < K; k += 2048) {
        const uint4 v = *(const uint4 *)(p + k); const half2 *h = (const half2 *)&v; uint32_t b[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; i++) { const float2 f = __half22float2(h[i >> 1]); b[i >> 2] |= ((uint32_t)__float2int_rn((i & 1 ? f.y : f.x) * inv) & 255u) << (8 * (i & 3)); }
        uint32_t *to = o + (size_t)(k >> 5) * 512 + (r >> 4) * 128 + ((r & 7) * 4 + ((k >> 2) & 3)) * 4 + ((r >> 3) & 1) + ((k >> 4) & 1) * 2; to[0] = b[0]; to[4] = b[1];
    }
}

// 8 numbers with two loads
template <class T4, class T> static __device__ __forceinline__ void eight(const T *from, T *to) {
    const T4 a = *(const T4 *)from, b = *(const T4 *)(from + 4); to[0] = a.x; to[1] = a.y; to[2] = a.z; to[3] = a.w; to[4] = b.x; to[5] = b.y; to[6] = b.z; to[7] = b.w;
}
// h (fp32) -> its adaptive RMS norm in 8-bit: y = h / rms(h) * (1 + mod[0]) + mod[1], divided by its largest value. One block per token.
__global__ void norm_quant_kernel(const float *h, const float *mod, uint8_t *q, float *rx, int K, int T, int ms) {
    __shared__ float a[4], b[4];
    const int t = row_of(blockIdx.x, T), tid = threadIdx.x, warp = tid >> 5; const float *p = h + (size_t)t * K; float s = 0.f, m = 0.f, y[8], up[8], plus[8];
    if (t != (int)blockIdx.x) mod += ms;
    eight<float4>(p + tid * 8, y); eight<float4>(mod + tid * 8, up); eight<float4>(mod + K + tid * 8, plus);      // K = 1024: 128 threads x 8 values
#pragma unroll
    for (int i = 0; i < 8; i++) s += y[i] * y[i];
#pragma unroll
    for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(0xffffffffu, s, i);
    if (!(tid & 31)) a[warp] = s;
    __syncthreads();
    const float n = rsqrtf((a[0] + a[1] + a[2] + a[3]) / K + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; i++) { y[i] = y[i] * n * (1.f + up[i]) + plus[i]; m = fmaxf(m, fabsf(y[i])); }
#pragma unroll
    for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
    if (!(tid & 31)) b[warp] = m;
    __syncthreads();
    m = fmaxf(fmaxf(fmaxf(b[0], b[1]), fmaxf(b[2], b[3])), 1e-6f);
    if (!tid) rx[t] = m / 127.f;
    const float inv = 127.f / m; const int r = t & 63, k = tid * 8; uint32_t o[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; i++) o[i >> 2] |= ((uint32_t)__float2int_rn(y[i] * inv) & 255u) << (8 * (i & 3));
    uint32_t *to = (uint32_t *)(q + (size_t)(t >> 6) * K * 64) + (size_t)(k >> 5) * 512 + (r >> 4) * 128 + ((r & 7) * 4 + ((k >> 2) & 3)) * 4 + ((r >> 3) & 1) + ((k >> 4) & 1) * 2; to[0] = o[0]; to[4] = o[1];
}
// finish_kernel and the norm_quant_kernel that follows it, in one
__global__ void finish_norm_kernel(int *sum, const float *rs, const float *sc, const float *gate, float *h, const float *mod, uint8_t *q, float *rx, int K, int T, int ms, const uint8_t *next, int lines) {
    __shared__ float a[4], b[4];
    const int t = row_of(blockIdx.x, T), tid = threadIdx.x, warp = tid >> 5; ahead(next, 0, lines, blockIdx.x * 128 + tid, gridDim.x * 128); float *p = h + (size_t)t * K; const int *g = sum + (size_t)t * K; const size_t part = (size_t)row_of(gridDim.x - 1, T) * K + K; float s = 0.f, m = 0.f, y[8], up[8], plus[8], sk[8], gk[8]; int v[4][8];
    // K = 1024: 128 threads x 8 values. Everything is read first, in one go
    if (t != (int)blockIdx.x) { gate += ms; mod += ms; }
    const int at = tid * 8; const float rt = rs[t]; eight<float4>(p + at, y); eight<float4>(sc + at, sk); eight<float4>(gate + at, gk); eight<float4>(mod + at, up); eight<float4>(mod + K + at, plus);
#pragma unroll
    for (int i = 0; i < 4; i++) eight<int4>(g + i * part + at, v[i]);
#pragma unroll
    for (int i = 0; i < 8; i++) y[i] += (v[0][i] + v[1][i] + v[2][i] + v[3][i]) * rt * sk[i] * gk[i];
#pragma unroll
    for (int i = 0; i < 8; i++) s += y[i] * y[i];
    *(float4 *)(p + at) = make_float4(y[0], y[1], y[2], y[3]); *(float4 *)(p + at + 4) = make_float4(y[4], y[5], y[6], y[7]);
#pragma unroll
    for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(0xffffffffu, s, i);
    if (!(tid & 31)) a[warp] = s;
    __syncthreads();
    const float n = rsqrtf((a[0] + a[1] + a[2] + a[3]) / K + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; i++) { y[i] = y[i] * n * (1.f + up[i]) + plus[i]; m = fmaxf(m, fabsf(y[i])); }
#pragma unroll
    for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
    if (!(tid & 31)) b[warp] = m;
    __syncthreads();
    m = fmaxf(fmaxf(fmaxf(b[0], b[1]), fmaxf(b[2], b[3])), 1e-6f);
    if (!tid) rx[t] = m / 127.f;
    const float inv = 127.f / m; const int r = t & 63, k = tid * 8; uint32_t o[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; i++) o[i >> 2] |= ((uint32_t)__float2int_rn(y[i] * inv) & 255u) << (8 * (i & 3));
    uint32_t *to = (uint32_t *)(q + (size_t)(t >> 6) * K * 64) + (size_t)(k >> 5) * 512 + (r >> 4) * 128 + ((r & 7) * 4 + ((k >> 2) & 3)) * 4 + ((r >> 3) & 1) + ((k >> 4) & 1) * 2; to[0] = o[0]; to[4] = o[1];
}

struct __align__(16) Four { half2 h[4]; };
static __device__ __forceinline__ void mma16(float *c, const half2 *a, const half2 *b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(*(const uint32_t *)&a[0]), "r"(*(const uint32_t *)&a[1]), "r"(*(const uint32_t *)&a[2]), "r"(*(const uint32_t *)&a[3]), "r"(*(const uint32_t *)&b[0]), "r"(*(const uint32_t *)&b[1]));
}
// The attention of one expert layer. One block per head (8 heads, 8 SMs), 4 warps x 16 query tokens (at most 64).
// qkv (T, 2560) fp16: 8 heads x 256 queries, 256 keys, 256 values of the action tokens; pk, pv (S, 256): the cache. The rotation of queries and own keys happens while loading.
// Keys come in tiles of 32, the cached ones already in reading order and loaded in the background; the softmax is kept up to date from tile to tile. Shared memory layout: 32 neighbouring words = 8 rows x 4 pairs, so every thread has its own bank.
// 128 words = 16 rows x 16 columns, one thread loads its 4 words with one instruction. spot: first operand of an mma (rows = tokens);  turn: second operand (rows = outputs)
static __device__ __forceinline__ int unit(int row, int col, int groups) { return ((row >> 4) * (groups >> 1) + (col >> 4)) * 128 + ((row & 7) * 4 + ((col >> 1) & 3)) * 4; }
static __device__ __forceinline__ int spot(int row, int col, int groups) { return unit(row, col, groups) + ((row >> 3) & 1) + ((col >> 3) & 1) * 2; }
static __device__ __forceinline__ int turn(int row, int col, int groups) { return unit(row, col, groups) + ((row >> 3) & 1) * 2 + ((col >> 3) & 1); }
// The cache of one layer in the order attention_kernel reads it: tiles of 32 keys = keys (32 x 256) and values, turned (256 x 32). Done once per answer.
__global__ void pack_cache_kernel(const half *pk, const half *pv, half2 *to, int S) {
    const int tile = blockIdx.x, tid = threadIdx.x; half2 *K = to + (size_t)tile * 8192, *V = K + 4096;
    for (int u = tid; u < 4096; u += 256) {
        const int key = u >> 7, d = (u & 127) * 2, k = tile * 32 + key;
        K[turn(key, d, 32)] = k < S ? *(const half2 *)(pk + (size_t)k * 256 + d) : __float2half2_rn(0.f);
        const int kp = u >> 8, dim = u & 255, q = tile * 32 + kp * 2; const half z = __float2half_rn(0.f);
        V[turn(dim, kp * 2, 4)] = __halves2half2(q < S ? pv[(size_t)q * 256 + dim] : z, q + 1 < S ? pv[(size_t)(q + 1) * 256 + dim] : z);
    }
}
#ifndef UNR
#define UNR 16                                                              // many loads on their way at once, instead of one after the other
#endif
constexpr int LOADS = UNR;
__global__ void attention_kernel(const half *qkv, const half2 *cache, const float *cs, const float *sn, half *out, int T, int S, const uint8_t *next, int lines) {
    extern __shared__ __align__(16) half2 mem[];
    half2 *Q = mem, *ring = mem + 8192;                                      // 64 x 256;  2 x (keys 32 x 256, values 256 x 32)
    const int hd = blockIdx.x, tid = threadIdx.x, lane = tid & 31, side = (tid >> 5) & 1, warp = tid >> 6, other = tid ^ 32, grp = lane >> 2, tig = lane & 3, tiles = (S + 31) / 32, own = (T + 31) / 32, share = (lines + tiles + own - 1) / (tiles + own);
    qkv += (size_t)blockIdx.y * 64 * 2560; out += (size_t)blockIdx.y * 64 * 2048; if (blockIdx.y) lines = 0;              // the second step
    auto turned = [&](const half *x, int row, int d, half2 &lo, half2 &hi) { // pair d, d + 1 (d < 128) and its partners 128 further, rotated by the position
        const float2 a = __half22float2(*(const half2 *)(x + d)), b = __half22float2(*(const half2 *)(x + d + 128)), c = *(const float2 *)(cs + row * 256 + d), s = *(const float2 *)(sn + row * 256 + d);
        lo = __floats2half2_rn(a.x * c.x - b.x * s.x, a.y * c.y - b.y * s.y); hi = __floats2half2_rn(b.x * c.x + a.x * s.x, b.y * c.y + a.y * s.y);
    };
    auto issue = [&](int t) {
        if (t < tiles)
            for (int u = tid; u < 2048; u += 256) fetch16(ring + (t & 1) * 8192 + u * 4, cache + (size_t)t * 8192 + u * 4);
        asm volatile("cp.async.commit_group;\n");
    };
    issue(0);
#pragma unroll (LOADS)
    for (int u = tid; u < 4096; u += 256) {
        const int row = u >> 6, d = (u & 63) * 2; half2 lo = __float2half2_rn(0.f), hi = lo;
        if (row < T) turned(qkv + (size_t)row * 2560 + hd * 256, row, d, lo, hi);
        Q[spot(row, d, 32)] = lo; Q[spot(row, d + 128, 32)] = hi;
    }
    float O[16][4], top[2] = {-1e30f, -1e30f}, sum[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 64; i++) (&O[0][0])[i] = 0.f;
    for (int t = 0; t < tiles + own; t++) {
        half2 *K = ring + (t & 1) * 8192, *V = K + 4096, *P = K; float *ex = (float *)(K + 1024); const int first = t < tiles ? t * 32 : (t - tiles) * 32, end = t < tiles ? S : T;
        __syncthreads();                                                     // nobody needs tile t - 1 any more
        issue(t + 1); ahead(next, t * share, min((t + 1) * share, lines), hd * 256 + tid, 2048);
        wait_all_but<1>();
        if (t >= tiles) {                                                    // the keys and values of the action tokens themselves
#pragma unroll (LOADS)
            for (int u = tid; u < 2048; u += 256) {
                const int key = first + (u >> 6), d = (u & 63) * 2; half2 lo = __float2half2_rn(0.f), hi = lo;
                if (key < T) turned(qkv + (size_t)key * 2560 + 2048, key, d, lo, hi);
                K[turn(u >> 6, d, 32)] = lo; K[turn(u >> 6, d + 128, 32)] = hi;
            }
#pragma unroll (LOADS)
            for (int u = tid; u < 4096; u += 256) {
                const int kp = u >> 8, dim = u & 255, q = first + kp * 2; const half z = __float2half_rn(0.f);
                V[turn(dim, kp * 2, 4)] = __halves2half2(q < T ? qkv[(size_t)q * 2560 + 2304 + dim] : z, q + 1 < T ? qkv[(size_t)(q + 1) * 2560 + 2304 + dim] : z);
            }
        }
        __syncthreads();
        float C[2][4];
#pragma unroll
        for (int i = 0; i < 8; i++) (&C[0][0])[i] = 0.f;
#pragma unroll 4
        for (int c = 0; c < 16; c++) {
            const Four q = *(const Four *)(Q + (warp * 16 + c) * 128 + lane * 4);
            const Four k = *(const Four *)(K + (side * 16 + c) * 128 + lane * 4); mma16(C[0], q.h, k.h); mma16(C[1], q.h, k.h + 2);
        }
        __syncthreads();                                                     // all have used the keys: P (64 x 32) and ex take their place
        float now[2] = {-1e30f, -1e30f}, part[2][4], old[2];              // each of the two warps has 16 of the 32 keys; they tell each other their largest value and their sums
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int i = 0; i < 4; i++) { float &x = C[j][i]; x = first + side * 16 + j * 8 + tig * 2 + (i & 1) < end ? x * 0.0625f : -1e30f; now[i >> 1] = fmaxf(now[i >> 1], x); }
#pragma unroll
        for (int e = 0; e < 2; e++) { now[e] = fmaxf(now[e], __shfl_xor_sync(0xffffffffu, now[e], 1)); now[e] = fmaxf(now[e], __shfl_xor_sync(0xffffffffu, now[e], 2)); ex[tid + e * 256] = now[e]; }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; e++) { now[e] = fmaxf(fmaxf(now[e], ex[other + e * 256]), top[e]); old[e] = expf(top[e] - now[e]); top[e] = now[e]; }
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const float x = expf(C[j][e * 2] - now[e]), y = expf(C[j][e * 2 + 1] - now[e]); part[e][side * 2 + j] = ex[tid + (2 + j * 2 + e) * 256] = x + y;
                P[spot(warp * 16 + e * 8 + grp, side * 16 + j * 8 + tig * 2, 4)] = __floats2half2_rn(x, y);
            }
#pragma unroll
        for (int j = 0; j < 16; j++) { O[j][0] *= old[0]; O[j][1] *= old[0]; O[j][2] *= old[1]; O[j][3] *= old[1]; }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const float t0 = ex[other + (2 + e) * 256], t1 = ex[other + (4 + e) * 256], m0 = part[e][side * 2], m1 = part[e][side * 2 + 1];
            float add = side ? t0 : m0; add += side ? t1 : m1; add += side ? m0 : t0; add += side ? m1 : t1;      // always in the same order, so that both have the same sum
            add += __shfl_xor_sync(0xffffffffu, add, 1); add += __shfl_xor_sync(0xffffffffu, add, 2); sum[e] = sum[e] * old[e] + add;
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const Four p = *(const Four *)(P + (warp * 2 + c) * 128 + lane * 4);
#pragma unroll
            for (int j = 0; j < 16; j += 2) { const Four v = *(const Four *)(V + (side * 16 + j + c) * 128 + lane * 4); mma16(O[j], p.h, v.h); mma16(O[j + 1], p.h, v.h + 2); }
        }
    }
#pragma unroll
    for (int e = 0; e < 2; e++) {
        const int row = warp * 16 + e * 8 + grp; const float z = 1.f / sum[e];
        if (row < T)
#pragma unroll
            for (int j = 0; j < 16; j++) *(half2 *)(out + (size_t)row * 2048 + hd * 256 + (side * 16 + j) * 8 + tig * 2) = __floats2half2_rn(O[j][e * 2] * z, O[j][e * 2 + 1] * z);
    }
}

// h (fp32) -> its layer norm (x - mean) / deviation * w + b in 8-bit, divided by its largest value. One block per token, 160 threads x 8 values, K <= 1280
__global__ void layer_norm_quant_kernel(const float *h, const float *w, const float *b, uint8_t *q, float *rx, int K, float eps) {
    __shared__ float part[3][5];
    const int t = blockIdx.x, tid = threadIdx.x, k = tid * 8; const bool on = k < K; const float *p = h + (size_t)t * K; float y[8], g[8], o8[8];
    auto four = [&](float *to, const float *from) { const float4 u = *(const float4 *)from, v = *(const float4 *)(from + 4); to[0] = u.x; to[1] = u.y; to[2] = u.z; to[3] = u.w; to[4] = v.x; to[5] = v.y; to[6] = v.z; to[7] = v.w; };
    for (int i = 0; i < 8; i++) y[i] = g[i] = o8[i] = 0.f;
    if (on) { four(y, p + k); four(g, w + k); four(o8, b + k); }             // all loads on their way before the first one is needed
    auto all = [&](int i, float v, bool largest) {                           // sum or largest value over the whole block
#pragma unroll
        for (int d = 16; d; d >>= 1) { const float o = __shfl_xor_sync(0xffffffffu, v, d); v = largest ? fmaxf(v, o) : v + o; }
        if (!(tid & 31)) part[i][tid >> 5] = v;
        __syncthreads();
        v = part[i][0];
#pragma unroll
        for (int d = 1; d < 5; d++) v = largest ? fmaxf(v, part[i][d]) : v + part[i][d];
        return v;
    };
    float s = 0.f, m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += y[i];
    const float mean = all(0, s, false) / K; s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { y[i] = on ? y[i] - mean : 0.f; s += y[i] * y[i]; }
    const float n = rsqrtf(all(1, s, false) / K + eps);
#pragma unroll
    for (int i = 0; i < 8; i++) { y[i] = on ? y[i] * n * g[i] + o8[i] : 0.f; m = fmaxf(m, fabsf(y[i])); }
    m = fmaxf(all(2, m, true), 1e-6f);
    if (!tid) rx[t] = m / 127.f;
    if (!on) return;
    const float inv = 127.f / m; const int r = t & 63; uint32_t o[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; i++) o[i >> 2] |= ((uint32_t)__float2int_rn(y[i] * inv) & 255u) << (8 * (i & 3));
    uint32_t *to = (uint32_t *)(q + (size_t)(t >> 6) * K * 64) + (size_t)(k >> 5) * 512 + (r >> 4) * 128 + ((r & 7) * 4 + ((k >> 2) & 3)) * 4 + ((r >> 3) & 1) + ((k >> 4) & 1) * 2; to[0] = o[0]; to[4] = o[1];
}
// The attention of one vision layer: every picture for itself, 256 tokens, 16 heads x 72. One block per head and picture, 16 warps x 16 queries.
// qkv (S, 3456) fp16: 1152 queries, keys, values. One warp owns whole rows of the softmax, and the scores leave the multiplication in just the order in which
// the next one wants them (same row group, same column pair), so they stay in the registers: nothing to write, nobody to wait for. 72 is filled up to 80 with zeros.
__launch_bounds__(512)
__global__ void vision_attention_kernel(const half *qkv, half *out) {
    extern __shared__ __align__(16) half2 mem[];
    half2 *Q = mem, *K = mem + 10240, *V = mem + 15360;                      // 256 x 80, 128 x 80, 80 x 128: half of the keys and values at a time
    const int hd = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, grp = lane >> 2, tig = lane & 3;
    const half *in = qkv + (size_t)blockIdx.y * 256 * 3456 + hd * 72;
    union Eight { uint4 all; half2 two[4]; half one[8]; __device__ Eight() {} };
#pragma unroll
    for (int u = tid; u < 2560; u += 512) {
        const int row = u / 10, d = u % 10 * 8; Eight q; q.all = make_uint4(0, 0, 0, 0);
        if (d < 72) q.all = *(const uint4 *)(in + (size_t)row * 3456 + d);
#pragma unroll
        for (int i = 0; i < 4; i++) Q[spot(row, d + 2 * i, 10)] = q.two[i];
    }
    auto load = [&](int from) {                                              // keys and values from .. from + 127
        for (int u = tid; u < 1280; u += 512) {
            const int row = u / 10, d = u % 10 * 8; Eight k; k.all = make_uint4(0, 0, 0, 0);
            if (d < 72) k.all = *(const uint4 *)(in + (size_t)(from + row) * 3456 + 1152 + d);
#pragma unroll
            for (int i = 0; i < 4; i++) K[turn(row, d + 2 * i, 10)] = k.two[i];
        }
        for (int u = tid; u < 576; u += 512) {
            const int key = u / 9 * 2, d = u % 9 * 8; Eight a, b; a.all = *(const uint4 *)(in + (size_t)(from + key) * 3456 + 2304 + d); b.all = *(const uint4 *)(in + (size_t)(from + key + 1) * 3456 + 2304 + d);
#pragma unroll
            for (int i = 0; i < 8; i++) V[turn(d + i, key, 16)] = __halves2half2(a.one[i], b.one[i]);
        }
    };
    load(0);
    __syncthreads();
    float O[9][4], top[2] = {-1e30f, -1e30f}, sum[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 36; i++) (&O[0][0])[i] = 0.f;
    for (int t = 0; t < 8; t++) {                                            // 32 keys at a time (64: 143 registers, but only 128 fit with 512 threads)
        if (t == 4) { __syncthreads(); load(128); __syncthreads(); }
        float C[4][4], now[2] = {-1e30f, -1e30f}, add[2] = {0.f, 0.f}; half2 P[2][4];
#pragma unroll
        for (int i = 0; i < 16; i++) (&C[0][0])[i] = 0.f;
#pragma unroll
        for (int c = 0; c < 5; c++) {
            const Four q = *(const Four *)(Q + (warp * 5 + c) * 128 + lane * 4);
#pragma unroll
            for (int j = 0; j < 2; j++) { const Four k = *(const Four *)(K + (((t & 3) * 2 + j) * 5 + c) * 128 + lane * 4); mma16(C[2 * j], q.h, k.h); mma16(C[2 * j + 1], q.h, k.h + 2); }
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int i = 0; i < 4; i++) { C[j][i] *= 0.11785113019775793f; now[i >> 1] = fmaxf(now[i >> 1], C[j][i]); }
#pragma unroll
        for (int e = 0; e < 2; e++) {
            now[e] = fmaxf(now[e], __shfl_xor_sync(0xffffffffu, now[e], 1)); now[e] = fmaxf(fmaxf(now[e], __shfl_xor_sync(0xffffffffu, now[e], 2)), top[e]);
            const float old = expf(top[e] - now[e]); top[e] = now[e];
#pragma unroll
            for (int j = 0; j < 4; j++) { const float x = expf(C[j][e * 2] - now[e]), y = expf(C[j][e * 2 + 1] - now[e]); add[e] += x + y; P[j >> 1][e + (j & 1) * 2] = __floats2half2_rn(x, y); }
            add[e] += __shfl_xor_sync(0xffffffffu, add[e], 1); add[e] += __shfl_xor_sync(0xffffffffu, add[e], 2); sum[e] = sum[e] * old + add[e];
#pragma unroll
            for (int j = 0; j < 9; j++) { O[j][e * 2] *= old; O[j][e * 2 + 1] *= old; }
        }
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
            for (int j = 0; j < 9; j += 2) {
                const Four v = *(const Four *)(V + ((j >> 1) * 8 + (t & 3) * 2 + c) * 128 + lane * 4); mma16(O[j], P[c], v.h);
                if (j < 8) mma16(O[j + 1], P[c], v.h + 2);
            }
    }
#pragma unroll
    for (int e = 0; e < 2; e++) {
        const float z = 1.f / sum[e]; half *o = out + (size_t)(blockIdx.y * 256 + warp * 16 + e * 8 + grp) * 1152 + hd * 72 + tig * 2;
#pragma unroll
        for (int j = 0; j < 9; j++) *(half2 *)(o + j * 8) = __floats2half2_rn(O[j][e * 2] * z, O[j][e * 2 + 1] * z);
    }
}

// The attention half of a backbone layer.
// h (fp16) -> h / rms(h) * w in 8-bit, divided by its largest value. K = 2048: one block per token, 256 threads x 8 values
__global__ void rms_quant_kernel(const half *h, const float *w, uint8_t *q, float *rx, int K, float eps) {
    __shared__ float part[2][8];
    const int t = blockIdx.x, tid = threadIdx.x, k = tid * 8, r = t & 63; float y[8], s = 0.f, m = 0.f;
    const uint4 x = *(const uint4 *)(h + (size_t)t * K + k); const float4 a = *(const float4 *)(w + k), b = *(const float4 *)(w + k + 4); const float g[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; const half2 *x2 = (const half2 *)&x;
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 f = __half22float2(x2[i]); y[2 * i] = f.x; y[2 * i + 1] = f.y; s += f.x * f.x + f.y * f.y; }
#pragma unroll
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (!(tid & 31)) part[0][tid >> 5] = s;
    __syncthreads();
    s = 0.f;
#pragma unroll
    for (int d = 0; d < 8; d++) s += part[0][d];
    const float n = rsqrtf(s / K + eps);
#pragma unroll
    for (int i = 0; i < 8; i++) { y[i] = y[i] * n * g[i]; m = fmaxf(m, fabsf(y[i])); }
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (!(tid & 31)) part[1][tid >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int d = 0; d < 8; d++) m = fmaxf(m, part[1][d]);
    m = fmaxf(m, 1e-6f);
    if (!tid) rx[t] = m / 127.f;
    const float inv = 127.f / m; uint32_t o[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; i++) o[i >> 2] |= ((uint32_t)__float2int_rn(y[i] * inv) & 255u) << (8 * (i & 3));
    uint32_t *to = (uint32_t *)(q + (size_t)(t >> 6) * K * 64) + (size_t)(k >> 5) * 512 + (r >> 4) * 128 + ((r & 7) * 4 + ((k >> 2) & 3)) * 4 + ((r >> 3) & 1) + ((k >> 4) & 1) * 2; to[0] = o[0]; to[4] = o[1];
}
union Eight { uint4 all; half2 two[4]; half one[8]; __device__ Eight() {} };
// 8 numbers and their partners 128 further, turned by the position (cs, sn: the row of this token)
static __device__ __forceinline__ void rotate8(const half *x, const float *cs, const float *sn, int d, Eight &lo, Eight &hi) {
    Eight a, b; a.all = *(const uint4 *)(x + d); b.all = *(const uint4 *)(x + d + 128);
    const float4 c0 = *(const float4 *)(cs + d), c1 = *(const float4 *)(cs + d + 4), s0 = *(const float4 *)(sn + d), s1 = *(const float4 *)(sn + d + 4);
    const float c[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w}, s[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 p = __half22float2(a.two[i]), q = __half22float2(b.two[i]);
        lo.two[i] = __floats2half2_rn(p.x * c[2 * i] - q.x * s[2 * i], p.y * c[2 * i + 1] - q.y * s[2 * i + 1]); hi.two[i] = __floats2half2_rn(q.x * c[2 * i] + p.x * s[2 * i], q.y * c[2 * i + 1] + p.y * s[2 * i + 1]);
    }
}
// keys (turned by the position) and values of the new tokens into the cache. One block per token: 16 threads keys, 32 threads values
__global__ void fill_cache_kernel(const half *qkv, const float *cs, const float *sn, half *pk, half *pv) {
    const int t = blockIdx.x, tid = threadIdx.x; const half *x = qkv + (size_t)t * 2560;
    if (tid < 16) { Eight lo, hi; rotate8(x + 2048, cs + (size_t)t * 256, sn + (size_t)t * 256, tid * 8, lo, hi); *(uint4 *)(pk + (size_t)t * 256 + tid * 8) = lo.all; *(uint4 *)(pk + (size_t)t * 256 + 128 + tid * 8) = hi.all; }
    else *(uint4 *)(pv + (size_t)t * 256 + (tid - 16) * 8) = *(const uint4 *)(x + 2304 + (tid - 16) * 8);
}
// Every token looks at all S tokens. One block per head and 128 queries, 8 warps x 16 queries; one key/value head for all. A warp owns whole rows of the softmax,
// which stays in the registers as in vision_attention_kernel. cache: tiles of 32 keys and values from pack_cache_kernel, loaded in the background.
__global__ void prefix_attention_kernel(const half *qkv, const half2 *cache, const float *cs, const float *sn, half *out, int S) {
    extern __shared__ __align__(16) half2 mem[];
    half2 *Q = mem, *ring = mem + 16384;                                     // 128 x 256;  one tile: keys 32 x 256, values 256 x 32
    const int hd = blockIdx.x, row0 = blockIdx.y * 128, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, grp = lane >> 2, tig = lane & 3, tiles = (S + 31) / 32;
    auto issue = [&](int t) {
        if (t < tiles)
#pragma unroll
            for (int u = tid; u < 2048; u += 256) fetch16(ring + u * 4, cache + (size_t)t * 8192 + u * 4);
        asm volatile("cp.async.commit_group;\n");
    };
    issue(0);
#pragma unroll 2
    for (int u = tid; u < 2048; u += 256) {
        const int row = u >> 4, d = (u & 15) * 8, y = row0 + row; Eight lo, hi; lo.all = hi.all = make_uint4(0, 0, 0, 0);
        if (y < S) rotate8(qkv + (size_t)y * 2560 + hd * 256, cs + (size_t)y * 256, sn + (size_t)y * 256, d, lo, hi);
#pragma unroll
        for (int i = 0; i < 4; i++) { Q[spot(row, d + 2 * i, 32)] = lo.two[i]; Q[spot(row, d + 128 + 2 * i, 32)] = hi.two[i]; }
    }
    const bool active = row0 + warp * 16 < S;
    float O[32][4], top[2] = {-1e30f, -1e30f}, sum[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 128; i++) (&O[0][0])[i] = 0.f;
    for (int t = 0; t < tiles; t++) {
        const half2 *K = ring, *V = K + 4096;
        __syncthreads();                                                     // nobody needs tile t - 1 any more
        if (t) issue(t);
        wait_all_but<0>();
        __syncthreads();
        if (!active) continue;
        float C[4][4], now[2] = {-1e30f, -1e30f}, add[2] = {0.f, 0.f}; half2 P[2][4];
#pragma unroll
        for (int i = 0; i < 16; i++) (&C[0][0])[i] = 0.f;
#pragma unroll 4
        for (int c = 0; c < 16; c++) {
            const Four q = *(const Four *)(Q + (warp * 16 + c) * 128 + lane * 4);
#pragma unroll
            for (int j = 0; j < 2; j++) { const Four k = *(const Four *)(K + (j * 16 + c) * 128 + lane * 4); mma16(C[2 * j], q.h, k.h); mma16(C[2 * j + 1], q.h, k.h + 2); }
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int i = 0; i < 4; i++) { C[j][i] = t * 32 + j * 8 + tig * 2 + (i & 1) < S ? C[j][i] * 0.0625f : -1e30f; now[i >> 1] = fmaxf(now[i >> 1], C[j][i]); }
#pragma unroll
        for (int e = 0; e < 2; e++) {
            now[e] = fmaxf(now[e], __shfl_xor_sync(0xffffffffu, now[e], 1)); now[e] = fmaxf(fmaxf(now[e], __shfl_xor_sync(0xffffffffu, now[e], 2)), top[e]);
            const float old = expf(top[e] - now[e]); top[e] = now[e];
#pragma unroll
            for (int j = 0; j < 4; j++) { const float x = expf(C[j][e * 2] - now[e]), y = expf(C[j][e * 2 + 1] - now[e]); add[e] += x + y; P[j >> 1][e + (j & 1) * 2] = __floats2half2_rn(x, y); }
            add[e] += __shfl_xor_sync(0xffffffffu, add[e], 1); add[e] += __shfl_xor_sync(0xffffffffu, add[e], 2); sum[e] = sum[e] * old + add[e];
#pragma unroll
            for (int j = 0; j < 32; j++) { O[j][e * 2] *= old; O[j][e * 2 + 1] *= old; }
        }
#pragma unroll
        for (int j = 0; j < 32; j += 2)
#pragma unroll
            for (int c = 0; c < 2; c++) { const Four v = *(const Four *)(V + (j + c) * 128 + lane * 4); mma16(O[j], P[c], v.h); mma16(O[j + 1], P[c], v.h + 2); }
    }
#pragma unroll
    for (int e = 0; e < 2; e++) {
        const int y = row0 + warp * 16 + e * 8 + grp; const float z = 1.f / sum[e]; half *o = out + (size_t)y * 2048 + hd * 256 + tig * 2;
        if (y < S)
#pragma unroll
            for (int j = 0; j < 32; j++) *(half2 *)(o + j * 8) = __floats2half2_rn(O[j][e * 2] * z, O[j][e * 2 + 1] * z);
    }
}

template <int MODE>
static int launch(const void *X, const void *rx, const void *W0, const void *s0, const void *W1, const void *s1, const void *res, void *out, int S, int K, int N, int v, void *st) {
    if (S < 1 || K % 32 || N % 128) return -1;
#define V(WR, D) case 10 * WR + D: ffn8<WR, D, MODE><<<dim3((S + 64 * WR - 1) / (64 * WR), N / (MODE == 0 ? 64 : 128)), 64 * WR, 0, (cudaStream_t)st>>>((const uint8_t *)X, (const float *)rx, (const uint8_t *)W0, (const float *)s0, (const uint8_t *)W1, (const float *)s1, (const half *)res, (half *)out, S, K, N); break;
    switch (v) { VARIANTS default: return -2; }
#undef V
    return (int)cudaGetLastError();
}
static int expert_attention(const void *qkv, const void *cache, const void *cs, const void *sn, void *out, int T, int S, const void *next, int bytes_next, void *st, int steps = 1) {
    if (T < 1 || T > 64 || S < 1) return -1;
    const int bytes = 8192 * 3 * 4;
    static const cudaError_t set = cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (set != cudaSuccess) return (int)set;
    attention_kernel<<<dim3(8, steps), 256, bytes, (cudaStream_t)st>>>((const half *)qkv, (const half2 *)cache, (const float *)cs, (const float *)sn, (half *)out, T, S, (const uint8_t *)next, bytes_next / AHEAD);
    return (int)cudaGetLastError();
}
static int quant(const void *x, void *q, void *rx, int S, int K, const void *next, int bytes, void *st, int T = 0) {
    if (K % 32) return -1;
    quant_kernel<<<S, 256, 0, (cudaStream_t)st>>>((const half *)x, (uint8_t *)q, (float *)rx, K, T ? T : S, (const uint8_t *)next, bytes / AHEAD);
    return (int)cudaGetLastError();
}
static int ahead_kb[4] = {1536, 0, 0, 256};                               // measured with bench_ahead.py, 25 Dec: 70.2 -> 68.0 ms; how much is fetched ahead during attention, first normalising, second conversion, second normalising
extern "C" {
void pi05_ahead(int a, int b, int c, int d) { ahead_kb[0] = a; ahead_kb[1] = b; ahead_kb[2] = c; ahead_kb[3] = d; }
int pi05_i8_wide() { return 1; }                                             // tells kernels8.pack which storage order to use
int pi05_i8_quant(const void *x, void *q, void *rx, int S, int K, void *st) { return quant(x, q, rx, S, K, nullptr, 0, st); }
int pi05_i8_gated(const void *X, const void *rx, const void *G, const void *sg, const void *U, const void *su, void *out, int S, int K, int N, int v, void *st) { return launch<0>(X, rx, G, sg, U, su, nullptr, out, S, K, N, v, st); }
int pi05_i8_down(const void *X, const void *rx, const void *W, const void *s, const void *res, void *out, int S, int K, int N, int v, void *st) { return launch<1>(X, rx, W, s, nullptr, nullptr, res, out, S, K, N, v, st); }
int pi05_i8_add(const void *X, const void *rx, const void *W, const void *s, const void *gate, void *h, int S, int K, int N, int v, void *st) { return launch<2>(X, rx, W, s, nullptr, nullptr, gate, h, S, K, N, v, st); }
int pi05_i8_add4(const void *X, const void *rx, const void *W, const void *s, const void *gate, void *h, void *sum, int S, int K, int N, void *st) {
    if (S < 1 || K % 128 || N % 128) return -1;
    ffn8<1, 4, 3><<<dim3((S + 63) / 64, N / 128, 4), 64, 0, (cudaStream_t)st>>>((const uint8_t *)X, (const float *)rx, (const uint8_t *)W, (const float *)s, nullptr, nullptr, nullptr, (half *)sum, S, K, N);
    finish_kernel<<<dim3((N + 255) / 256, S), 256, 0, (cudaStream_t)st>>>((int *)sum, (const float *)rx, (const float *)s, (const float *)gate, (float *)h, S, N, S, 0);
    return (int)cudaGetLastError();
}
static int sums(const void *X, const void *rx, const void *W, const void *s, void *sum, int S, int K, int N, void *st) {
    if (S < 1 || K % 128 || N % 128) return -1;
    ffn8<1, 4, 3><<<dim3((S + 63) / 64, N / 128, 4), 64, 0, (cudaStream_t)st>>>((const uint8_t *)X, (const float *)rx, (const uint8_t *)W, (const float *)s, nullptr, nullptr, nullptr, (half *)sum, S, K, N);
    return (int)cudaGetLastError();
}
int pi05_i8_sums(const void *X, const void *rx, const void *W, const void *s, void *sum, int S, int K, int N, void *st) { return sums(X, rx, W, s, sum, S, K, N, st); }
int pi05_i8_fp16(const void *X, const void *rx, const void *W, const void *s, void *out, int S, int K, int N, int v, void *st) { return launch<6>(X, rx, W, s, nullptr, nullptr, nullptr, out, S, K, N, v, st); }
static int finish_norm(void *sum, const void *rs, const void *sc, const void *gate, void *h, const void *mod, void *q, void *rx, int S, int K, const void *next, int bytes, void *st, int T = 0, int ms = 0) {
    finish_norm_kernel<<<S, 128, 0, (cudaStream_t)st>>>((int *)sum, (const float *)rs, (const float *)sc, (const float *)gate, (float *)h, (const float *)mod, (uint8_t *)q, (float *)rx, K, T ? T : S, ms, (const uint8_t *)next, bytes / AHEAD);
    return (int)cudaGetLastError();
}
// The whole feed-forward half of one expert layer in one call: h (fp32) += ((gelu<FAST_TANH && (WR == 1 || MODE == 4)>(y G) * (y U)) D) * gate
int pi05_i8_expert(const void *y, void *q1, void *r1, const void *G, const void *sg, const void *U, const void *su, void *mid, void *sum, void *q2, void *r2, const void *W, const void *sd, const void *gate, void *h, int S, int K, int N, int v, void *st) {
    int e = pi05_i8_quant(y, q1, r1, S, K, st);
    e |= pi05_i8_gated(q1, r1, G, sg, U, su, mid, S, K, N, v, st);
    e |= pi05_i8_quant(mid, q2, r2, S, N, st);
    return e | pi05_i8_add4(q2, r2, W, sd, gate, h, sum, S, N, K, st);
}
// The feed-forward half of one vision layer: h (fp32) += gelu<FAST_TANH && (WR == 1 || MODE == 4)>(y A + a) B + b.   N is a multiple of 128 (A padded with zeros)
int pi05_i8_vision(const void *y, void *q1, void *r1, const void *A, const void *sa, const void *ba, void *mid, void *q2, void *r2, const void *B, const void *sb, const void *bb, void *h, int S, int K, int N, int v, void *st) {
    int e = pi05_i8_quant(y, q1, r1, S, K, st);
    e |= launch<4>(q1, r1, A, sa, nullptr, nullptr, ba, mid, S, K, N, v, st);
    e |= pi05_i8_quant(mid, q2, r2, S, N, st);
    return e | launch<5>(q2, r2, B, sb, nullptr, nullptr, bb, h, S, N, K, v, st);
}
int pi05_pack_cache(const void *pk, const void *pv, void *to, int S, void *st) {
    pack_cache_kernel<<<(S + 31) / 32, 256, 0, (cudaStream_t)st>>>((const half *)pk, (const half *)pv, (half2 *)to, S);
    return (int)cudaGetLastError();
}
static int norm_quant(const void *h, const void *mod, void *q, void *rx, int S, int K, void *st, int T, int ms) {
    if (K != 1024) return -1;
    norm_quant_kernel<<<S, 128, 0, (cudaStream_t)st>>>((const float *)h, (const float *)mod, (uint8_t *)q, (float *)rx, K, T, ms);
    return (int)cudaGetLastError();
}
int pi05_norm_quant(const void *h, const void *mod, void *q, void *rx, int S, int K, void *st) { return norm_quant(h, mod, q, rx, S, K, st, S, 0); }
// One whole expert layer on h (T, 1024) fp32, in place. p: h, a, b (the two norms: scale, shift, gate), QKV + scales, packed cache, (not used), cos, sin, O + scales, G + s, U + s, D + s, then work space: q1, r1, qkv, att, q2, r2, mid, sum
// next: scale, shift of the following layer; its first norm is then done here together with the last addition. first: this layer has to do its own first norm
int pi05_expert_attention(const void *qkv, const void *cache, const void *cs, const void *sn, void *out, int T, int S, void *st) { return expert_attention(qkv, cache, cs, sn, out, T, S, nullptr, 0, st); }
int pi05_expert_layer3(void **p, const void *next, const void *nextw, int first, int T, int S, void *st) {       // next: first norm of the layer after this one, nextw: its first weights
    const int A = ahead_kb[0] << 10, B = ahead_kb[1] << 10, C = ahead_kb[2] << 10, E = ahead_kb[3] << 10;
    const int K = 1024, N = 4096; void *h = p[0]; const float *a = (const float *)p[1], *b = (const float *)p[2]; void *q1 = p[17], *r1 = p[18], *qkv = p[19], *att = p[20], *q2 = p[21], *r2 = p[22], *mid = p[23], *sum = p[24];
    int e = first ? pi05_norm_quant(h, a, q1, r1, T, K, st) : 0;
    e |= launch<6>(q1, r1, p[3], p[4], nullptr, nullptr, nullptr, qkv, T, K, 2560, 16, st);
    e |= expert_attention(qkv, p[5], p[7], p[8], att, T, S, p[9], A, st);
    e |= pi05_i8_quant(att, q2, r2, T, 2048, st);
    e |= sums(q2, r2, p[9], p[10], sum, T, 2048, K, st);
    e |= finish_norm(sum, r2, p[10], a + 2 * K, h, b, q1, r1, T, K, p[11], B, st);
    e |= pi05_i8_gated(q1, r1, p[11], p[12], p[13], p[14], mid, T, K, N, 16, st);
    e |= quant(mid, q2, r2, T, N, p[15], C, st);
    if (!next) return e | pi05_i8_add4(q2, r2, p[15], p[16], b + 2 * K, h, sum, T, N, K, st);
    e |= sums(q2, r2, p[15], p[16], sum, T, N, K, st);
    return e | finish_norm(sum, r2, p[16], b + 2 * K, h, next, q1, r1, T, K, nextw, nextw ? E : 0, st);
}
// Two steps at once (tokens 0 .. T - 1 and 64 .. 63 + T of all work spaces, 128 rows), ms: numbers from the norms of the first step to those of the second
int pi05_expert_pair(void **p, const void *next, const void *nextw, int first, int T, int S, int ms, int v, void *st) {
    const int K = 1024, N = 4096, R = 64 + T, B = 2 * T; void *h = p[0]; const float *a = (const float *)p[1], *b = (const float *)p[2]; void *q1 = p[17], *r1 = p[18], *qkv = p[19], *att = p[20], *q2 = p[21], *r2 = p[22], *mid = p[23], *sum = p[24];
    int e = first ? norm_quant(h, a, q1, r1, B, K, st, T, ms) : 0;
    e |= launch<6>(q1, r1, p[3], p[4], nullptr, nullptr, nullptr, qkv, R, K, 2560, v, st);
    e |= expert_attention(qkv, p[5], p[7], p[8], att, T, S, p[9], ahead_kb[0] << 10, st, 2);
    e |= quant(att, q2, r2, B, 2048, nullptr, 0, st, T);
    e |= sums(q2, r2, p[9], p[10], sum, R, 2048, K, st);
    e |= finish_norm(sum, r2, p[10], a + 2 * K, h, b, q1, r1, B, K, nullptr, 0, st, T, ms);
    e |= pi05_i8_gated(q1, r1, p[11], p[12], p[13], p[14], mid, R, K, N, v, st);
    e |= quant(mid, q2, r2, B, N, nullptr, 0, st, T);
    e |= sums(q2, r2, p[15], p[16], sum, R, N, K, st);
    if (next) return e | finish_norm(sum, r2, p[16], b + 2 * K, h, next, q1, r1, B, K, nextw, nextw ? ahead_kb[3] << 10 : 0, st, T, ms);
    finish_kernel<<<dim3(K / 256, B), 256, 0, (cudaStream_t)st>>>((int *)sum, (const float *)r2, (const float *)p[16], b + 2 * K, (float *)h, R, K, T, ms);
    return e | (int)cudaGetLastError();
}
int pi05_expert_layer2(void **p, const void *next, int first, int T, int S, void *st) { return pi05_expert_layer3(p, next, nullptr, first, T, S, st); }
int pi05_expert_layer(void **p, int T, int S, void *st) { return pi05_expert_layer2(p, nullptr, 1, T, S, st); }
int pi05_vision_attention(const void *qkv, void *out, int pictures, void *st) {
    const int bytes = 20480 * 4;
    static const cudaError_t set = cudaFuncSetAttribute(vision_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (set != cudaSuccess) return (int)set;
    vision_attention_kernel<<<dim3(16, pictures), 512, bytes, (cudaStream_t)st>>>((const half *)qkv, (half *)out);
    return (int)cudaGetLastError();
}
int pi05_layer_norm_quant(const void *h, const void *w, const void *b, void *q, void *rx, int S, int K, float eps, void *st) {
    if (K % 32 || K > 1280) return -1;
    layer_norm_quant_kernel<<<S, 160, 0, (cudaStream_t)st>>>((const float *)h, (const float *)w, (const float *)b, (uint8_t *)q, (float *)rx, K, eps);
    return (int)cudaGetLastError();
}
// Out = X W + bias, fp16 (the queries, keys and values of the vision model in one product)
int pi05_i8_linear(const void *X, const void *rx, const void *W, const void *s, const void *bias, void *out, int S, int K, int N, int v, void *st) { return launch<7>(X, rx, W, s, nullptr, nullptr, bias, out, S, K, N, v, st); }
// One whole vision layer on h (pictures x 256, 1152) fp32, in place. p: h, norm 1 (w, b), QKV + scales + bias, O + scales + bias, norm 2 (w, b), A + scales + bias, B + scales + bias, then work space: q1, r1, qkv, att, q2, r2, mid
int pi05_vision_layer(void **p, int pictures, int N, float eps, int v, void *st) {
    const int S = pictures * 256, K = 1152; void *h = p[0], *q1 = p[17], *r1 = p[18], *qkv = p[19], *att = p[20], *q2 = p[21], *r2 = p[22], *mid = p[23];
    int e = pi05_layer_norm_quant(h, p[1], p[2], q1, r1, S, K, eps, st);
    e |= pi05_i8_linear(q1, r1, p[3], p[4], p[5], qkv, S, K, 3 * K, v, st);
    e |= pi05_vision_attention(qkv, att, pictures, st);
    e |= pi05_i8_quant(att, q1, r1, S, K, st);
    e |= launch<5>(q1, r1, p[6], p[7], nullptr, nullptr, p[8], h, S, K, K, v, st);
    e |= pi05_layer_norm_quant(h, p[9], p[10], q1, r1, S, K, eps, st);
    e |= launch<4>(q1, r1, p[11], p[12], nullptr, nullptr, p[13], mid, S, K, N, v, st);
    e |= pi05_i8_quant(mid, q2, r2, S, N, st);
    return e | launch<5>(q2, r2, p[14], p[15], nullptr, nullptr, p[16], h, S, N, K, v, st);
}
int pi05_rms_quant(const void *h, const void *w, void *q, void *rx, int S, int K, float eps, void *st) {
    if (K != 2048) return -1;
    rms_quant_kernel<<<S, 256, 0, (cudaStream_t)st>>>((const half *)h, (const float *)w, (uint8_t *)q, (float *)rx, K, eps);
    return (int)cudaGetLastError();
}
// qkv (S, 2560) fp16 -> attention (S, 2048) fp16, and the cache: pk, pv (S, 256). packed: room for (S + 31) / 32 x 32 KB
int pi05_prefix_attention(const void *qkv, void *packed, void *pk, void *pv, const void *cs, const void *sn, void *out, int S, void *st) {
    const int bytes = 24576 * 4;
    static const cudaError_t set = cudaFuncSetAttribute(prefix_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (set != cudaSuccess) return (int)set;
    fill_cache_kernel<<<S, 48, 0, (cudaStream_t)st>>>((const half *)qkv, (const float *)cs, (const float *)sn, (half *)pk, (half *)pv);
    pack_cache_kernel<<<(S + 31) / 32, 256, 0, (cudaStream_t)st>>>((const half *)pk, (const half *)pv, (half2 *)packed, S);
    prefix_attention_kernel<<<dim3(8, (S + 127) / 128), 256, bytes, (cudaStream_t)st>>>((const half *)qkv, (const half2 *)packed, (const float *)cs, (const float *)sn, (half *)out, S);
    return (int)cudaGetLastError();
}
// One whole backbone layer. p: h, out, pk, pv, cos, sin, norm 1, QKV + scales, O + scales, norm 2, G + s, U + s, D + s, then work space: q1, r1, qkv, packed, att, hm, mid, q2, r2
int pi05_backbone_layer(void **p, int S, void *st) {
    const int K = 2048, N = 16384; void *h = p[0], *q1 = p[18], *r1 = p[19], *qkv = p[20], *att = p[22], *hm = p[23], *mid = p[24], *q2 = p[25], *r2 = p[26];
    int e = pi05_rms_quant(h, p[6], q1, r1, S, K, 1e-6f, st);
    e |= launch<6>(q1, r1, p[7], p[8], nullptr, nullptr, nullptr, qkv, S, K, 2560, 23, st);
    e |= pi05_prefix_attention(qkv, p[21], p[2], p[3], p[4], p[5], att, S, st);
    e |= pi05_i8_quant(att, q1, r1, S, K, st);
    e |= launch<1>(q1, r1, p[9], p[10], nullptr, nullptr, h, hm, S, K, K, 23, st);
    e |= pi05_rms_quant(hm, p[11], q1, r1, S, K, 1e-6f, st);
    e |= pi05_i8_gated(q1, r1, p[12], p[13], p[14], p[15], mid, S, K, N, 23, st);
    e |= pi05_i8_quant(mid, q2, r2, S, N, st);
    return e | launch<1>(q2, r2, p[16], p[17], nullptr, nullptr, hm, p[1], S, N, K, 33, st);
}
}
