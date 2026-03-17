// gemm_cutlass.cu — CUTLASS GEMM with adjustable tile sizes
//
// Benchmarks CUTLASS tile configurations against cuBLAS on A6000 (SM86):
//   A. cuBLAS SGEMM (pedantic FP32) — true IEEE FP32 reference
//   ── SIMT FP32 (CUDA cores) ──
//   B. SIMT  64×64×8             — 4 warps, 128 thr,   8 KB smem
//   C. SIMT 128×64×8             — 4 warps, 128 thr,  12 KB smem
//   D. SIMT 128×128×8            — 8 warps, 256 thr,  16 KB smem
//   E. SIMT 256×128×8            — 8 warps, 256 thr,  24 KB smem
//   ── TF32 Tensor Core ──
//   F. TF32  64×64×32            — 4 warps, 128 thr,  48 KB smem
//   G. TF32 128×64×32            — 4 warps, 128 thr,  72 KB smem
//   H. TF32 128×128×32           — 4 warps, 128 thr,  96 KB smem
//   I. TF32 256×128×32           — 8 warps, 256 thr,  96 KB smem
//   ── FP16 Tensor Core ──
//   J. cuBLAS cublasHgemm        — FP16 accum baseline
//   K. cuBLAS cublasGemmEx       — FP32 accum baseline
//   L. FP16 TC  64× 64×32       — 4 warps, 128 thr,  24 KB smem
//   M. FP16 TC 128×128×32       — 4 warps, 128 thr,  48 KB smem
//   N. FP16 TC 128×256×32       — 8 warps, 256 thr,  72 KB smem
//   O. FP16 TC 256×128×32       — 8 warps, 256 thr,  72 KB smem
//   P. FP16 TC 128×128×64       — 4 warps, 128 thr,  64 KB smem  (K=64)
//   Q. FP16 TC 256×128×64       — 8 warps, 256 thr,  96 KB smem  (K=64)
//
// Three operator classes demonstrate the same tile-size trade-offs:
//   SIMT  (OpClassSimt)     — FP32 CUDA cores, instruction = 1×1×1
//   TF32  (OpClassTensorOp) — Tensor Cores,   instruction = 16×8×8,  float in/out
//   FP16  (OpClassTensorOp) — Tensor Cores,   instruction = 16×8×16, half in/out
//
// Target peak (A6000, GA102, SM86, 84 SMs):
//   FP32 SIMT:  ~38.7 TFLOPS
//   TF32 TC:    ~77.4 TFLOPS  (2× FP32)
//   FP16 TC:    ~312  TFLOPS  (8× FP32, 4× TF32)
//   Memory BW:   768 GB/s
//
// To add a new tile size:
//   1. Add a type alias:  using Gemm_MxN = SimtGemm<M,N,K, WM,WN,WK>;
//                     or:  using TF32_MxN = TF32Gemm<M,N,K, WM,WN,WK, Stages>;
//                     or:  using FP16_MxN = FP16Gemm<M,N,K, WM,WN,WK, Stages>;
//   2. Add a scoped benchmark block following the existing pattern
//
// Constraints:
//   - WarpShape must evenly divide ThreadblockShape in M and N
//   - WarpShape_K must equal ThreadblockShape_K
//   - Threads/block = warps × 32, must be ≤ 1024
//   - SMEM = (TB_M×TB_K + TB_K×TB_N) × elem_size × Stages ≤ 100 KB (SM86)
//
// SMEM formula: total bytes for all pipeline stages.  Each stage buffers
//   one A tile (TB_M × TB_K) + one B tile (TB_K × TB_N).
//   Example: SIMT 128×128×8, 2 stages:
//     (128×8 + 8×128) × 4 bytes × 2 = 16,384 bytes = 16 KB
//
// Note on cuBLAS FP32 baseline:
//   cublasSgemm on Ampere silently uses TF32 Tensor Cores by default.
//   We use cublasGemmEx with CUBLAS_COMPUTE_32F_PEDANTIC to force true
//   IEEE FP32 arithmetic, making SIMT correctness comparison meaningful.
//
// Prerequisites:
//   git clone https://github.com/NVIDIA/cutlass.git /workspace/cutlass
//
// Compile:
//   nvcc -o /output/gemm_cutlass \
//        /workspace/kernels/gemm/gemm_cutlass.cu \
//        -I/workspace/cutlass/include -lcublas -O2 \
//        --expt-relaxed-constexpr -arch=sm_86
//
//   For Ada (RTX 40xx):  -arch=sm_89
//   For Ampere (A6000):  -arch=sm_86
//
// Run:     /output/gemm_cutlass
// Profile: nsys profile -o /output/gemm_cutlass /output/gemm_cutlass
//          ncu --set basic -o /output/gemm_cutlass_ncu /output/gemm_cutlass

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cutlass/cutlass.h>
#include <cutlass/half.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>

// ── Error checking ────────────────────────────────────────────────────────────

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d — %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t _s = (call);                                             \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                      \
            fprintf(stderr, "cuBLAS error %s:%d — status %d\n",                \
                    __FILE__, __LINE__, (int)_s);                               \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CUTLASS_CHECK(call)                                                     \
    do {                                                                        \
        cutlass::Status _s = (call);                                            \
        if (_s != cutlass::Status::kSuccess) {                                  \
            fprintf(stderr, "CUTLASS error %s:%d — %s\n",                      \
                    __FILE__, __LINE__, cutlassGetStatusString(_s));            \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// ── CUTLASS type alias templates ────────────────────────────────────────────

// SIMT FP32 — CUDA cores, scalar instruction (1×1×1)
template <int TB_M, int TB_N, int TB_K,
          int W_M,  int W_N,  int W_K,
          int Stages = 2>
using SimtGemm = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,                                   // A
    float, cutlass::layout::RowMajor,                                   // B
    float, cutlass::layout::RowMajor,                                   // C/D
    float,                                                               // accumulator
    cutlass::arch::OpClassSimt,                                         // CUDA cores
    cutlass::arch::Sm80,                                                // arch (works on SM86)
    cutlass::gemm::GemmShape<TB_M, TB_N, TB_K>,                        // threadblock
    cutlass::gemm::GemmShape<W_M,  W_N,  W_K>,                         // warp
    cutlass::gemm::GemmShape<1, 1, 1>,                                  // instruction
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    Stages
>;

// TF32 Tensor Core — mma.sync instruction (16×8×8)
// Float inputs/outputs; hardware truncates mantissa 23→10 bits for ~2× throughput.
// Epilogue uses 128-bit vectorized stores (4 floats per access).
// Requires ldc % 4 == 0 for aligned vector stores.
template <int TB_M, int TB_N, int TB_K,
          int W_M,  int W_N,  int W_K,
          int Stages = 3>
using TF32Gemm = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor,                                   // A
    float, cutlass::layout::RowMajor,                                   // B
    float, cutlass::layout::RowMajor,                                   // C/D
    float,                                                               // accumulator
    cutlass::arch::OpClassTensorOp,                                     // Tensor Cores
    cutlass::arch::Sm80,                                                // arch (works on SM86)
    cutlass::gemm::GemmShape<TB_M, TB_N, TB_K>,                        // threadblock
    cutlass::gemm::GemmShape<W_M,  W_N,  W_K>,                         // warp
    cutlass::gemm::GemmShape<16, 8, 8>,                                 // TF32 mma.sync
    cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    Stages
>;

// FP16 Tensor Core — mma.sync instruction (16×8×16)
// Half inputs, FP32 accumulation, half output.  4× throughput over TF32.
// Epilogue uses 128-bit vectorized stores (8 halfs per access).
// Requires ldc % 8 == 0 for aligned vector stores.
template <int TB_M, int TB_N, int TB_K,
          int W_M,  int W_N,  int W_K,
          int Stages = 3>
using FP16Gemm = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor,                         // A
    cutlass::half_t, cutlass::layout::RowMajor,                         // B
    cutlass::half_t, cutlass::layout::RowMajor,                         // C/D
    float,                                                               // accumulator (FP32)
    cutlass::arch::OpClassTensorOp,                                     // Tensor Cores
    cutlass::arch::Sm80,                                                // arch (works on SM86)
    cutlass::gemm::GemmShape<TB_M, TB_N, TB_K>,                        // threadblock
    cutlass::gemm::GemmShape<W_M,  W_N,  W_K>,                         // warp
    cutlass::gemm::GemmShape<16, 8, 16>,                                // FP16 mma.sync
    cutlass::epilogue::thread::LinearCombination<
        cutlass::half_t, 8, float, float>,                              // 128-bit vec store
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    Stages
>;

// ── SIMT FP32 tile configurations ───────────────────────────────────────────
//
//  SMEM = (TB_M×TB_K + TB_K×TB_N) × 4 bytes × Stages
//
//  Config         ThreadblockShape   WarpShape      Warps   Threads   SMEM (2 stg)
//  ──────────────────────────────────────────────────────────────────────────────────
//  64×64×8        64 × 64 × 8       32 × 32 × 8      4      128       8 KB
//  128×64×8      128 × 64 × 8       64 × 32 × 8      4      128      12 KB
//  128×128×8     128 × 128 × 8      64 × 32 × 8      8      256      16 KB
//  256×128×8     256 × 128 × 8      64 × 64 × 8      8      256      24 KB

//                                    TB_M  TB_N  TB_K  W_M  W_N  W_K
using Simt_64x64   = SimtGemm<        64,   64,    8,  32,  32,   8>;
using Simt_128x64  = SimtGemm<       128,   64,    8,  64,  32,   8>;
using Simt_128x128 = SimtGemm<       128,  128,    8,  64,  32,   8>;
using Simt_256x128 = SimtGemm<       256,  128,    8,  64,  64,   8>;

// ── TF32 Tensor Core tile configurations ────────────────────────────────────
//
//  SMEM = (TB_M×TB_K + TB_K×TB_N) × 4 bytes × Stages
//
//  Config         ThreadblockShape   WarpShape      Warps   Threads   SMEM
//  ──────────────────────────────────────────────────────────────────────────────────
//  64×64×32       64 × 64 × 32      32 × 32 × 32     4      128     48 KB (3 stg)
//  128×64×32     128 × 64 × 32      64 × 32 × 32     4      128     72 KB (3 stg)
//  128×128×32    128 × 128 × 32     64 × 64 × 32     4      128     96 KB (3 stg)
//  256×128×32    256 × 128 × 32     64 × 64 × 32     8      256     96 KB (2 stg)

//                                    TB_M  TB_N  TB_K  W_M  W_N  W_K  Stages
using TF32_64x64   = TF32Gemm<        64,   64,   32,  32,  32,  32,  3>;
using TF32_128x64  = TF32Gemm<       128,   64,   32,  64,  32,  32,  3>;
using TF32_128x128 = TF32Gemm<       128,  128,   32,  64,  64,  32,  3>;
using TF32_256x128 = TF32Gemm<       256,  128,   32,  64,  64,  32,  2>;

// ── FP16 Tensor Core tile configurations ────────────────────────────────────
//
//  SMEM = (TB_M×TB_K + TB_K×TB_N) × 2 bytes × Stages
//  Half-precision elements → 2 bytes each → half the SMEM of TF32 at same tile.
//
//  Config         ThreadblockShape   WarpShape      Warps   Threads   SMEM
//  ──────────────────────────────────────────────────────────────────────────────────
//  K=32 variants (3 stages):
//  64×64×32       64 × 64 × 32      32 × 32 × 32     4      128     24 KB
//  128×128×32    128 × 128 × 32     64 × 64 × 32     4      128     48 KB
//  128×256×32    128 × 256 × 32     64 × 64 × 32     8      256     72 KB
//  256×128×32    256 × 128 × 32     64 × 64 × 32     8      256     72 KB
//
//  K=64 variants (2 stages) — more operand reuse per K-slice, worth testing:
//  128×128×64    128 × 128 × 64     64 × 64 × 64     4      128     64 KB
//  256×128×64    256 × 128 × 64     64 × 64 × 64     8      256     96 KB

//                                     TB_M  TB_N  TB_K  W_M  W_N  W_K  Stages
using FP16_64x64   = FP16Gemm<          64,   64,   32,  32,  32,  32,  3>;
using FP16_128x128 = FP16Gemm<         128,  128,   32,  64,  64,  32,  3>;
using FP16_128x256 = FP16Gemm<         128,  256,   32,  64,  64,  32,  3>;
using FP16_256x128 = FP16Gemm<         256,  128,   32,  64,  64,  32,  3>;
using FP16_128x128_K64 = FP16Gemm<    128,  128,   64,  64,  64,  64,  2>;
using FP16_256x128_K64 = FP16Gemm<    256,  128,   64,  64,  64,  64,  2>;

// ── Generic CUTLASS launchers ─────────────────────────────────────────────────

// FP32 launcher (SIMT + TF32 — both use float*)
// Validates problem compatibility before launch via can_implement().
template <typename GemmOp>
static cutlass::Status run_cutlass(const float* A, const float* B, float* C,
                                    int M, int N, int K) {
    typename GemmOp::Arguments args(
        {M, N, K},
        {A, K},        // A: ptr, leading dim (row-major → K)
        {B, N},        // B: ptr, leading dim (row-major → N)
        {C, N},        // C source (for beta*C)
        {C, N},        // D output
        {1.0f, 0.0f}   // alpha, beta
    );
    GemmOp op;
    cutlass::Status status = op.can_implement(args);
    if (status != cutlass::Status::kSuccess) return status;
    return op(args);
}

// FP16 launcher (uses __half*, casts to cutlass::half_t internally)
// Safety: static_assert guarantees binary-compatible layout.
static_assert(sizeof(__half) == sizeof(cutlass::half_t),
              "__half and cutlass::half_t must have the same size");

template <typename GemmOp>
static cutlass::Status run_cutlass_fp16(const __half* A, const __half* B, __half* C,
                                         int M, int N, int K) {
    using E = cutlass::half_t;
    typename GemmOp::Arguments args(
        {M, N, K},
        {reinterpret_cast<const E*>(A), K},
        {reinterpret_cast<const E*>(B), N},
        {reinterpret_cast<E*>(C), N},
        {reinterpret_cast<E*>(C), N},
        {1.0f, 0.0f}
    );
    GemmOp op;
    cutlass::Status status = op.can_implement(args);
    if (status != cutlass::Status::kSuccess) return status;
    return op(args);
}

// ── Helpers ───────────────────────────────────────────────────────────────────

static void fill_random(float *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        p[i] = (float)rand() / RAND_MAX - 0.5f;
}

static void fill_random_fp16(__half *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        p[i] = __float2half((float)rand() / RAND_MAX - 0.5f);
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float maxd = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > maxd) maxd = d;
    }
    return maxd;
}

static float max_abs_diff_fp16(const __half *a, const __half *b, size_t n) {
    float maxd = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(__half2float(a[i]) - __half2float(b[i]));
        if (d > maxd) maxd = d;
    }
    return maxd;
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main(void) {
    const int M = 4096;
    const int N = 4096;
    const int K = 4096;
    const int WARMUP = 10;
    const int ITERS  = 50;

    const double FLOPS = 2.0 * M * N * K;

    printf("=== CUTLASS Tile Size Benchmark  M=%d  N=%d  K=%d ===\n\n", M, N, K);
    printf("Target: A6000 (SM86)  FP32 ~38.7 T  TF32 ~77.4 T  FP16 ~312 T\n\n");
    printf("Configs compared:\n");
    printf("  A. cuBLAS SGEMM (pedantic)   — true IEEE FP32 reference\n");
    printf("  ── SIMT FP32 (CUDA cores) ──\n");
    printf("  B. SIMT  64x64x8            — 4 warps, 128 thr,   8 KB smem\n");
    printf("  C. SIMT 128x64x8            — 4 warps, 128 thr,  12 KB smem\n");
    printf("  D. SIMT 128x128x8           — 8 warps, 256 thr,  16 KB smem\n");
    printf("  E. SIMT 256x128x8           — 8 warps, 256 thr,  24 KB smem\n");
    printf("  ── TF32 Tensor Core ──\n");
    printf("  F. TF32  64x64x32           — 4 warps, 128 thr,  48 KB smem\n");
    printf("  G. TF32 128x64x32           — 4 warps, 128 thr,  72 KB smem\n");
    printf("  H. TF32 128x128x32          — 4 warps, 128 thr,  96 KB smem\n");
    printf("  I. TF32 256x128x32          — 8 warps, 256 thr,  96 KB smem\n");
    printf("  ── FP16 Tensor Core ──\n");
    printf("  J. cuBLAS cublasHgemm       — FP16 accum baseline\n");
    printf("  K. cuBLAS cublasGemmEx      — FP32 accum baseline\n");
    printf("  L. FP16 TC  64x64x32        — 4 warps, 128 thr,  24 KB smem\n");
    printf("  M. FP16 TC 128x128x32       — 4 warps, 128 thr,  48 KB smem\n");
    printf("  N. FP16 TC 128x256x32       — 8 warps, 256 thr,  72 KB smem\n");
    printf("  O. FP16 TC 256x128x32       — 8 warps, 256 thr,  72 KB smem\n");
    printf("  P. FP16 TC 128x128x64       — 4 warps, 128 thr,  64 KB smem (K=64)\n");
    printf("  Q. FP16 TC 256x128x64       — 8 warps, 256 thr,  96 KB smem (K=64)\n\n");

    // ── FP32 host allocation & fill ──────────────────────────────────────────
    size_t bytesA = (size_t)M * K * sizeof(float);
    size_t bytesB = (size_t)K * N * sizeof(float);
    size_t bytesC = (size_t)M * N * sizeof(float);

    float *hA    = (float *)malloc(bytesA);
    float *hB    = (float *)malloc(bytesB);
    float *hRef  = (float *)malloc(bytesC);
    float *hTest = (float *)malloc(bytesC);
    srand(42);
    fill_random(hA, (size_t)M * K);
    fill_random(hB, (size_t)K * N);

    // ── FP32 device allocation ───────────────────────────────────────────────
    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytesA));
    CUDA_CHECK(cudaMalloc(&dB, bytesB));
    CUDA_CHECK(cudaMalloc(&dC, bytesC));

    CUDA_CHECK(cudaMemcpy(dA, hA, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, bytesB, cudaMemcpyHostToDevice));

    // ── CUDA timing events ────────────────────────────────────────────────────
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));

#define TIME_ITERS(record_start, body, record_end, out_ms)              \
    do {                                                                \
        /* warmup */                                                    \
        for (int _w = 0; _w < WARMUP; _w++) { body; }                  \
        CUDA_CHECK(cudaDeviceSynchronize());                            \
        CUDA_CHECK(cudaEventRecord(record_start));                      \
        for (int _i = 0; _i < ITERS; _i++) { body; }                   \
        CUDA_CHECK(cudaEventRecord(record_end));                        \
        CUDA_CHECK(cudaEventSynchronize(record_end));                   \
        float _ms; CUDA_CHECK(cudaEventElapsedTime(&_ms, t0, t1));     \
        (out_ms) = _ms / ITERS;                                        \
    } while (0)

    float cublas_ms = 0.0f;

    // ── A. cuBLAS SGEMM — pedantic FP32 (true IEEE reference) ─────────────────
    //    cublasSgemm on Ampere silently uses TF32 Tensor Cores by default.
    //    We use cublasGemmEx + CUBLAS_COMPUTE_32F_PEDANTIC to force true FP32,
    //    making the SIMT correctness comparison bit-exact.
    {
        cublasHandle_t h;
        CUBLAS_CHECK(cublasCreate(&h));
        float alpha = 1.0f, beta = 0.0f;

        // Row-major trick: C^T = B^T * A^T — swap A<->B and M<->N
        CUDA_CHECK(cudaMemset(dC, 0, bytesC));
        float ms;
        TIME_ITERS(t0,
            CUBLAS_CHECK(cublasGemmEx(h,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,
                &alpha,
                dB, CUDA_R_32F, N,
                dA, CUDA_R_32F, K,
                &beta,
                dC, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F_PEDANTIC,
                CUBLAS_GEMM_DEFAULT)),
            t1, ms);

        cublas_ms = ms;

        // Store reference result for correctness checks
        CUDA_CHECK(cudaMemcpy(hRef, dC, bytesC, cudaMemcpyDeviceToHost));

        printf("A. cuBLAS SGEMM (pedantic FP32 — true IEEE baseline)\n");
        printf("   latency : %.3f ms\n", ms);
        printf("   TFLOPS  : %.2f\n\n", FLOPS / (ms * 1e-3) / 1e12);
        cublasDestroy(h);
    }

    // ══════════════════════════════════════════════════════════════════════════
    //  SIMT FP32 — CUDA cores (instruction = 1×1×1)
    //  Should produce bit-exact results vs pedantic cuBLAS (both true FP32).
    // ══════════════════════════════════════════════════════════════════════════

    // ── B. SIMT 64×64×8  (4 warps, 128 threads, 8 KB smem) ───────────────────
    {
        CUDA_CHECK(cudaMemset(dC, 0, bytesC));
        CUTLASS_CHECK(run_cutlass<Simt_64x64>(dA, dB, dC, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest, dC, bytesC, cudaMemcpyDeviceToHost));
        float err = max_abs_diff(hRef, hTest, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass<Simt_64x64>(dA, dB, dC, M, N, K),
            t1, ms);

        printf("B. SIMT 64x64x8   (TB=64x64, Warp=32x32, 4 warps, 8 KB)\n");
        printf("   latency : %.3f ms    (%.1fx vs cuBLAS)\n", ms, ms / cublas_ms);
        printf("   TFLOPS  : %.2f\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── C. SIMT 128×64×8  (4 warps, 128 threads, 12 KB smem) ─────────────────
    {
        CUDA_CHECK(cudaMemset(dC, 0, bytesC));
        CUTLASS_CHECK(run_cutlass<Simt_128x64>(dA, dB, dC, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest, dC, bytesC, cudaMemcpyDeviceToHost));
        float err = max_abs_diff(hRef, hTest, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass<Simt_128x64>(dA, dB, dC, M, N, K),
            t1, ms);

        printf("C. SIMT 128x64x8  (TB=128x64, Warp=64x32, 4 warps, 12 KB)\n");
        printf("   latency : %.3f ms    (%.1fx vs cuBLAS)\n", ms, ms / cublas_ms);
        printf("   TFLOPS  : %.2f\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── D. SIMT 128×128×8  (8 warps, 256 threads, 16 KB smem) ────────────────
    {
        CUDA_CHECK(cudaMemset(dC, 0, bytesC));
        CUTLASS_CHECK(run_cutlass<Simt_128x128>(dA, dB, dC, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest, dC, bytesC, cudaMemcpyDeviceToHost));
        float err = max_abs_diff(hRef, hTest, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass<Simt_128x128>(dA, dB, dC, M, N, K),
            t1, ms);

        printf("D. SIMT 128x128x8 (TB=128x128, Warp=64x32, 8 warps, 16 KB)\n");
        printf("   latency : %.3f ms    (%.1fx vs cuBLAS)\n", ms, ms / cublas_ms);
        printf("   TFLOPS  : %.2f\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── E. SIMT 256×128×8  (8 warps, 256 threads, 24 KB smem) ────────────────
    {
        CUDA_CHECK(cudaMemset(dC, 0, bytesC));
        CUTLASS_CHECK(run_cutlass<Simt_256x128>(dA, dB, dC, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest, dC, bytesC, cudaMemcpyDeviceToHost));
        float err = max_abs_diff(hRef, hTest, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass<Simt_256x128>(dA, dB, dC, M, N, K),
            t1, ms);

        printf("E. SIMT 256x128x8 (TB=256x128, Warp=64x64, 8 warps, 24 KB)\n");
        printf("   latency : %.3f ms    (%.1fx vs cuBLAS)\n", ms, ms / cublas_ms);
        printf("   TFLOPS  : %.2f\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ══════════════════════════════════════════════════════════════════════════
    //  TF32 Tensor Core — mma.sync (instruction = 16×8×8)
    //  Same float* inputs; hardware truncates mantissa 23→10 bits.
    //  Expect higher max|err| vs pedantic FP32 — this is normal.
    // ══════════════════════════════════════════════════════════════════════════

    // ── F. TF32 64×64×32  (4 warps, 128 threads, 48 KB smem, 3 stages) ───────
    {
        CUDA_CHECK(cudaMemset(dC, 0, bytesC));
        CUTLASS_CHECK(run_cutlass<TF32_64x64>(dA, dB, dC, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest, dC, bytesC, cudaMemcpyDeviceToHost));
        float err = max_abs_diff(hRef, hTest, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass<TF32_64x64>(dA, dB, dC, M, N, K),
            t1, ms);

        printf("F. TF32 64x64x32  (TB=64x64, Warp=32x32, 4 warps, 48 KB, 3 stg)\n");
        printf("   latency : %.3f ms    (%.1fx vs cuBLAS)\n", ms, ms / cublas_ms);
        printf("   TFLOPS  : %.2f  (TF32 peak ~77.4 T)\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f  (TF32 mantissa truncation — expected)\n\n", err);
    }

    // ── G. TF32 128×64×32  (4 warps, 128 threads, 72 KB smem, 3 stages) ──────
    //    Better occupancy than 128×128 (72 KB vs 96 KB); may outperform it.
    {
        CUDA_CHECK(cudaMemset(dC, 0, bytesC));
        CUTLASS_CHECK(run_cutlass<TF32_128x64>(dA, dB, dC, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest, dC, bytesC, cudaMemcpyDeviceToHost));
        float err = max_abs_diff(hRef, hTest, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass<TF32_128x64>(dA, dB, dC, M, N, K),
            t1, ms);

        printf("G. TF32 128x64x32 (TB=128x64, Warp=64x32, 4 warps, 72 KB, 3 stg)\n");
        printf("   latency : %.3f ms    (%.1fx vs cuBLAS)\n", ms, ms / cublas_ms);
        printf("   TFLOPS  : %.2f  (TF32 peak ~77.4 T)\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── H. TF32 128×128×32  (4 warps, 128 threads, 96 KB smem, 3 stages) ────
    //    96 KB is near SM86's 100 KB limit — forces 1 block/SM occupancy.
    //    Keep as data point; may not be fastest due to low occupancy.
    {
        CUDA_CHECK(cudaMemset(dC, 0, bytesC));
        CUTLASS_CHECK(run_cutlass<TF32_128x128>(dA, dB, dC, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest, dC, bytesC, cudaMemcpyDeviceToHost));
        float err = max_abs_diff(hRef, hTest, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass<TF32_128x128>(dA, dB, dC, M, N, K),
            t1, ms);

        printf("H. TF32 128x128x32 (TB=128x128, Warp=64x64, 4 warps, 96 KB, 3 stg)\n");
        printf("   latency : %.3f ms    (%.1fx vs cuBLAS)\n", ms, ms / cublas_ms);
        printf("   TFLOPS  : %.2f  (TF32 peak ~77.4 T)\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── I. TF32 256×128×32  (8 warps, 256 threads, 96 KB smem, 2 stages) ────
    //    3 stages would need 144 KB — exceeds SM86's 100 KB/block limit.
    //    Falls back to 2 stages; less pipelining but more data reuse per tile.
    {
        CUDA_CHECK(cudaMemset(dC, 0, bytesC));
        CUTLASS_CHECK(run_cutlass<TF32_256x128>(dA, dB, dC, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest, dC, bytesC, cudaMemcpyDeviceToHost));
        float err = max_abs_diff(hRef, hTest, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass<TF32_256x128>(dA, dB, dC, M, N, K),
            t1, ms);

        printf("I. TF32 256x128x32 (TB=256x128, Warp=64x64, 8 warps, 96 KB, 2 stg)\n");
        printf("   latency : %.3f ms    (%.1fx vs cuBLAS)\n", ms, ms / cublas_ms);
        printf("   TFLOPS  : %.2f  (TF32 peak ~77.4 T)\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ══════════════════════════════════════════════════════════════════════════
    //  FP16 Tensor Core — mma.sync (instruction = 16×8×16)
    //  Half inputs, FP32 accumulation, half outputs.
    //  4× throughput over TF32, 8× over FP32 SIMT.
    //  A6000 peak: ~312 TFLOPS FP16 dense Tensor Core.
    // ══════════════════════════════════════════════════════════════════════════

    // ── FP16 allocation ──────────────────────────────────────────────────────
    size_t bytesA16 = (size_t)M * K * sizeof(__half);
    size_t bytesB16 = (size_t)K * N * sizeof(__half);
    size_t bytesC16 = (size_t)M * N * sizeof(__half);

    __half *hA16    = (__half *)malloc(bytesA16);
    __half *hB16    = (__half *)malloc(bytesB16);
    __half *hRef16  = (__half *)malloc(bytesC16);
    __half *hTest16 = (__half *)malloc(bytesC16);
    srand(42);
    fill_random_fp16(hA16, (size_t)M * K);
    fill_random_fp16(hB16, (size_t)K * N);

    __half *dA16, *dB16, *dC16;
    CUDA_CHECK(cudaMalloc(&dA16, bytesA16));
    CUDA_CHECK(cudaMalloc(&dB16, bytesB16));
    CUDA_CHECK(cudaMalloc(&dC16, bytesC16));

    CUDA_CHECK(cudaMemcpy(dA16, hA16, bytesA16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB16, hB16, bytesB16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dC16, 0, bytesC16));

    float cublas_fp16_ms = 0.0f;

    // ── J. cuBLAS cublasHgemm — dense FP16, FP16 accumulation ────────────────
    {
        cublasHandle_t h;
        CUBLAS_CHECK(cublasCreate(&h));
        __half alpha = __float2half(1.0f);
        __half beta  = __float2half(0.0f);

        float ms;
        TIME_ITERS(t0,
            CUBLAS_CHECK(cublasHgemm(h,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,
                &alpha, dB16, N, dA16, K,
                &beta,  dC16, N)),
            t1, ms);

        printf("J. cublasHgemm (FP16 accum — peak path)\n");
        printf("   latency : %.3f ms\n", ms);
        printf("   TFLOPS  : %.2f  (FP16 TC peak: ~312 T)\n\n",
               FLOPS / (ms * 1e-3) / 1e12);
        cublasDestroy(h);
    }

    // ── K. cuBLAS cublasGemmEx — dense FP16, FP32 accumulation ───────────────
    {
        cublasHandle_t h;
        CUBLAS_CHECK(cublasCreate(&h));
        float alpha = 1.0f, beta = 0.0f;

        float ms;
        TIME_ITERS(t0,
            CUBLAS_CHECK(cublasGemmEx(h,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,
                &alpha,
                dB16, CUDA_R_16F, N,
                dA16, CUDA_R_16F, K,
                &beta,
                dC16, CUDA_R_16F, N,
                CUBLAS_COMPUTE_32F_FAST_16F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP)),
            t1, ms);

        cublas_fp16_ms = ms;

        // Store FP16 reference (FP32 accum is more accurate)
        CUDA_CHECK(cudaMemcpy(hRef16, dC16, bytesC16, cudaMemcpyDeviceToHost));

        printf("K. cublasGemmEx (FP32 accum — FP16 correctness reference)\n");
        printf("   latency : %.3f ms\n", ms);
        printf("   TFLOPS  : %.2f\n\n", FLOPS / (ms * 1e-3) / 1e12);
        cublasDestroy(h);
    }

    // ── L. FP16 TC 64×64×32  (4 warps, 128 threads, 24 KB smem, 3 stages) ──
    {
        CUDA_CHECK(cudaMemset(dC16, 0, bytesC16));
        CUTLASS_CHECK(run_cutlass_fp16<FP16_64x64>(dA16, dB16, dC16, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest16, dC16, bytesC16, cudaMemcpyDeviceToHost));
        float err = max_abs_diff_fp16(hRef16, hTest16, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass_fp16<FP16_64x64>(dA16, dB16, dC16, M, N, K),
            t1, ms);

        printf("L. FP16 TC  64x64x32  (TB=64x64, Warp=32x32, 4 warps, 24 KB, 3 stg)\n");
        printf("   latency : %.3f ms    (%.2fx vs cuBLAS FP16)\n", ms, ms / cublas_fp16_ms);
        printf("   TFLOPS  : %.2f  (FP16 TC peak: ~312 T)\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── M. FP16 TC 128×128×32  (4 warps, 128 threads, 48 KB smem, 3 stages) ─
    {
        CUDA_CHECK(cudaMemset(dC16, 0, bytesC16));
        CUTLASS_CHECK(run_cutlass_fp16<FP16_128x128>(dA16, dB16, dC16, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest16, dC16, bytesC16, cudaMemcpyDeviceToHost));
        float err = max_abs_diff_fp16(hRef16, hTest16, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass_fp16<FP16_128x128>(dA16, dB16, dC16, M, N, K),
            t1, ms);

        printf("M. FP16 TC 128x128x32 (TB=128x128, Warp=64x64, 4 warps, 48 KB, 3 stg)\n");
        printf("   latency : %.3f ms    (%.2fx vs cuBLAS FP16)\n", ms, ms / cublas_fp16_ms);
        printf("   TFLOPS  : %.2f  (FP16 TC peak: ~312 T)\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── N. FP16 TC 128×256×32  (8 warps, 256 threads, 72 KB smem, 3 stages) ─
    {
        CUDA_CHECK(cudaMemset(dC16, 0, bytesC16));
        CUTLASS_CHECK(run_cutlass_fp16<FP16_128x256>(dA16, dB16, dC16, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest16, dC16, bytesC16, cudaMemcpyDeviceToHost));
        float err = max_abs_diff_fp16(hRef16, hTest16, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass_fp16<FP16_128x256>(dA16, dB16, dC16, M, N, K),
            t1, ms);

        printf("N. FP16 TC 128x256x32 (TB=128x256, Warp=64x64, 8 warps, 72 KB, 3 stg)\n");
        printf("   latency : %.3f ms    (%.2fx vs cuBLAS FP16)\n", ms, ms / cublas_fp16_ms);
        printf("   TFLOPS  : %.2f  (FP16 TC peak: ~312 T)\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── O. FP16 TC 256×128×32  (8 warps, 256 threads, 72 KB smem, 3 stages) ─
    {
        CUDA_CHECK(cudaMemset(dC16, 0, bytesC16));
        CUTLASS_CHECK(run_cutlass_fp16<FP16_256x128>(dA16, dB16, dC16, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest16, dC16, bytesC16, cudaMemcpyDeviceToHost));
        float err = max_abs_diff_fp16(hRef16, hTest16, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass_fp16<FP16_256x128>(dA16, dB16, dC16, M, N, K),
            t1, ms);

        printf("O. FP16 TC 256x128x32 (TB=256x128, Warp=64x64, 8 warps, 72 KB, 3 stg)\n");
        printf("   latency : %.3f ms    (%.2fx vs cuBLAS FP16)\n", ms, ms / cublas_fp16_ms);
        printf("   TFLOPS  : %.2f  (FP16 TC peak: ~312 T)\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── P. FP16 TC 128×128×64  (4 warps, 128 threads, 64 KB smem, 2 stages) ─
    //    K=64 variant: more operand reuse per K-slice, fewer main-loop iters.
    //    Trades pipeline depth (2 stg) for larger K tile — often wins on SM86.
    {
        CUDA_CHECK(cudaMemset(dC16, 0, bytesC16));
        CUTLASS_CHECK(run_cutlass_fp16<FP16_128x128_K64>(dA16, dB16, dC16, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest16, dC16, bytesC16, cudaMemcpyDeviceToHost));
        float err = max_abs_diff_fp16(hRef16, hTest16, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass_fp16<FP16_128x128_K64>(dA16, dB16, dC16, M, N, K),
            t1, ms);

        printf("P. FP16 TC 128x128x64 (TB=128x128, Warp=64x64, 4 warps, 64 KB, 2 stg, K=64)\n");
        printf("   latency : %.3f ms    (%.2fx vs cuBLAS FP16)\n", ms, ms / cublas_fp16_ms);
        printf("   TFLOPS  : %.2f  (FP16 TC peak: ~312 T)\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── Q. FP16 TC 256×128×64  (8 warps, 256 threads, 96 KB smem, 2 stages) ─
    //    Largest FP16 K=64 config that fits in SM86's 100 KB limit.
    //    High data reuse + large output tile — strong candidate for peak TFLOPS.
    {
        CUDA_CHECK(cudaMemset(dC16, 0, bytesC16));
        CUTLASS_CHECK(run_cutlass_fp16<FP16_256x128_K64>(dA16, dB16, dC16, M, N, K));
        CUDA_CHECK(cudaMemcpy(hTest16, dC16, bytesC16, cudaMemcpyDeviceToHost));
        float err = max_abs_diff_fp16(hRef16, hTest16, (size_t)M * N);

        float ms;
        TIME_ITERS(t0,
            run_cutlass_fp16<FP16_256x128_K64>(dA16, dB16, dC16, M, N, K),
            t1, ms);

        printf("Q. FP16 TC 256x128x64 (TB=256x128, Warp=64x64, 8 warps, 96 KB, 2 stg, K=64)\n");
        printf("   latency : %.3f ms    (%.2fx vs cuBLAS FP16)\n", ms, ms / cublas_fp16_ms);
        printf("   TFLOPS  : %.2f  (FP16 TC peak: ~312 T)\n", FLOPS / (ms * 1e-3) / 1e12);
        printf("   max|err|: %.6f\n\n", err);
    }

    // ── Notes ─────────────────────────────────────────────────────────────────
    printf("=== Notes ===\n\n");
    printf("Throughput hierarchy (A6000 SM86):\n");
    printf("  FP32 SIMT < TF32 TC (2x) < FP16 TC (8x FP32, 4x TF32)\n\n");
    printf("FP32 baseline:\n");
    printf("  Uses CUBLAS_COMPUTE_32F_PEDANTIC — true IEEE FP32, no TF32 shortcuts.\n");
    printf("  cublasSgemm on Ampere silently uses TF32 by default; pedantic disables this.\n");
    printf("  SIMT CUTLASS results should be bit-exact vs this pedantic reference.\n\n");
    printf("SIMT vs TF32:\n");
    printf("  SIMT uses FP32 CUDA cores — bit-exact with pedantic cuBLAS SGEMM.\n");
    printf("  TF32 uses Tensor Cores with 10-bit mantissa (vs 23-bit FP32).\n");
    printf("  Higher max|err| for TF32 is expected, not a bug.\n\n");
    printf("FP16 Tensor Cores:\n");
    printf("  4x throughput over TF32 — mma.sync processes 16x8x16 vs 16x8x8.\n");
    printf("  Half-size elements → half the SMEM footprint → 3 stages everywhere.\n");
    printf("  K=64 variants trade pipeline depth (2 stg) for larger K tile,\n");
    printf("  yielding more operand reuse per main-loop iteration.\n");
    printf("  FP32 accumulation preserves accuracy; FP16 accum (cublasHgemm) is faster.\n\n");
    printf("Tile size trade-offs:\n");
    printf("  Smaller tiles (64x64) — more blocks, better occupancy, less reuse\n");
    printf("  Larger tiles (256x128) — fewer blocks, more reuse, higher register pressure\n");
    printf("  Sweet spot depends on problem size, SM count, and register/smem budget.\n\n");
    printf("Pipeline stages:\n");
    printf("  More stages overlap global loads with compute (cp.async on SM80+).\n");
    printf("  3 stages is optimal when SMEM fits; 2 stages when SMEM is tight.\n");
    printf("  TF32 256x128x32 uses 2 stg: 3 needs 144 KB (SM86 limit: 100 KB).\n");
    printf("  FP16 256x128x32 fits 3 stg: only 72 KB (half the TF32 footprint).\n");
    printf("  FP16 K=64 variants use 2 stg: larger K tile compensates for less pipelining.\n\n");
    printf("SMEM formula:\n");
    printf("  (TB_M*TB_K + TB_K*TB_N) * elem_bytes * Stages <= 100 KB (SM86)\n");
    printf("  Example: FP16 256x128x64, 2 stg = (256*64 + 64*128) * 2 * 2 = 96 KB\n\n");
    printf("To add a tile size: define SimtGemm<>/TF32Gemm<>/FP16Gemm<> alias.\n");
    printf("  Constraints: WarpShape divides ThreadblockShape; threads <= 1024;\n");
    printf("  can_implement() is checked automatically before launch.\n");

    // ── Cleanup ───────────────────────────────────────────────────────────────
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dA16));
    CUDA_CHECK(cudaFree(dB16));
    CUDA_CHECK(cudaFree(dC16));
    free(hA);
    free(hB);
    free(hRef);
    free(hTest);
    free(hA16);
    free(hB16);
    free(hRef16);
    free(hTest16);

    return 0;
}
