# GEMM Profiling — RTX 4060 Laptop (Ada Lovelace, SM89)

---

## FP16 2:4 Sparse GEMM (`gemm_sparse_fp16.cu`)

### What it does

Benchmarks three FP16 GEMM paths (M=N=K=4096):

| Path | Library | Accumulate | Notes |
|------|---------|-----------|-------|
| A | `cublasHgemm` | FP16 | Dense, fastest pure-FP16 |
| B | `cublasGemmEx` | FP32 | Dense, numerically stable |
| C | `cusparseLtMatmul` | FP32 | 2:4 Sparse Tensor Cores (~2x peak) |

**2:4 sparsity rule** — in every 4 consecutive values along the K dimension of A, exactly 2 must be zero.
cuSPARSELt's `cusparseLtSpMMAPrune` (STRIP mode) enforces this by zeroing the 2 smallest-magnitude values per group of 4, then compresses A into a packed format that halves its memory footprint and enables the dedicated Sparse Tensor Core path.

### Compile

```bash
docker compose run --rm gpu-lab bash -c \
  "nvcc -o /output/gemm_sparse_fp16 \
        /workspace/kernels/gemm/gemm_sparse_fp16.cu \
        -lcublas -lcusparseLt -O2 -arch=sm_80 \
   && /output/gemm_sparse_fp16"
```

For Ada (RTX 40xx) or Ampere (A6000):
```bash
# Ada Lovelace
-arch=sm_89
# Ampere A6000
-arch=sm_86
```

### Profile

```bash
# Nsight Systems (timeline)
docker compose run --rm gpu-lab \
  nsys profile -o /output/gemm_sparse_fp16 /output/gemm_sparse_fp16

# Nsight Compute (per-kernel counters)
docker compose run --rm gpu-lab \
  ncu --set basic -o /output/gemm_sparse_fp16_ncu /output/gemm_sparse_fp16
```

### Expected results (A6000 Ampere, SM86)

```
A. cublasHgemm (FP16 accum)           ~1.2 ms   ~112 TFLOPS
B. cublasGemmEx (FP32 accum)          ~1.2 ms   ~112 TFLOPS
C. cuSPARSELt 2:4 sparse (FP32 accum) ~0.6 ms   ~220 TFLOPS  (~2x)
```

### Why 2:4 sparsity hits ~2x

NVIDIA Sparse Tensor Cores decode the 2-bit metadata to skip the zero multiplications entirely, issuing two FMAs per 4-element group instead of four — so the throughput doubles without changing the clock rate or SM count.  Compression also cuts the A memory traffic by ~50%, which helps for smaller K values.

### Limitations

- A can be sparse; B must be dense
- Requires Ampere or newer (SM80+) — no effect on older GPUs
- Pruning introduces a small accuracy loss (expect ~0.1–0.5% relative error vs dense)
- cuSPARSELt is a separate library (`-lcusparseLt`); verify it is present with `ldconfig -p | grep cusparseLt`

---

## CUTLASS Tile-Size Benchmark (`gemm_cutlass.cu`)

### What it does

Benchmarks 17 CUTLASS GEMM configurations (A–Q) against cuBLAS at M=N=K=4096, across three operator classes on A6000 (SM86):

| Class | Instruction | Configs | Peak (A6000) |
|-------|------------|---------|--------------|
| SIMT FP32 | 1×1×1 (CUDA cores) | B–E | ~38.7 TFLOPS |
| TF32 Tensor Core | 16×8×8 (mma.sync) | F–I | ~77.4 TFLOPS |
| FP16 Tensor Core | 16×8×16 (mma.sync) | J–Q | ~312 TFLOPS |

Each config uses a different ThreadblockShape (the output tile per block) and WarpShape (the output tile per warp), letting you see how tile dimensions affect throughput, occupancy, and correctness.

### Key design choices

- **Pedantic FP32 baseline** — `CUBLAS_COMPUTE_32F_PEDANTIC` forces true IEEE FP32 (Ampere's `cublasSgemm` silently uses TF32 by default)
- **`can_implement()` guard** — validates problem/tile compatibility before launch
- **`static_assert`** on `__half` / `cutlass::half_t` size for safe `reinterpret_cast`
- **K=64 FP16 variants** (configs P, Q) — trade pipeline depth (2 stages) for larger K tile, yielding more operand reuse

### Prerequisites

CUTLASS is header-only; clone it inside the container:

```bash
docker compose run --rm gpu-lab bash -c \
  "git clone https://github.com/NVIDIA/cutlass.git /workspace/cutlass"
```

### Compile & run

```bash
# A6000 (Ampere SM86)
docker compose run --rm gpu-lab bash -c \
  "nvcc -o /output/gemm_cutlass \
        /workspace/kernels/gemm/gemm_cutlass.cu \
        -I/workspace/cutlass/include -lcublas -O2 \
        --expt-relaxed-constexpr -arch=sm_86 \
   && /output/gemm_cutlass"

# RTX 4060 Laptop (Ada SM89) — change arch flag
docker compose run --rm gpu-lab bash -c \
  "nvcc -o /output/gemm_cutlass \
        /workspace/kernels/gemm/gemm_cutlass.cu \
        -I/workspace/cutlass/include -lcublas -O2 \
        --expt-relaxed-constexpr -arch=sm_89 \
   && /output/gemm_cutlass"
```

### Profile

```bash
# Nsight Systems (timeline)
docker compose run --rm gpu-lab \
  nsys profile -o /output/gemm_cutlass /output/gemm_cutlass

# Nsight Compute (per-kernel counters)
docker compose run --rm gpu-lab \
  ncu --set basic -o /output/gemm_cutlass_ncu /output/gemm_cutlass
```

### Tile configurations

**SIMT FP32** (2-stage pipeline, SMEM = (TB_M×TB_K + TB_K×TB_N) × 4B × 2):

| Config | ThreadblockShape | WarpShape | Warps | SMEM |
|--------|-----------------|-----------|-------|------|
| B | 64×64×8 | 32×32×8 | 4 | 8 KB |
| C | 128×64×8 | 64×32×8 | 4 | 12 KB |
| D | 128×128×8 | 64×32×8 | 8 | 16 KB |
| E | 256×128×8 | 64×64×8 | 8 | 24 KB |

**TF32 Tensor Core** (3-stage unless SMEM exceeds 100 KB):

| Config | ThreadblockShape | WarpShape | Warps | SMEM | Stages |
|--------|-----------------|-----------|-------|------|--------|
| F | 64×64×32 | 32×32×32 | 4 | 48 KB | 3 |
| G | 128×64×32 | 64×32×32 | 4 | 72 KB | 3 |
| H | 128×128×32 | 64×64×32 | 4 | 96 KB | 3 |
| I | 256×128×32 | 64×64×32 | 8 | 96 KB | 2 |

**FP16 Tensor Core** (SMEM = half of TF32 at same tile):

| Config | ThreadblockShape | WarpShape | Warps | SMEM | Stages | Note |
|--------|-----------------|-----------|-------|------|--------|------|
| L | 64×64×32 | 32×32×32 | 4 | 24 KB | 3 | |
| M | 128×128×32 | 64×64×32 | 4 | 48 KB | 3 | |
| N | 128×256×32 | 64×64×32 | 8 | 72 KB | 3 | |
| O | 256×128×32 | 64×64×32 | 8 | 72 KB | 3 | |
| P | 128×128×64 | 64×64×64 | 4 | 64 KB | 2 | K=64 |
| Q | 256×128×64 | 64×64×64 | 8 | 96 KB | 2 | K=64 |

### Adding a new tile size

1. Define a type alias at the top of `gemm_cutlass.cu`:
   ```cpp
   using FP16_MxN = FP16Gemm<TB_M, TB_N, TB_K, W_M, W_N, W_K, Stages>;
   ```
2. Add a scoped benchmark block following the existing pattern (copy-paste any L–Q block)
3. Constraints:
   - `WarpShape` must evenly divide `ThreadblockShape` in M and N
   - `WarpShape_K == ThreadblockShape_K`
   - Threads/block = warps × 32 ≤ 1024
   - SMEM ≤ 100 KB (SM86)

---

## cuBLAS SGEMM Profiling — RTX 4060 Laptop (Ada Lovelace, SM89)

## Setup

- **Kernel**: `gemm.cu` — cuBLAS SGEMM, M=N=K=4096, FP32, 5 warmup + 20 timed iterations
- **GPU**: RTX 4060 Laptop (8GB GDDR6, ~256 GB/s BW, ~15 TFLOPS FP32 peak)
- **Environment**: Docker (nvidia/pytorch base), WSL2

## Commands

```bash
# Build and run benchmark
docker compose run --rm gpu-lab bash -c \
  "nvcc -o /output/gemm /workspace/kernels/gemm.cu -lcublas -O2 && /output/gemm"

# Nsight Systems (timeline + CUDA API trace)
docker compose run --rm gpu-lab \
  nsys profile -o /output/gemm /output/gemm

# Nsight Systems with GPU metrics (ad10x set — see caveat in Debugging)
docker compose run --rm gpu-lab nsys profile \
  --gpu-metrics-set=ad10x --gpu-metrics-devices=0 \
  --gpu-metrics-frequency=10000 --cuda-memory-usage=true \
  -o /output/gemm_full --force-overwrite=true /output/gemm

# Nsight Compute (per-kernel analysis)
docker compose run --rm gpu-lab \
  ncu --set basic -o /output/gemm_ncu /output/gemm
```

## Output Files

Open in Windows Nsight GUI:
```
\\wsl.localhost\Ubuntu\home\sixigma\Prometheus\output\gemm.nsys-rep
\\wsl.localhost\Ubuntu\home\sixigma\Prometheus\output\gemm_full.nsys-rep
\\wsl.localhost\Ubuntu\home\sixigma\Prometheus\output\gemm_ncu.ncu-rep
```

---

## Benchmark Results

```
avg latency : ~17.4 ms
TFLOPS      : ~7.89  (52% of ~15 TFLOPS peak)
memory BW   : ~11.5 GB/s  (4.5% of ~256 GB/s peak)
```

### Kernel Launched

cuBLAS selected `ampere_sgemm_64x64_nn` — a 64x64 tile SGEMM kernel. Despite "ampere" in the name, cuBLAS reuses Ampere-era kernels on Ada Lovelace when they're already optimal for the problem shape.

## Analysis

### Why 52% compute utilization?

SGEMM at M=N=K=4096 has arithmetic intensity = 2*4096 / (2*4) = 1024 FLOPs/byte — firmly compute-bound. 52% of peak FP32 is reasonable for cuBLAS on a laptop GPU because:

1. **Clock throttling** — laptop GPUs run below max boost under sustained load (power/thermal limits). The 15 TFLOPS peak assumes max boost clock, which isn't sustained.
2. **Tile overhead** — 64x64 tiles across a 4096x4096 matrix = 64x64 = 4096 tiles. Some SMs finish before others (tail effect).
3. **Memory latency** — even compute-bound kernels stall waiting for shared memory bank conflicts and L2 misses on tile loads.

For a laptop 4060, 52% sustained is a solid result. Desktop GPUs with higher power budgets typically hit 60-70%.

### Why memory BW is only 4.5% of peak?

This is **expected and correct** — it does NOT mean the kernel is memory-inefficient. SGEMM is compute-bound (arithmetic intensity ~1024), so the GPU reuses data heavily from shared memory/registers. Low DRAM bandwidth means the kernel is doing its job: computing more, fetching less. The 11.5 GB/s reflects only the initial tile loads from global memory, which is exactly what a well-optimized GEMM should look like.

### What ncu report reveals

The `gemm_ncu.ncu-rep` contains per-kernel metrics across 8 counter passes:
- **SM throughput** — how busy the SMs are with compute vs stalled
- **Memory workload** — L1/L2 hit rates, shared memory utilization
- **Occupancy** — warps active vs theoretical max
- **Warp stall reasons** — where cycles are lost (barrier, memory, etc.)

Key things to look for in the report:
- Achieved occupancy vs theoretical — cuBLAS typically hits 50-75% occupancy for SGEMM
- Dominant warp stall reason — expect `stall_barrier` (tiles synchronizing) and `stall_mio` (shared memory)
- L2 hit rate — should be high since tiles are reused

---

## Debugging Log

### Docker Setup (resolved)
- Docker Desktop fixed — image pulls and builds work
- `gemm.cu` compiled and benchmark ran successfully

### ncu `ERR_NVGPUCTRPERM` (resolved)
`ncu --set full` initially failed with `ERR_NVGPUCTRPERM` in WSL2.

**Attempted fixes:**
- `EnablePerfOsDeviceCounters=1` registry key
- Full Windows reboot
- `NVIDIA_DRIVER_CAPABILITIES=all` in docker-compose.yml
- `ncu --clock-control none`
- `ncu --set basic`

Initially none worked. Root cause was WSL2's WDDM driver not exposing hardware SM counters. Eventually resolved (likely driver update or registry change taking effect after restart). `ncu --set basic` now works with full 8-pass counter collection.

### nsys GPU metrics all zeros (WSL2 limitation)
`nsys profile --gpu-metrics-set=ad10x` runs without error but all GPU metric rows (GPU Active, SMs Active, DRAM BW) show **zeros**.

**Root cause**: nsys GPU metrics use **continuous PMU sampling** via the Linux kernel-mode driver (`nvidia.ko`). WSL2 uses the WDDM driver path which doesn't expose the PMU sampling interface. nsys degrades gracefully — no error, just zero values.

**ncu works because** it uses a different mechanism: **replay-based** counter collection through CUPTI, which re-executes each kernel multiple times to read different counter groups. This works through WDDM.

**Summary of WSL2 profiling support:**

| Tool | Feature | Works? |
|------|---------|--------|
| nsys | CUDA API trace + timeline | Yes |
| nsys | GPU metrics (SM util, DRAM BW) | No — reads zeros |
| ncu  | Per-kernel counters (replay) | Yes |
| nsys | GPU context switch tracing | No — requires kernel module >= 435.17 |
