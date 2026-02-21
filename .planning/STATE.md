# lc0 Blackwell Grace Project STATE

## Project
Build and optimize lc0 for maximum performance on HP ZGX Nano G1n (NVIDIA GB10 Grace Blackwell Superchip).

## Hardware
- **SoC**: NVIDIA GB10 Grace Blackwell Superchip
- **CPU**: 20-core AArch64 (10×Cortex-X925 + 10×Cortex-A725)
- **GPU**: NVIDIA Blackwell, 48 SMs, **compute capability 12.1 (sm_121)**
- **CUDA**: 13.0 at `/usr/local/cuda`, driver v580.126.09
- **RAM**: 128 GB LPDDR5x unified (no PCIe copy latency)
- **OS**: Ubuntu 24.04.4 LTS aarch64
- **Network**: Two QSFP+ 200Gbps NVIDIA ConnectX-7 ports

## Build
- lc0 v0.32.1+git.dirty (release/0.32 branch)
- Built: `bash /home/stondo/PARA/Projects/lc0/build.sh release -Dplain_cuda=true -Dcudnn=false -Dnative_cuda=true -Dnative_arch=true -Dblas=true -Dopenblas=true -Donnx=false -Dgtest=false`
- Binary: `/home/stondo/PARA/Projects/lc0/build/release/lc0`
- Network (small): `/home/stondo/PARA/Projects/lc0/build/release/t78.pb.gz` (T78, 320 channels, 299MB)
- Network (large): `/home/stondo/PARA/Projects/lc0/build/release/BT4-1740.pb.gz` (BT4, 1024 filters, 15 blocks, 32 attn heads, 382MB)

## Phase 1 Completed - ARM + Blackwell Fixes

### Fix 1: AArch64 NEON flag (meson.build lines 42-57)
**Problem**: meson.build used `-mfpu=neon` (ARMv7-only flag, invalid on AArch64)
**Fix**: Replaced with conditional block using `-march=armv8.2-a+fp16+simd` on AArch64
**File**: `/home/stondo/PARA/Projects/lc0/meson.build`

### Fix 2: Blackwell sm_121 winograd kernel crash
**Problem**: `InputTransform_kernel` and `OutputTransform_kernel` launched with `C` (channel count) threads per block. For T78 (320 channels), this exceeded Blackwell sm_121 resource limits → "CUDA error: too many resources requested for launch"
**Fix**: Added `__launch_bounds__(1024)` to both kernel declarations, allowing the CUDA compiler to constrain register allocation per thread
**File**: `/home/stondo/PARA/Projects/lc0/src/neural/backends/cuda/winograd_helper.inc`
- Line ~195: `__global__ __launch_bounds__(1024) void InputTransform_kernel(...)`
- Line ~304: `__global__ __launch_bounds__(1024) void OutputTransform_kernel(...)`
**Reference**: Same class of Blackwell fix as PyTorch #150266 (resolved via `__launch_bounds__`)

## Benchmark Results (T78, 320 channels)

### cuda-fp16 backend (RECOMMENDED for GB10 Blackwell)
| Batch | Time (ms) | NPS |
|-------|-----------|-----|
| 1     | 9.4       | 107 |
| 8     | 9.2       | 871 |
| 16    | 10.7      | 1,494 |
| 32    | 14.3      | 2,234 |
| 40    | 16.2      | 2,466 |

### cuda (fp32) backend
| Batch | Time (ms) | NPS |
|-------|-----------|-----|
| 1     | 23.0      | 43  |
| 32    | 44.5      | 719 |
| 48    | 64.4      | 745 |

**FP16 is ~3x faster than FP32** — use `--backend=cuda-fp16` for production.

## Benchmark Results (BT4-1740, 1024x15x32h — Largest Network)

Network: `BT4-1740.pb.gz` (382 MB, 1024 filters, 15 blocks, 32 attention heads)
Source: `https://storage.lczero.org/files/networks-contrib/big-transformers/BT4-1740.pb.gz`
Backend: cuda-fp16

| Batch | Time (ms) | NPS |
|-------|-----------|------|
| 1     | 3.96      | 252  |
| 4     | 3.69      | 1,083 |
| 8     | 4.60      | 1,741 |
| 12    | 5.43      | 2,211 |
| 16    | 7.02      | 2,281 |
| 20    | 8.16      | 2,452 |
| 24    | 9.29      | **2,583** |
| 32    | 12.52     | 2,557 |
| 48    | 19.64     | 2,444 |
| 64    | 27.66     | 2,314 |
| 96    | 46.18     | 2,079 |
| 128   | 64.72     | 1,978 |
| 192   | 99.69     | 1,926 |
| 256   | 134.76    | 1,900 |

**Peak: ~2,583 NPS at batch 24** (sweet spot: batch 20-36, sustained >2,400 NPS)

### Performance Comparison: T78 vs BT4-1740

| Metric | T78 (320ch) | BT4-1740 (1024ch) |
|--------|-------------|---------------------|
| Network size | 299 MB | 382 MB |
| Architecture | Residual | Transformer (32 attn heads) |
| Peak NPS | ~2,466 | ~2,583 |
| Peak batch size | 40 | 24 |
| @ batch 64 | - | 2,314 |
| @ batch 128 | - | 1,978 |
| @ batch 256 | - | 1,900 |

The BT4 transformer achieves **slightly higher peak throughput** than T78 despite being 3x larger, because its attention-based architecture maps more efficiently to Blackwell's tensor cores. The optimal batch is smaller (24 vs 40) due to higher per-sample compute.

## Next Phase Options

### Phase 2: Performance Optimization
1. **cuDNN installation**: Enables cuDNN backend (likely faster than plain_cuda on Blackwell)
   - `sudo apt-get install libcudnn9-cuda-13` (if available) or manual install
2. **Unified Memory**: GB10 has unified CPU+GPU memory — modify CUDA backend to use `cudaMallocManaged` instead of `cudaMalloc` to eliminate memcpy overhead
3. **ONNX TensorRT**: Install ONNX Runtime with TRT backend for INT8/FP16 TRT-optimized inference
4. **Larger batch sizes**: Test batch sizes up to 1024 on fp16 backend
5. **`cuda-auto` backend**: Test this auto-selecting backend

### Phase 3: Two-Node NVLink
- Two QSFP+ 200Gbps ConnectX-7 ports available
- lc0 multihead support for distributed inference

## Contribution PRs Ready to Submit
1. **meson.build AArch64 NEON fix** — fixes silent build error on all AArch64 targets
2. **winograd_helper.inc `__launch_bounds__` fix** — enables lc0 to run on Blackwell (sm_120/sm_121) without crashing

## Current Position
Phase 1 COMPLETE. Both CUDA backends (`cuda` and `cuda-fp16`) running on GB10 Blackwell.
Ready for Phase 2 optimization or PR submission.
